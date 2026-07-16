#!/usr/bin/env python3
"""V4 DDP: Low LR, attention-only LoRA, GLOO backend — 2-GPU training"""
import os, logging, argparse, torch, random, torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments, Trainer, DataCollatorForSeq2Seq
from peft import LoraConfig, get_peft_model
from datasets import load_dataset

logging.basicConfig(level=logging.INFO, format=f'%(asctime)s [GPU{os.environ.get("LOCAL_RANK","?")}] - %(message)s')
logger = logging.getLogger(__name__)
NL = chr(10)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="/data/models/Qwen3.5-9B")
    ap.add_argument("--data_path", default="/data/novel_denamed.jsonl")
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--val_split", type=float, default=0.03)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=8)
    ap.add_argument("--lora_dropout", type=float, default=0.2)
    ap.add_argument("--output_dir", default="/data/output_v4")
    ap.add_argument("--num_train_epochs", type=int, default=1)
    ap.add_argument("--per_device_train_batch_size", type=int, default=1)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=4)
    ap.add_argument("--learning_rate", type=float, default=5e-6)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--lr_scheduler_type", default="cosine")
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--logging_steps", type=int, default=20)
    ap.add_argument("--save_steps", type=int, default=500)
    ap.add_argument("--eval_steps", type=int, default=500)
    ap.add_argument("--save_total_limit", type=int, default=2)
    ap.add_argument("--bf16", type=bool, default=True)
    ap.add_argument("--optim", default="adamw_8bit")
    ap.add_argument("--dataloader_num_workers", type=int, default=0)
    ap.add_argument("--resume_from_checkpoint", default=None)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    # ---- DDP Init with GLOO ----
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="gloo")
        logger.info(f"DDP+GLOO: rank {local_rank}/{world_size}")

    os.makedirs(args.output_dir, exist_ok=True)
    eff_batch = args.per_device_train_batch_size * max(world_size, 1) * args.gradient_accumulation_steps
    logger.info(f"V4 DDP: LR={args.learning_rate} r={args.lora_r} alpha={args.lora_alpha} "
                f"dropout={args.lora_dropout} target=[q_proj,v_proj] GPUs={world_size} eff_batch={eff_batch}")

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    tok.pad_token = tok.eos_token

    # Load model — single GPU per process, base model replicated by DDP
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, trust_remote_code=True, dtype=torch.bfloat16,
        device_map={"": local_rank},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16))
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "v_proj"],
        bias="none", task_type="CAUSAL_LM"))
    if local_rank == 0:
        model.print_trainable_parameters()

    ds = load_dataset("json", data_files=args.data_path, split="train")
    ds = ds.shuffle(seed=args.seed)
    if local_rank == 0:
        logger.info(f"Data: {len(ds)} examples (shuffled)")

    def fmt(examples):
        texts = [NL.join(["<|im_start|>system",
            "你是一位才华横溢的小说作家。<|im_end|>",
            "<|im_start|>user", inst + "<|im_end|>",
            "<|im_start|>assistant", out + "<|im_end|>"])
            for inst, out in zip(examples["instruction"], examples["output"])]
        r = tok(texts, truncation=True, max_length=args.max_length, padding=False)
        r["labels"] = [ids.copy() for ids in r["input_ids"]]
        return r

    ds = ds.map(fmt, batched=True, remove_columns=ds.column_names, desc="Tokenize")
    sp = ds.train_test_split(test_size=args.val_split, seed=args.seed)
    if local_rank == 0:
        logger.info(f"Train: {len(sp['train'])}, Val: {len(sp['test'])}")

    trainer = Trainer(model=model, args=TrainingArguments(
        output_dir=args.output_dir, num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        logging_steps=args.logging_steps, save_steps=args.save_steps,
        eval_steps=args.eval_steps, save_total_limit=args.save_total_limit,
        bf16=args.bf16, optim=args.optim, gradient_checkpointing=True,
        dataloader_num_workers=args.dataloader_num_workers,
        remove_unused_columns=False, save_strategy="steps", eval_strategy="steps",
        seed=args.seed, data_seed=args.seed,
        ddp_find_unused_parameters=False,
        ddp_backend="gloo"),
        train_dataset=sp["train"], eval_dataset=sp["test"],
        data_collator=DataCollatorForSeq2Seq(tok, model=model, padding=True, label_pad_token_id=-100))

    if local_rank == 0:
        logger.info("Starting V4 DDP+GLOO training from checkpoint-2000...")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or "/data/output_v4/checkpoint-2000")

    if local_rank == 0:
        logger.info(f"Saving to {args.output_dir}")
        trainer.save_model()
        tok.save_pretrained(args.output_dir)
        logger.info("=== V4 DDP COMPLETE ===")

    if world_size > 1:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
