"""Merge V4 LoRA adapter into base model for faster inference"""
import torch, os, shutil
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

MODEL_PATH = "/data/model/Qwen3.5-9B/Qwen/Qwen3___5-9B"
ADAPTER_PATH = "/data/model/v4"
OUTPUT_PATH = "/data/model/qwen9b_novel_v4_merged"

print("Loading base model (4-bit)...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, trust_remote_code=True, dtype=torch.bfloat16,
    device_map="auto",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16))

print("Loading V4 LoRA adapter...")
model = PeftModel.from_pretrained(model, ADAPTER_PATH)

print("Merging LoRA into base model (this may take a few minutes)...")
model = model.merge_and_unload()

print("Saving merged model (16-bit for speed)...")
model.save_pretrained(OUTPUT_PATH, safe_serialization=True)

print("Saving tokenizer...")
tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
tok.save_pretrained(OUTPUT_PATH)

# Check size
size = sum(os.path.getsize(os.path.join(OUTPUT_PATH, f)) for f in os.listdir(OUTPUT_PATH))
print(f"\nMerged model saved to {OUTPUT_PATH}")
print(f"Total size: {size/1e9:.1f}GB")
print("Done!")
