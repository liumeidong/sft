#!/bin/bash
set -e
export http_proxy=http://10.10.1.39:7897
export https_proxy=http://10.10.1.39:7897
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
source /opt/sft-venv/bin/activate
echo "=== V3 Single GPU | r=8 | 1 epoch | Denamed ==="
python -u /data/train_v2.py \
    --model_path /data/models/Qwen3.5-9B \
    --data_path /data/novel_denamed.jsonl \
    --max_length 768 \
    --lora_r 8 \
    --lora_alpha 16 \
    --lora_dropout 0.15 \
    --output_dir /data/output_v3 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 12 \
    --learning_rate 1e-4 \
    --warmup_steps 50 \
    --lr_scheduler_type cosine \
    --logging_steps 20 \
    --save_steps 500 \
    --eval_steps 500 \
    --save_total_limit 2 \
    --bf16 True \
    --optim adamw_8bit \
    --dataloader_num_workers 0
echo "=== Done ==="
