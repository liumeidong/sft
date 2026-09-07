#!/bin/bash
# ============================================================
# V6 训练启动脚本
# 服务器: 10.10.8.177 (GPU0,2 可用; GPU1 故障; GPU3 被占)
# 用法: bash run.sh
#
# 数据策略: /data/xs/*.txt 缺失时, 直接使用 /data/novel_v5.jsonl
# ============================================================
set -e

source /opt/v6_venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,2,3
export NPROC_PER_NODE=3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DEPLOY_DIR="$(cd "$(dirname "$0")/.." && pwd)"

OUTPUT_DIR="/data/novel_v6_data"
mkdir -p "$OUTPUT_DIR"

DATA_FILE="$OUTPUT_DIR/novel_v6.jsonl"

# Step 1: 准备数据 — 优先用 dename_v6 生成, 缺失源文本则用 V5 数据
if ls /data/xs/*.txt 2>/dev/null | head -1 | grep -q .; then
  echo "=== [1/3] 生成 V6 数据 (全量实体 NER 替换) ==="
  # 确保 NER 引擎可用
  pip install lac -q 2>/dev/null || echo "  LAC 不可用，将使用正则 NER fallback"
  python "$DEPLOY_DIR/scripts/dename_v6.py" \
      --data_dir /data/xs \
      --output "$DATA_FILE" \
      --augs 2 \
      --chunk_size 600
else
  echo "=== [1/3] 源文本缺失, 对 /data/novel_v5.jsonl 二次清洗 (补 TECH/REALM/COUNTRY_NAMES) ==="
  pip install lac -q 2>/dev/null || echo "  LAC 不可用，将使用正则 NER fallback"
  python "$DEPLOY_DIR/scripts/dename_v6.py" \
      --input_jsonl /data/novel_v5.jsonl \
      --output "$DATA_FILE" \
      --augs 2
fi

SAMPLES=$(wc -l < "$DATA_FILE")
echo "训练样本数: $SAMPLES"

# Step 2: 复制配置
cp "$DEPLOY_DIR/config/dataset_info.json" "$OUTPUT_DIR/"
cp "$DEPLOY_DIR/config/llama_factory_config.yaml" "$OUTPUT_DIR/"
cd "$OUTPUT_DIR"

# Step 3: 训练
echo ""
echo "=== [2/3] LLaMA-Factory QLoRA 训练 ==="
echo "LoRA: r=8, dropout=0.2, targets=[q,k,v,o]"
echo "LR: 1e-5, epochs=1.5, GPUs: $CUDA_VISIBLE_DEVICES"
echo ""

llamafactory-cli train llama_factory_config.yaml

echo ""
echo "=== [3/3] 合并模型 ==="
llamafactory-cli export \
    --model_name_or_path /data/models/models/models/Qwen--Qwen2.5-3B-Instruct/snapshots/master \
    --adapter_name_or_path /data/output_v6_lf \
    --template qwen \
    --export_dir /data/output_v6_lf_merged \
    --export_quantization_bit 4 \
    --trust_remote_code

echo ""
echo "============================================"
echo "V6 训练完成！"
echo "训练权重: /data/output_v6_lf"
echo "合并模型: /data/output_v6_lf_merged"
echo "训练曲线: tensorboard --logdir /data/output_v6_lf"
echo "============================================"
