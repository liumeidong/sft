#!/bin/bash
# ============================================================
# V6 训练启动脚本 (LLaMA-Factory)
# 服务器: 10.10.8.177, 3× RTX 3080 Ti
# ============================================================
set -e

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0,1

source /opt/lf-venv/bin/activate 2>/dev/null || conda activate lf

cd /data/novel_v6_data

echo "=== V6: LLaMA-Factory QLoRA ==="
echo "数据: novel_v6_entities.jsonl"
echo "LoRA: r=8, alpha=16, dropout=0.2"
echo "Targets: q,k,v,o (仅注意力层)"
echo "LR: 1e-5, epochs=1.5"
echo ""

# 启动训练
llamafactory-cli train args_v6_lf.yaml

echo ""
echo "=== 训练完成 ==="
echo "模型位置: /data/output_v6_lf"
echo ""
echo "合并命令:"
echo "  llamafactory-cli export \\"
echo "    --model_name_or_path /data/models/Qwen3.5-9B \\"
echo "    --adapter_name_or_path /data/output_v6_lf \\"
echo "    --template qwen2.5 \\"
echo "    --export_dir /data/output_v6_lf_merged \\"
echo "    --export_quantization_bit 4"
echo ""
echo "TensorBoard:"
echo "  tensorboard --logdir /data/output_v6_lf"
