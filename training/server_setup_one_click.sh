#!/bin/bash
# ============================================================
# V6 训练服务器一键切换脚本 (LLaMA-Factory)
# 
# 目标：在训练服务器 (10.10.8.177) 上，从 V5 切换到 LLaMA-Factory V6
# 
# 使用方式（在本地 Windows 机器上）：
#   # 1. 打包所有文件到训练服务器
#   scp deploy_package.sh server_setup_one_click.sh \
#       llama_factory_config.yaml dataset_info.json \
#       tools/dename_v6.py \
#       user@10.10.8.177:/opt/v6_deploy/
#   
#   # 2. 在训练服务器上执行
#   ssh user@10.10.8.177 "bash /opt/v6_deploy/server_setup_one_click.sh"
# ============================================================
set -e

# === 配置 ===
MODEL_PATH="/data/models/Qwen3.5-9B"
DATA_DIR="/data/xs"
OUTPUT_DIR="/data/novel_v6_data"
TRAIN_OUTPUT="/data/output_v6_lf"
VENV_PATH="/opt/v6_venv"
SCRIPT_DIR="/opt/v6_deploy"

echo "=== [1/5] 安装 LLaMA-Factory ==="
python3 -m venv "$VENV_PATH"
source "$VENV_PATH/bin/activate"
pip install --upgrade pip
git clone https://github.com/hiyouga/LLaMA-Factory.git /tmp/llaf 2>/dev/null || true
cd /tmp/llaf && git pull && pip install -e ".[qwen,qlora]"
pip install bitsandbytes==0.49.2 accelerate datasets tensorboard

echo ""
echo "=== [2/5] 验证环境 ==="
python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
python -c "import transformers; print('Transformers:', transformers.__version__)"
nvidia-smi --query-gpu=name,memory.total --format=csv

echo ""
echo "=== [3/5] 生成 V6 数据 ==="
mkdir -p "$OUTPUT_DIR"
cp "$SCRIPT_DIR/dename_v6.py" "$OUTPUT_DIR/"
cp "$SCRIPT_DIR/llama_factory_config.yaml" "$OUTPUT_DIR/"
cp "$SCRIPT_DIR/dataset_info.json" "$OUTPUT_DIR/"

cd "$OUTPUT_DIR"
python dename_v6.py 2>/dev/null || echo "WARNING: dename_v6.py failed (NER deps may be missing)"
ls -lh novel_v6_entities.jsonl

echo ""
echo "=== [4/5] 训练 (LLaMA-Factory QLoRA) ==="
export CUDA_VISIBLE_DEVICES=0,1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

llamafactory-cli train llama_factory_config.yaml

echo ""
echo "=== [5/5] 合并 + 测试 ==="
llamafactory-cli export \
    --model_name_or_path "$MODEL_PATH" \
    --adapter_name_or_path "$TRAIN_OUTPUT" \
    --template qwen2.5 \
    --export_dir /data/output_v6_lf_merged \
    --export_quantization_bit 4 \
    --trust_remote_code

python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
tok = AutoTokenizer.from_pretrained('$MODEL_PATH', trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained('$MODEL_PATH', trust_remote_code=True, dtype=torch.bfloat16, device_map='auto')
model = PeftModel.from_pretrained(model, '$TRAIN_OUTPUT')
print('✅ LLaMA-Factory V6 模型切换成功！')
"

echo ""
echo "=== 完成 ==="
echo "训练权重: $TRAIN_OUTPUT"
echo "合并模型: /data/output_v6_lf_merged"
echo "查看训练曲线: tensorboard --logdir $TRAIN_OUTPUT"
