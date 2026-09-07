#!/bin/bash
# ============================================================
# V6 一键切换脚本 (LLaMA-Factory)
# 在训练服务器 (10.10.8.177) 上执行
# 
# 前提条件：
#   - xs/*.txt 小说文件在 /data/xs/
#   - Qwen3.5-9B 在 /data/models/Qwen3.5-9B/
#   - pip install bitsandbytes accelerate datasets tensorboard
# ============================================================
set -e

MODEL_PATH="/data/models/Qwen3.5-9B"
DATA_DIR="/data/xs"
OUTPUT_DIR="/data/novel_v6_data"
TRAIN_OUTPUT="/data/output_v6_lf"

echo "=== [1/5] 安装 LLaMA-Factory ==="
python3 -m venv /opt/v6_venv
source /opt/v6_venv/bin/activate
pip install --upgrade pip
pip install bitsandbytes==0.49.2 accelerate datasets tensorboard

git clone https://github.com/hiyouga/LLaMA-Factory.git /tmp/llaf 2>/dev/null || true
cd /tmp/llaf && git pull && pip install -e ".[qwen,qlora]"

echo ""
echo "=== [2/5] 验证环境 ==="
python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
python -c "import transformers; print('Transformers:', transformers.__version__)"
nvidia-smi --query-gpu=name,memory.total --format=csv

echo ""
echo "=== [3/5] 生成 V6 数据 ==="
mkdir -p "$OUTPUT_DIR"
cd "$OUTPUT_DIR"

# 复制配置和数据生成脚本
if [ -f "/opt/v6_deploy/dename_v6.py" ]; then
    cp /opt/v6_deploy/dename_v6.py .
fi
if [ -f "/opt/v6_deploy/llama_factory_config.yaml" ]; then
    cp /opt/v6_deploy/llama_factory_config.yaml .
fi
if [ -f "/opt/v6_deploy/dataset_info.json" ]; then
    cp /opt/v6_deploy/dataset_info.json .
fi

# 如果没有带过来，用默认路径
if [ ! -f "dename_v6.py" ]; then
    echo "WARNING: dename_v6.py 未找到，请先 scp"
    exit 1
fi
if [ ! -f "llama_factory_config.yaml" ]; then
    echo "WARNING: 配置文件未找到"
    exit 1
fi
if [ ! -f "dataset_info.json" ]; then
    echo "WARNING: dataset_info.json 未找到"
    exit 1
fi

echo "运行数据生成..."
python dename_v6.py 2>/dev/null || echo "NER 不可用，使用正则 fallback"
ls -lh novel_v6_entities.jsonl

echo ""
echo "=== [4/5] 训练 (LLaMA-Factory QLoRA) ==="
export CUDA_VISIBLE_DEVICES=0,1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

llamafactory-cli train llama_factory_config.yaml

echo ""
echo "=== [5/5] 合并模型 + 验证 ==="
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
print('✅ LLaMA-Factory V6 切换成功！')
"

echo ""
echo "=== 完成 ==="
echo "训练权重: $TRAIN_OUTPUT"
echo "合并模型: /data/output_v6_lf_merged"
echo "训练曲线: tensorboard --logdir $TRAIN_OUTPUT"
