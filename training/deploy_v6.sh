#!/bin/bash
# ============================================================
# LLaMA-Factory V6 一键部署脚本
# 用途：在训练服务器 (10.10.8.177) 上执行
# 用法：
#   1. scp deploy_v6.sh user@10.10.8.177:/opt/
#   2. scp -r llama_factory_package/* user@10.10.8.177:/opt/llama_factory_package/
#   3. ssh user@10.10.8.177 "bash /opt/deploy_v6.sh"
# ============================================================
set -e

PACKAGE_DIR="${1:-/opt/llama_factory_package}"
MODEL_DIR="/data/models/Qwen3.5-9B"
DATA_DIR="/data/xs"
OUTPUT_DIR="/data/novel_v6_data"
LF_VENV="/opt/lf-venv"
LF_DIR="/opt/LLaMA-Factory"

# --- 0. 检查环境 ---
echo "=== [0/5] 检查环境 ==="
python --version
nvidia-smi | grep "3080" || echo "WARNING: 未检测到 3080 Ti GPU"

# --- 1. 安装 LLaMA-Factory ---
echo "=== [1/5] 安装 LLaMA-Factory ==="
if [ ! -d "$LF_VENV" ]; then
    python3 -m venv "$LF_VENV"
fi
source "$LF_VENV/bin/activate"
pip install --upgrade pip --quiet

if [ ! -d "$LF_DIR" ]; then
    git clone https://github.com/hiyouga/LLaMA-Factory.git "$LF_DIR"
fi
pip install -e "$LF_DIR[qwen,qlora]" --quiet
pip install bitsandbytes==0.49.2 peft accelerate datasets tensorboard --quiet
pip install lac --quiet

echo "验证安装..."
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"
python -c "import transformers; print('transformers:', transformers.__version__)"
python -c "import bitsandbytes; print('bitsandbytes: OK')"

# --- 2. 准备数据 ---
echo "=== [2/5] 准备训练数据 ==="
mkdir -p "$OUTPUT_DIR"
cp "$PACKAGE_DIR/dataset_info.json" "$OUTPUT_DIR/"
cp "$PACKAGE_DIR/llama_factory_config.yaml" "$OUTPUT_DIR/"
cp "$PACKAGE_DIR/dename_v6.py" "$OUTPUT_DIR/"

if [ ! -f "$OUTPUT_DIR/novel_v6_entities.jsonl" ]; then
    echo "生成 V6 数据（全量实体替换）..."
    cd "$OUTPUT_DIR"
    python dename_v6.py \
        --data_dir "$DATA_DIR" \
        --output "$OUTPUT_DIR/novel_v6_entities.jsonl"
    echo "数据生成完成: $(wc -l $OUTPUT_DIR/novel_v6_entities.jsonl)"
else
    echo "数据文件已存在，跳过生成"
fi

# --- 3. 训练 ---
echo "=== [3/5] 开始训练 ==="
export CUDA_VISIBLE_DEVICES=0,1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$OUTPUT_DIR"
llamafactory-cli train llama_factory_config.yaml

# --- 4. 合并模型 ---
echo "=== [4/5] 合并 LoRA 权重 ==="
llamafactory-cli export \
    --model_name_or_path "$MODEL_DIR" \
    --adapter_name_or_path "/data/output_v6_lf" \
    --template qwen2.5 \
    --export_dir "/data/output_v6_lf_merged" \
    --export_quantization_bit 4 \
    --trust_remote_code

# --- 5. 验证 ---
echo "=== [5/5] 验证 ==="
python -c "
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

tok = AutoTokenizer.from_pretrained('$MODEL_DIR', trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    '$MODEL_DIR',
    trust_remote_code=True,
    dtype=torch.bfloat16,
    device_map='auto',
)
model = PeftModel.from_pretrained(model, '/data/output_v6_lf')
print('模型加载成功')

# 测试生成
inputs = tok('写一段修仙小说片段：', return_tensors='pt')
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=128,
        temperature=0.9,
        do_sample=True,
    )
result = tok.decode(outputs[0], skip_special_tokens=True)
print('生成结果:', result[:200])
"

echo ""
echo "=== 部署完成 ==="
echo "训练输出: /data/output_v6_lf"
echo "合并模型: /data/output_v6_lf_merged"
echo "TensorBoard: tensorboard --logdir /data/output_v6_lf"
