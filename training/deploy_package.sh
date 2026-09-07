#!/bin/bash
# ============================================================
# V6 全量部署包打包脚本（在训练服务器上执行）
# 
# 使用方式：
#   1. scp deploy_package.sh user@10.10.8.177:/tmp/
#   2. ssh user@10.10.8.177 "bash /tmp/deploy_package.sh"
# 
# 或者从本地：
#   scp deploy_package.sh user@10.10.8.177:/tmp/
#   scp llama_factory_config.yaml dataset_info.json dename_v6.py user@10.10.8.177:/tmp/v6_pkg/
#   ssh user@10.10.8.177 "bash /tmp/deploy_package.sh"
# ============================================================
set -e

WORK_DIR="${1:-/opt/v6_deploy}"
mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

echo "=== [1/5] 安装 LLaMA-Factory ==="
python3 -m venv "$WORK_DIR/laf"
source "$WORK_DIR/laf/bin/activate"
pip install --upgrade pip

git clone https://github.com/hiyouga/LLaMA-Factory.git "$WORK_DIR/LLaMA-Factory" 2>/dev/null || true
cd "$WORK_DIR/LLaMA-Factory"
git pull
pip install -e ".[qwen,qlora]"
pip install bitsandbytes==0.49.2 accelerate datasets tensorboard
pip install lac pkuseg  # 中文 NER

echo ""
echo "=== [2/5] 验证环境 ==="
python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
python -c "from transformers import __version__; print('Transformers:', __version__)"
nvidia-smi --query-gpu=name,memory.total --format=csv

echo ""
echo "=== [3/5] 生成 V6 训练数据 ==="
mkdir -p /data/novel_v6_data
cp "$WORK_DIR/laf/bin/dename_v6.py" /data/novel_v6_data/ 2>/dev/null || true
cd /data/novel_v6_data

if [ ! -f "novel_v6_entities.jsonl" ]; then
    echo "运行 dename_v6.py（如 NER 库不可用，自动 fallback 正则）..."
    source "$WORK_DIR/laf/bin/activate"
    python /opt/v6_deploy/dename_v6.py 2>/dev/null || echo "NER fallback active"
    ls -lh novel_v6_entities.jsonl || echo "WARNING: 数据文件未生成，请检查 NER 依赖"
fi

echo ""
echo "=== [4/5] 训练 ==="
source "$WORK_DIR/laf/bin/activate"
export CUDA_VISIBLE_DEVICES=0,1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

llamafactory-cli train llama_factory_config.yaml

echo ""
echo "=== [5/5] 合并 + 验证 ==="
llamafactory-cli export \
    --model_name_or_path /data/models/Qwen3.5-9B \
    --adapter_name_or_path /data/output_v6_lf \
    --template qwen2.5 \
    --export_dir /data/output_v6_lf_merged \
    --export_quantization_bit 4 \
    --trust_remote_code

python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
tok = AutoTokenizer.from_pretrained('/data/models/Qwen3.5-9B', trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained('/data/models/Qwen3.5-9B', trust_remote_code=True, dtype=torch.bfloat16, device_map='auto')
model = PeftModel.from_pretrained(model, '/data/output_v6_lf')
print('✅ 模型合并成功')
"

echo ""
echo "=== 完成 ==="
echo "模型: /data/output_v6_lf"
echo "合并: /data/output_v6_lf_merged"
