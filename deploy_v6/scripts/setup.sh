#!/bin/bash
# ============================================================
# LLaMA-Factory V6 安装脚本
# 在训练服务器 (10.10.8.177) 上执行: bash setup.sh
# ============================================================
set -e

VENV="/opt/v6_venv"
LLAF_DIR="/opt/LLaMA-Factory"

echo "=== [1/4] 创建虚拟环境 ==="
python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip -q

echo "=== [2/4] 安装 PyTorch + CUDA ==="
pip install torch==2.6.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 -q

echo "=== [3/4] 安装 LLaMA-Factory ==="
git clone https://github.com/hiyouga/LLaMA-Factory.git "$LLAF_DIR" 2>/dev/null || true
cd "$LLAF_DIR"
git pull
pip install -e ".[qwen,qlora]" -q
pip install bitsandbytes==0.49.2 accelerate datasets tensorboard -q

echo "=== [3.5/4] 安装中文 NER 引擎 (LAC) ==="
# V6 数据预处理依赖 LAC 做中文命名实体识别(人名/地名/组织名)
# 若 LAC 不可用则回退到正则 NER，覆盖 功法/招式/境界/国家名 仍有效
pip install lac -q || echo "WARN: lac 安装失败，将使用正则 NER fallback"

echo "=== [4/4] 验证环境 ==="
python -c "
import torch
print('PyTorch:', torch.__version__)
print('CUDA:', torch.cuda.is_available(), torch.cuda.device_count(), 'GPU')
for i in range(torch.cuda.device_count()):
    print('  GPU', i, ':', torch.cuda.get_device_name(i))
"

python -c "import transformers; print('Transformers:', transformers.__version__)"
python -c "import peft; print('PEFT: OK')"
python -c "import bitsandbytes; print('BitsAndBytes: OK')"

echo ""
echo "✅ LLaMA-Factory 安装完成"
echo "激活: source /opt/v6_venv/bin/activate"
echo "命令: llamafactory-cli --help"
