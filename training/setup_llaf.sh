#!/bin/bash
# ============================================================
# LLaMA-Factory 训练服务器部署脚本
# 目标服务器: 10.10.8.177 (3× RTX 3080 Ti)
# 使用方式:
#   scp setup_llaf.sh user@10.10.8.177:/opt/
#   ssh user@10.10.8.177 "bash /opt/setup_llaf.sh"
# ============================================================
set -e

echo "=== Step 1: 克隆 LLaMA-Factory ==="
cd /opt
if [ -d "LLaMA-Factory" ]; then
    echo "LLaMA-Factory 已存在，跳过克隆"
else
    git clone https://github.com/hiyouga/LLaMA-Factory.git
    cd LLaMA-Factory
fi

echo "=== Step 2: 创建虚拟环境 ==="
if [ ! -d "/opt/lf-venv" ]; then
    conda create -n lf python=3.11 -y 2>/dev/null || python3 -m venv /opt/lf-venv
fi
source /opt/lf-venv/bin/activate 2>/dev/null || conda activate lf

echo "=== Step 3: 安装依赖 ==="
pip install --upgrade pip

# 安装 LLaMA-Factory 核心包（含 Qwen 支持）
pip install -e ".[qwen,qlora]"

# 安装 QLoRA 必需依赖
pip install bitsandbytes==0.49.2
pip install peft transformers==5.9.0 accelerate

# 安装中文 NER（解决地名/人名残留）
pip install lac pkuseg

# 安装监控
pip install tensorboard

# 安装数据集
pip install datasets

echo "=== Step 4: 验证安装 ==="
python -c "import llamafactory; print('LLaMA-Factory OK')" 2>&1 || echo "WARNING: llamafactory import failed, checking..."
python -c "import bitsandbytes; print('bitsandbytes OK')"
python -c "import peft; print('peft OK')"
python -c "import transformers; print('transformers OK')"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "from lac import LAC; print('LAC OK')"

echo "=== Step 5: 准备数据目录 ==="
mkdir -p /data/novel_v6_data
mkdir -p /data/output_v6_lf

# SCP 传输数据文件的命令（在本地机器上执行）
echo ""
echo "============================================"
echo "数据文件传输命令（在本地机器执行）:"
echo "scp D:\\test\\sft\\data\\novel_v6_entities.jsonl user@10.10.8.177:/data/novel_v6_data/"
echo "scp D:\\test\\sft\\training\\args_v6_lf.yaml user@10.10.8.177:/data/novel_v6_data/"
echo "scp D:\\test\\sft\\tools\\dename_v6.py user@10.10.8.177:/data/novel_v6_data/"
echo "scp D:\\test\\sft\\training\\dataset_info.json user@10.10.8.177:/data/novel_v6_data/"
echo "scp D:\\test\\sft\\training\\launch_v6.sh user@10.10.8.177:/data/novel_v6_data/"
echo "============================================"

echo "=== Step 6: 生成 V6 数据（如需本地生成）==="
cd /data/novel_v6_data
if [ ! -f "novel_v6_entities.jsonl" ]; then
    echo "数据集不存在，请先 SCP 传输。如需本地生成："
    echo "  python /data/novel_v6_data/dename_v6.py"
fi

echo ""
echo "=== 安装完成 ==="
echo "训练命令:"
echo "  cd /data/novel_v6_data"
echo "  bash launch_v6.sh"
echo ""
echo "或直接:"
echo "  llamafactory-cli train /data/novel_v6_data/args_v6_lf.yaml"
