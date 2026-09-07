#!/bin/bash
# ============================================================
# 搭建 LAC NER 环境 (Python 3.10 + paddlepaddle 2.6 + lac 2.1.2)
# 解决: Python 3.13 + paddlepaddle 3.x 不兼容 (paddle.fluid 被移除)
# ============================================================
set -e

LAC_ENV="/opt/lac_env"

# Step 1: 确保 conda 可用
if ! command -v conda &>/dev/null; then
    echo "=== [1/4] 安装 Miniconda ==="
    cd /tmp
    if [ ! -f Miniconda3-latest-Linux-x86_64.sh ]; then
        wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
    fi
    bash Miniconda3-latest-Linux-x86_64.sh -b -p /opt/miniconda3
    export PATH="/opt/miniconda3/bin:$PATH"
    conda init bash 2>/dev/null || true
    echo 'export PATH="/opt/miniconda3/bin:$PATH"' >> ~/.bashrc
else
    echo "=== [1/4] conda 已存在 ==="
fi

export PATH="/opt/miniconda3/bin:$PATH"

# Step 2: 建 lac_env (Python 3.10)
if [ ! -d "$LAC_ENV" ]; then
    echo "=== [2/4] 创建 lac_env (Python 3.10) ==="
    conda create -y -p "$LAC_ENV" python=3.10
fi

# Step 3: 装 paddlepaddle 2.6 + lac
echo "=== [3/4] 安装 paddlepaddle 2.6.1 + lac 2.1.2 ==="
"$LAC_ENV/bin/pip" install --quiet \
    paddlepaddle==2.6.1 \
    lac==2.1.2 \
    2>&1 | tail -5

# Step 4: 测试
echo "=== [4/4] 测试 LAC NER ==="
"$LAC_ENV/bin/python" -c "
from lac import LAC
lac = LAC(mode='ner')
result = lac.run('林风看着远方的山，心中暗想这大唐国恐怕要变天了。')
print('LAC 结果:', result)
# 统计实体
pers = [r for r in result if r.get('entity') in ('PER','PERSON')]
locs = [r for r in result if r.get('entity') in ('LOC','LOCATION')]
print(f'PER: {len(pers)} 个 -> {[r[\"word\"] for r in pers]}')
print(f'LOC: {len(locs)} 个 -> {[r[\"word\"] for r in locs]}')
print('LAC_OK')
"

echo ""
echo "============================================"
echo "LAC 环境就绪: $LAC_ENV"
echo "Python: $($LAC_ENV/bin/python --version)"
echo "用法: $LAC_ENV/bin/python dename_v6.py ..."
echo "============================================"
