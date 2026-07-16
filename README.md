# Qwen3.5-9B 小说风格微调 (Novel Style Fine-tuning)

基于 Qwen3.5-9B 模型，对 5 部宅猪网络小说进行 LoRA 微调，让模型学习修仙/玄幻小说的写作风格。

## 版本演进

| 版本 | 策略 | Eval Loss | 特点 |
|------|------|-----------|------|
| V1 | 原始小说数据 | 2.72 | 过度拟合，输出训练数据人名 |
| V2 | DDP 多卡训练 | 2.72 | NCCL 在 kernel 4.18 不稳定崩溃 |
| V3 | 人名替换为占位符 `[主角]` | 2.72 | 输出占位符，不实用 |
| V4 | 低 LR + 注意力层 + 强正则化 | 3.29 | 风格太淡，矫枉过正 |
| **V5** | **人名随机化 + 平衡参数** | **2.84** | ✅ **真实人名，风格浓郁** |

## 项目结构

```
sft/
├── training/         # LoRA 训练脚本
│   ├── train_v3.py    # 单卡基础训练
│   ├── train_v4.py    # V4 训练（低 LR + 注意力层）
│   ├── train_v4_ddp.py # V4 DDP+GLOO 双卡训练
│   └── train_v5.py    # V5 训练（名字随机化 + 平衡参数）
├── deploy/           # 推理服务代码
│   ├── serve_api.py     # 单卡 API 服务
│   ├── serve_v5_dual.py # 双卡 API 服务
│   ├── webdemo_api.py   # 优化版 API
│   └── auto_deploy.sh   # 自动部署脚本
├── tools/            # 数据处理工具
│   ├── dename_fast.py  # 快速人名提取+替换
│   ├── dename_v5.py    # V5 名字随机化数据生成
│   └── merge_lora.py   # LoRA 权重合并
├── scripts/          # 启动脚本
│   └── launch_v3.sh
├── docs/             # 文档
│   ├── TECHNICAL_DOC.md # 完整技术文档
│   └── quest.md        # 微调策略指南
└── data/             # 训练数据 (git-lfs)
    ├── novel_denamed.jsonl       # V3/V4 去名化数据
    └── novel_v5_randomized.jsonl # V5 名字随机化数据
```

## 快速开始

### API 使用

```bash
curl -X POST http://<server>:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"novel-gen","messages":[{"role":"user","content":"写一段修仙小说。"}],"max_tokens":1024,"temperature":0.9}'
```

### 训练

```bash
# V5 双卡 DDP+GLOO 训练
torchrun --nproc_per_node=2 train_v5.py \
  --data_path /data/novel_v5.jsonl \
  --output_dir /output/v5 \
  --learning_rate 2e-5 \
  --lora_r 16 --lora_alpha 16
```

## 关键优化方案

### 反过拟合
- **方案**: 训练时随机化人名（每次 epoch 不同名字），而非替换为占位符
- **效果**: 模型学会"生成名字"而非"记住名字"

### 双卡训练
- **后端**: GLOO（非 NCCL，兼容 kernel 4.18）
- **命令**: `torchrun --nproc_per_node=2 --master_port=29500`

### 推理加速
- 2080 Ti: ~4 tok/s (4-bit QLoRA)
- 3080 Ti: ~8 tok/s

## 部署服务器

| 服务器 | GPU | 端口 |
|--------|-----|------|
| 192.168.2.149 | RTX 2080 Ti 11G | 8080 |
| 10.10.8.177 | RTX 3080 Ti x3 | 8080 |

## 环境要求

- Python 3.10+
- PyTorch 2.6+ (CUDA 12.4)
- transformers 5.x
- bitsandbytes 0.49.2
- peft, datasets
- flash-linear-attention (可选，针对 DeltaNet 架构加速)