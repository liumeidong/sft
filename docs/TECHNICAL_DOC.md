# Qwen3.5-9B 小说风格微调与部署 — 完整技术文档

> 本文档记录了使用 Qwen3.5-9B（Qwen/Qwen3.5-9B）进行小说创作风格微调的完整流程、遇到的问题及解决方案。

---

## 目录

1. [环境与硬件](#1-环境与硬件)
2. [方案设计](#2-方案设计)
3. [数据准备](#3-数据准备)
4. [第一版训练（纯文本续写）](#4-第一版训练纯文本续写)
5. [问题汇总与解决](#5-问题汇总与解决)
6. [模型部署](#6-模型部署)
7. [第二版训练（指令格式·抗过拟合）](#7-第二版训练指令格式抗过拟合)
8. [使用指南](#8-使用指南)
9. [总结与建议](#9-总结与建议)

---

## 1. 环境与硬件

### 训练服务器（10.10.8.177）

| 组件 | 规格 |
|------|------|
| GPU | 3× NVIDIA RTX 3080 Ti (12GB×3 = 36GB) |
| CPU | 8 vCPU (Intel Xeon Gold 6130) |
| 内存 | 31GB |
| 系统盘 | 100GB |
| 数据盘 | 300GB (/data) |
| OS | Rocky Linux 8.10 |
| CUDA | Driver 13.2 |
| Python | 3.13 (Miniconda → /opt/sft-venv) |

### 部署服务器（192.168.2.149）

| 组件 | 规格 |
|------|------|
| GPU | 1× NVIDIA RTX 2080 Ti (11GB) |
| CPU | 8 vCPU |
| 内存 | 31GB |
| OS | Rocky Linux 8.10 |
| CUDA | Driver 535 (CUDA 12.2) |
| Python | 3.11 |

---

## 2. 方案设计

### 模型选型

选用 **Qwen/Qwen3.5-9B**（Apache 2.0 协议），理由：
- 9B 参数量适中，适合 12GB 消费级显卡
- 原生支持 262K 上下文
- 中文能力顶级
- 独特的 Gated DeltaNet + MoE 混合架构

> ⚠️ Qwen3.5-9B 不是标准 Transformer，包含 Gated DeltaNet 层 + MoE，对微调框架有一定兼容性要求。

### 微调方法：QLoRA

| 方案 | 显存需求 | 单卡 12GB | 备注 |
|------|:---:|:---:|------|
| 全量微调 (BF16) | ~60GB | ❌ | 不可能 |
| LoRA (BF16) | ~22GB | ❌ | 勉强不够 |
| **QLoRA (4-bit)** | ~8-10GB | ✅ | 唯一可行方案 |

QLoRA 关键配置：
- 4-bit NormalFloat 量化 + 双重量化
- BF16 计算精度
- 8-bit AdamW 优化器

### 训练框架

- **PyTorch 2.6.0+cu124** — CUDA 12.4 编译，前向兼容驱动 535+
- **Transformers 5.9.0** — 原生支持 Qwen3_5 架构
- **PEFT 0.19.1** — LoRA 注入
- **BitsAndBytes 0.49.2** — 4-bit 量化
- **torchrun DDP** — 多卡分布式训练
- ~~DeepSpeed~~ — 因 CUDA toolkit 缺失无法使用

### LoRA 配置

#### V1（内容记忆，已弃用）

| 参数 | 值 |
|------|:---:|
| rank | 64 |
| alpha | 128 |
| dropout | 0.05 |
| 目标模块 | all-linear |
| 可训练参数 | 116M (1.28%) |

#### V2（风格迁移，当前推荐）

| 参数 | 值 |
|------|:---:|
| rank | 16 |
| alpha | 32 |
| dropout | 0.1 |
| 目标模块 | q_proj, v_proj, k_proj, o_proj, gate_proj, up_proj, down_proj |
| 可训练参数 | ~30M (0.33%) |

> **关键变化**: V2 降低 rank 以减少过拟合/记忆化，提高 dropout 增加泛化。

---

## 3. 数据准备

### 训练数据

5 本宅猪中文网络小说（GBK 编码）：

| 书名 | 大小 | 章节数 |
|------|------|:---:|
| 牧神记 | 12.5MB | 1,051 |
| 帝尊 | 11.5MB | 1,630 |
| 人道至尊 | 10.4MB | 1,507 |
| 临渊行 | 7.3MB | 961 |
| 独步天下 | 7.0MB | 1,834 |

**处理流程**：

1. **编码检测与统一**: 全部转为 UTF-8
2. **头尾清理**: 移除网站 URL、广告、分隔符
3. **分章**: 按 `第X章` 正则匹配
4. **切块**: 每 800 字符为一段（~400 tokens）
5. **去重**: 按首句哈希去重

### V1 数据格式（纯文本续写）⚠️ 导致过拟合

```jsonl
{"text": "第一章 穿越\n\n林逸睁开眼的时候，发现自己躺在一张陌生的床上。天窗透进微弱的晨光..."}
```

### V2 数据格式（指令格式）✅ 推荐

```jsonl
{"instruction": "以仙侠小说的文风写一段情节：", "output": "群山起伏，雾气袅袅升起..."}
{"instruction": "写一段关于「初入宗门」的故事：", "output": "秦牧踏入山门的那一刻..."}
```

**V2 指令策略**：
- 50% 通用风格指令 + 50% 主题类指令
- 随机从 16 种风格模板 + 35 个多样性主题中抽取
- 避免指令与输出之间形成固定模式

---

## 4. 第一版训练（纯文本续写）

### 训练配置

```bash
Model: Qwen3.5-9B (4-bit QLoRA)
Data: 21,495 chunks (纯文本)
Max Length: 512
Epochs: 3
Batch Size: 1 × 3 GPUs × 3 grad_acc
Effective Batch: 9
LR: 2e-4, Cosine, Warmup: 200
Total Steps: 6,807
```

### 训练历程

| 阶段 | 卡数 | 步数 | Loss | 说明 |
|------|:---:|------|------|------|
| 初始 | 1 GPU | 0-2000 | 3.43→2.64 | 跑通单卡 |
| 双卡尝试 | 2 GPU | — | — | NCCL 崩溃 (内核 4.18) |
| 从 2000 续训 | 1 GPU | 2000-3500 | 2.64→2.20 | 单卡稳定 |
| 升级三卡 | 3 GPU | 3000-6807 | 2.20→1.63 | 最终收敛 |

**最终效果**: Loss 从 3.43 降至 1.63 (↓52.5%)

### V1 的问题

训练完成后测试发现：
- **记住了训练数据中的人名/地名**（如：秦牧、林逸、司婆婆等）
- **目标需求**: 模仿写作风格，而非记忆小说内容

**根因分析**：
1. 3 epochs 过多 → 过度拟合
2. LoRA r=64 容量过大 → 有足够参数记住专有名词
3. 纯文本格式 → 模型学到的就是"预测下一个 token"，自然会输出训练数据中的内容
4. 数据量小（21K chunks）× 来源有限（5 本同一作者的小说）

---

## 5. 问题汇总与解决

### 5.1 环境问题

| 问题 | 原因 | 解决方案 |
|------|------|---------|
| Conda 26.x ToS 错误 | 新版 conda 需要接受服务条款 | 改用 `python -m venv` |
| DeepSpeed 安装失败 | 缺少 CUDA toolkit (nvcc) | 使用 torchrun DDP 替代 |
| pip 下载超时 | 网络不稳定 | 配置 HTTP 代理 `10.10.1.39:7897` |

### 5.2 训练问题

| 问题 | 原因 | 解决方案 |
|------|------|---------|
| OOM on 12GB GPU | vocab=248K, logits 过大 | max_length=512, QLoRA 4-bit |
| Trainer tokenizer arg 错误 | Transformers 5.x API 变更 | 移除 `tokenizer=` 参数 |
| labels 格式错误 | 嵌套层级问题 | 使用 DataCollatorForLanguageModeling |
| OOM at loss computation | logits.float() 占用过大 | max_length 512 + 单卡 |
| device_map 不拆分 | bitsandbytes 4-bit 不支持多卡拆分 | 使用 DDP，每卡加载独立模型 |

### 5.3 NCCL / GPU 问题

| 问题 | 症状 | 原因 | 解决方案 |
|------|------|------|---------|
| NCCL 崩溃 (双卡) | SIGABRT, ncclCommWatchdog | 内核 4.18 < NCCL 要求的 5.5.0 | 切换单卡 → 最终切换三卡 |
| NCCL 再次崩溃 (三卡) | CUDA error: unspecified launch failure | 同上，内核版本导致多 GPU 通信不稳定 | 单卡续训到 checkpoing-2000 |
| GPU 0 "Unknown Error" | NCCL 崩溃后驱动状态损坏 | PCI 设备残留 | `echo 1 > /sys/bus/pci/.../remove` + 重启 |
| fish-speech 占用 GPU 0 | Docker 容器运行 | 自动启动的服务 | `docker stop fish-speech` |

### 5.4 部署问题

| 问题 | 原因 | 解决方案 |
|------|------|---------|
| `qwen3_5` 架构不识别 | transformers 4.57 不支持 Qwen3.5 | 升级到 5.9.0+ |
| transformers 5.x 需 Python 3.10+ | Python 3.9 太旧 | 安装 Python 3.11 |
| torch 2.12 不兼容 CUDA 12.0 | CUDA 驱动 535 太旧 | 降级到 torch 2.6.0+cu124 |
| torch 2.6 安装失败 | typing-extensions 依赖冲突 | `--no-deps` 安装 + 手动补依赖 |
| transformers 5.10.1 + torch 2.5.1 | `float8_e8m0fnu` 属性缺失 | 版本对齐 transformers 5.9.0 |
| ModelScope 缺 Python 模型文件 | modelscope 不含 modeling_*.py | 换用 huggingface_hub 下载 |
| `device_map="auto"` 导致 OOM | 多 DDP worker 抢同一 GPU | 改为 `device_map={"": local_rank}` |

### 5.5 过拟合问题

| 问题 | 原因 | 解决方案 |
|------|------|---------|
| 输出包含训练数据专有名词 | LoRA r=64 + 3 epochs | V2: r=16 + 1 epoch + 指令格式 |
| 模型记忆而非学习风格 | 纯文本续写格式 | V2: 多样化指令 + 主题模板 |

---

## 6. 模型部署

### 6.1 V1 部署架构

```
训练服务器 (10.10.8.177)                    部署服务器 (192.168.2.149)
┌─────────────────────┐                    ┌──────────────────────┐
│  /data/output/       │  ──SCP──>           │  /data/model/        │
│  adapter_model.bin   │  (445MB)            │  adapter_model.bin   │
│  adapter_config.json │                    │  demo.py             │
└─────────────────────┘                    │  webdemo.py          │
                                           │  Qwen3.5-9B/ (19GB) │
                                           └──────────────────────┘
                                                   │
                                          FastAPI + Uvicorn
                                                   └── :8080
```

### 6.2 推理环境

```bash
# 安装依赖 (Python 3.11)
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install transformers==5.9.0 peft bitsandbytes fastapi uvicorn

# 启动服务
tmux new-session -d -s novel 'python3.11 /data/model/webdemo.py'
```

### 6.3 API 接口

**健康检查**:
```bash
curl http://192.168.2.149:8080/health
# {"ok":true,"model":"Qwen3.5-9B + Novel Style LoRA"}
```

**生成文本**:
```bash
curl -X POST http://192.168.2.149:8080/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "第一章 穿越\n\n",
    "max_tokens": 512,
    "temperature": 1.0,
    "top_p": 0.92,
    "top_k": 60,
    "repetition_penalty": 1.15
  }'
```

### 6.4 生成参数说明

| 参数 | 推荐值 | 说明 |
|------|:---:|------|
| temperature | 0.8-1.2 | 越高越随机，越低越确定 |
| top_p | 0.9-0.95 | nucleus sampling |
| top_k | 50-60 | 限制候选 token 数 |
| repetition_penalty | 1.1-1.2 | 抑制重复 |
| no_repeat_ngram_size | 3 | 禁止 3-gram 重复 |

---

## 7. 第二版训练（指令格式·抗过拟合）

### 改进要点

| 维度 | V1 | V2 |
|------|-----|-----|
| 数据格式 | 纯文本续写 | 指令-输出对 |
| LoRA rank | 64 | 16 |
| LoRA alpha | 128 | 32 |
| Dropout | 0.05 | 0.10 |
| Epochs | 3 | 1 |
| 学习率 | 2e-4 | 1e-4 |
| 样本数 | 21,495 | 30,351 |
| 数据多样性 | 低（5 本同一作者） | 高（16 种指令 × 35 种主题） |

### 训练配置

```bash
Model: Qwen3.5-9B (4-bit QLoRA)
Data: 30,351 instruction-output pairs
Max Length: 768
Epochs: 1
Batch Size: 1 × 3 GPUs × 4 grad_acc
Effective Batch: 12
LR: 1e-4, Cosine, Warmup: 100
Total Steps: 2,454
Estimated Time: ~9.5 hours
```

### 进度（截至文档撰写时）

| 指标 | 值 |
|------|------|
| 当前步数 | ~430/2,454 (17.5%) |
| Loss | 2.75 → 2.65（持续下降） |
| 预计完成 | ~11 小时 |

---

## 8. 使用指南

### 8.1 命令行推理

```bash
ssh root@192.168.2.149
python3.11 /data/model/demo.py "第一章 穿越"
```

### 8.2 Python 代码推理

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

MODEL_PATH = "/data/model/Qwen3.5-9B/Qwen/Qwen3___5-9B"
ADAPTER_PATH = "/data/model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, trust_remote_code=True, dtype=torch.bfloat16,
    device_map="auto",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16),
)
model = PeftModel.from_pretrained(model, ADAPTER_PATH)
model.eval()

prompt = "第一章 穿越\n\n"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(
    **inputs, max_new_tokens=512,
    temperature=1.0, top_p=0.9, top_k=60,
    repetition_penalty=1.15, do_sample=True,
    no_repeat_ngram_size=3,
)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### 8.3 服务管理

```bash
# 查看日志
tmux attach -t novel

# 重启服务
tmux kill-session -t novel
tmux new-session -d -s novel 'python3.11 /data/model/webdemo.py'

# 检查 GPU
nvidia-smi
```

### 8.4 关键文件路径

| 服务器 | 路径 | 说明 |
|------|------|------|
| 10.10.8.177 | `/data/models/Qwen3.5-9B/` | 基座模型 (19GB) |
| 10.10.8.177 | `/data/output/adapter_model.safetensors` | V1 LoRA (445MB) |
| 10.10.8.177 | `/data/output_v2/` | V2 LoRA (训练中) |
| 10.10.8.177 | `/data/novel_instruct.jsonl` | V2 训练数据 (71MB) |
| 10.10.8.177 | `/data/train_v2.py` | V2 训练脚本 |
| 192.168.2.149 | `/data/model/adapter_model.safetensors` | 部署的 LoRA |
| 192.168.2.149 | `/data/model/webdemo_v2.py` | Web API 服务 |
| 192.168.2.149 | `/data/model/demo.py` | CLI Demo |

---

## 9. 总结与建议

### 关键经验

1. **QLoRA 是 12GB 显卡的唯一可行方案** — 全量微调显存需求是 QLoRA 的 6-8 倍
2. **内核版本至关重要** — NCCL 多 GPU 通信在 4.18 内核不稳定，建议 5.5+ 或使用单卡
3. **过拟合是真实问题** — 降低 rank、减少 epoch、增加数据多样性是关键
4. **指令格式优于纯文本** — 对于风格迁移任务，指令格式让模型学习"理解需求→生成风格"而非"记住文本→续写"
5. **版本对齐至关重要** — transformers/torch/CUDA 驱动的版本链必须匹配
6. **模型文件下载** — ModelScope 可能缺 Python 模型文件，huggingface_hub 更完整

### 推荐的最佳实践

| 场景 | 推荐参数 |
|------|---------|
| 风格迁移（少量数据） | r=16, alpha=32, dropout=0.1, 1 epoch |
| 指令微调 | r=32-64, alpha=64-128, dropout=0.05, 1-2 epochs |
| 领域知识注入 | r=64, alpha=128, 2-3 epochs（注意过拟合风险） |

### 后续改进方向

1. 在训练数据中混入通用写作数据，降低对特定作者的依赖
2. 使用 DPO (Direct Preference Optimization) 进行人类偏好对齐
3. 升级内核到 5.5+ 以获得稳定的多 GPU NCCL 通信
4. 考虑使用 vLLM 进行生产级推理部署（支持 Qwen3.5 MTP 加速）

---

> 文档生成时间：2026-06-04
> 训练状态：V2 训练进行中（~430/2454 步）

## V3-V5 迭代演进

### V3（去名化数据 · 单卡稳定）
- **数据**: 人名替换为占位符（37,375 样本）
- **参数**: LoRA r=8, lr=1e-4, dropout=0.15, 单卡
- **结果**: 无内容记忆，但输出 [主角]、[师父] 等占位符 —— 不实用

### V4（低 LR + 注意力层 · 矫枉过正）
- **策略**: 降低容量防止记忆
- **参数**: LR=5e-6, target=[q_proj,v_proj], r=8, dropout=0.2
- **结果**: Eval Loss 3.29（太高），风格学得不充分，输出仍为占位符

### V5（名字随机化 · 核心突破）✅
- **策略**: 训练时随机化人名（每次 epoch 不同名字），而非替换为占位符
- **数据**: 56,794 样本（每段生成 2 个不同人名版本）
- **参数**: LR=2e-5, r=16, target=[q,v,k,o,down_proj], dropout=0.1, 2 epoch
- **训练**: DDP+GLOO 双卡 3080 Ti，~66 小时
- **Eval Loss**: 3.12 → 2.84（收敛）
- **结果**: ✅ 输出真实人名，风格浓郁，无过拟合

**V5 关键改进对比**:

| 维度 | V4 | V5 |
|------|-----|-----|
| 人名处理 | 替换为 [主角] | 随机化为真实人名 |
| 数据多样性 | 1x | 等效 ~100x |
| 输出 | 占位符 | **真实人名** |
| 训练参数 | ~1.1M | ~28M（r=16+5模块） |
| Eval Loss | 3.29 | **2.84** |

### 部署服务器

| 服务器 | GPU | 速度 | 端口 |
|--------|-----|------|------|
| 192.168.2.149 | RTX 2080 Ti 11G | ~4 tok/s | 8080 |
| 10.10.8.177 | RTX 3080 Ti x3 | ~8 tok/s | 8080 |

### 未来方向

1. 更大数据: 增加更多小说源，提升风格多样性
2. Flash Linear Attention: 升级 CUDA driver 以启用硬件加速推理
3. 更多 epoch: V5 在 2 个 epoch 后 eval loss 收敛，可尝试 3-4 epoch
