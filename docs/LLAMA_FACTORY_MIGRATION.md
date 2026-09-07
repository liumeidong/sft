# LLaMA-Factory 迁移方案 & 代词/地名残留优化报告

> 生成日期: 2026-08-07
> 基于: train_v5.py + dename_v5.py 源码分析

---

## 一、当前训练方式完整分析

### 1.1 架构

```
                    ┌──────────────────────────────────────────┐
  xs/*.txt (5本)    │  dename_v5.py                            │
  宅猪小说原始文本   │  ┌────────────────────────────────────┐  │
  (GB18030编码)      │  │ 1. 正则检测高频人名 (say/do模式)    │  │
                    │  │ 2. 生成 2000 人名池 (随机中文名)    │  │
                    │  │ 3. 按 chunk 切分 (600字符)          │  │
                    │  │ 4. 人名 → 随机替换 (chunk内一致)    │  │
                    │  │ 5. 每 chunk 生成 2 个增强版本       │  │
                    │  │ 6. 去重 (前60字符)                  │  │
                    │  └────────────────────────────────────┘  │
                    └──────────────┬───────────────────────────┘
                                   │ novel_v5_randomized.jsonl
                                   │ (56,794 samples)
                                   │ SCP → 训练服务器 /data/
                    ┌──────────────┴───────────────────────────┐
  10.10.8.177       │  train_v5.py                             │
  3× RTX 3080 Ti    │  ┌────────────────────────────────────┐  │
  DDP+GLOO          │  │ PyTorch 2.6 + CUDA 12.4            │  │
                    │  │ Transformers 5.9 + PEFT 0.19       │  │
                    │  │ BitsAndBytes QLoRA (4-bit NF4)     │  │
                    │  │ LoRA: r=16 alpha=16 dropout=0.1    │  │
                    │  │ Targets: q,k,v,o,down_proj         │  │
                    │  │ LR=2e-5 cosine 2epoch accum=4      │  │
                    │  │ BF16 + gradient_checkpointing      │  │
                    │  └────────────────────────────────────┘  │
                    └──────────────┬───────────────────────────┘
                                   │ output_v5/adapter_model.safetensors
                                   │ (49MB LoRA weights)
                    ┌──────────────┴───────────────────────────┐
  192.168.2.149     │  serve_api.py / serve_v5_dual.py         │
  RTX 2080 Ti       │  ┌────────────────────────────────────┐  │
  (推理)            │  │ merge LoRA → 4bit推理                │  │
                    │  │ OpenAI-compatible API (8080)        │  │
                    │  │ ~4 tok/s (2080Ti) / ~8 tok/s (3080Ti)││
                    │  └────────────────────────────────────┘  │
                    └──────────────────────────────────────────┘
```

### 1.2 数据流核心逻辑

```python
# dename_v5.py 人名检测 (仅2种模式)
# 模式1: "XXX说/道/笑道..." → 对话标签提取
for m in re.finditer(r'([一-龥]{2,3})(?:说|道|笑道|问道|...)'):
    name = m.group(1)

# 模式2: "XXX伸手/点头/转身..." → 动作标签提取
for m in re.finditer(r'([一-龥]{2,3})(?:伸手|点头|转身|...)'):
    name = m.group(1)

# 过滤: 姓氏必须在515姓列表中
# 频率: min_count=15 才认定为主角
# 替换: 从2000人名池随机选，chunk内一致
```

### 1.3 训练配置 (V5)

| 参数 | 值 | 说明 |
|------|-----|------|
| model | Qwen3.5-9B | Gated DeltaNet + MoE 混合架构 |
| quantization | 4-bit NF4 | bitsandbytes |
| lora_r | 16 | rank=16 |
| lora_alpha | 16 | alpha/r=1 |
| lora_dropout | 0.1 | dropout |
| lora_target | q_proj,v_proj,k_proj,o_proj,down_proj | 注意力+MLP |
| learning_rate | 2e-5 | 中等 |
| epochs | 2 | 2个epoch |
| batch_size | 1 | 单卡batch |
| gradient_accum | 4 | 有效batch=8 |
| max_length | 512 | 截断长度 |
| scheduler | cosine | 0.03 warmup |
| optimizer | adamw_8bit | 8-bit Adam |
| backend | GLOO (DDP) | kernel 4.18 兼容 |
| bf16 | True | 半精度 |

### 1.4 自定义脚本的局限性

| 问题 | 影响 |
|------|------|
| **手动 chat 模板拼接** | 格式脆弱，不同版本易出错；无 tokenizer chat_template 集成 |
| **无 DeepSpeed** | 内存瓶颈，batch=1 效率低 |
| **无内置评估** | eval loss 需手动计算，无 per-dataset 评估 |
| **GLOO backend** | 通信慢，仅 2×3080Ti 训练 |
| **无训练监控** | 无 wandb/tensorboard 集成 |
| **数据格式硬编码** | 只能处理 `{instruction,output}`，扩展性差 |
| **Qwen3.5 架构兼容** | Gated DeltaNet + MoE 非标准 Transformer，需特别处理 |

---

## 二、LLaMA-Factory 迁移方案

### 2.1 LLaMA-Factory 优势

| 能力 | 自研脚本 | LLaMA-Factory |
|------|----------|---------------|
| 数据模板 | 手动拼接 | 内置 50+ 模板（含 Qwen） |
| LoRA/QLoRA | 手动配置 | 配置文件声明式 |
| DeepSpeed | ❌ 不可用 | ✅ ZeRO-2/3 自动 |
| Flash Attention | ❌ | ✅ 自动检测启用 |
| 训练监控 | ❌ | ✅ TensorBoard/W&B |
| 评估指标 | ❌ | ✅ BLEU/ROUGE/Chat |
| 多卡训练 | GLOO (慢) | NCCL (快) |
| Qwen3.5 支持 | ⚠️ 手动适配 | ✅ 社区已验证 |
| 增量训练 | ❌ | ✅ 支持 resume |
| 模型导出 | ❌ | ✅ merge & 导出 ONNX |

### 2.2 迁移步骤

#### Step 1: 环境准备

```bash
# 在训练服务器 (10.10.8.177) 上
cd /opt
git clone https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
conda create -n lf python=3.11 -y
conda activate lf
pip install .[qwen,qlora]  # 安装 Qwen + QLoRA 支持
```

> **关键依赖**: LLaMA-Factory 支持 Qwen3.5 系列。Qwen3.5-9B 的 Gated DeltaNet + MoE 架构需要 transformers >= 5.0，LLaMA-Factory 已在社区适配。

#### Step 2: 数据准备

将现有 `novel_v5_randomized.jsonl` 转换为 LLaMA-Factory 支持的格式。

**格式 A: Alpaca (推荐，与现有数据兼容)**

LLaMA-Factory 自动识别 `instruction`/`input`/`output` 或 `conversations` 字段：

```jsonl
{"instruction": "写一段修仙小说。", "input": "", "output": "随机化人名后的文本..."}
```

> 现有数据已是 `{instruction, output}` 格式，可直接使用。

**格式 B: ShareGPT (更优，利用系统/用户/助手角色)**

```jsonl
{
  "conversations": [
    {"from": "system", "value": "你是一位才华横溢的小说作家，擅长..."},
    {"from": "user", "value": "写一段修仙小说。"},
    {"from": "assistant", "value": "随机化人名后的文本..."}
  ]
}
```

#### Step 3: 配置文件 (`novel_v5_lora.yaml`)

```yaml
### 模型
model_name_or_path: /data/models/Qwen3.5-9B
trust_remote_code: true

### 方法
stage: sft
do_train: true
finetuning_type: lora
quantization_bit: 4
quantization_method: nf4
double_quantization: true

### 数据
dataset: novel_v5
template: qwen2.5  # 或 qwen3.5，取决于 tokenizer 版本
cutoff_len: 512
max_samples: 56794
preprocessing_num_workers: 8
overwrite_cache: true
tokenize_first: true

### LoRA 配置
lora_rank: 8
lora_alpha: 16
lora_dropout: 0.15
lora_target: q_proj,v_proj,k_proj,o_proj  # 移除 down_proj，专注注意力

### 训练
output_dir: /data/output_v6_lf
logging_steps: 20
save_steps: 500
save_strategy: steps
save_total_limit: 3
load_best_model_at_end: true
metric_for_best_model: eval_loss
greater_is_better: false

num_train_epochs: 2.0
per_device_train_batch_size: 1
gradient_accumulation_steps: 4
learning_rate: 1e-5  # 降低，防止过拟合
lr_scheduler_type: cosine
warmup_ratio: 0.03
weight_decay: 0.01
bf16: true
optim: adamw_torch  # 或 adamw_8bit
dataloader_num_workers: 0

### DeepSpeed (可选，ZeRO-2)
# deepspeed: /opt/LLaMA-Factory/examples/deepspeed_z2.json

### 评估
val_size: 0.03
eval_strategy: steps
eval_steps: 500
per_device_eval_batch_size: 1
eval_accumulation_steps: 16

### 输出
plot_training: true
report_to: tensorboard
run_name: novel_v5_lora
seed: 42
```

#### Step 4: 注册数据集

创建 `dataset_info.json`：

```json
{
  "novel_v5": {
    "file_name": "novel_v5_randomized.jsonl",
    "formatting": "alpaca",
    "columns": {
      "prompt": "instruction",
      "query": "input",
      "response": "output"
    }
  }
}
```

或者在 `args.yaml` 中使用 `dataset: novel_v5#file` 指向直接文件路径。

#### Step 5: 训练命令

```bash
# 单卡 (3080 Ti)
cd /opt/LLaMA-Factory
conda activate lf

llamafactory-cli train args.yaml  # args.yaml 为上述配置

# 多卡 (2×3080 Ti)
llamafactory-cli train --num_processes 2 args.yaml

# 或使用 accelerate 启动
accelerate launch --num_processes 2 \
  src/train.py args.yaml
```

#### Step 6: 模型合并

```bash
llamafactory-cli export \
  --model_name_or_path /data/models/Qwen3.5-9B \
  --adapter_name_or_path /data/output_v6_lf \
  --template qwen2.5 \
  --export_dir /data/output_v6_lf_merged \
  --export_quantization_bit 4
```

---

## 三、代词/地名残留问题 — 根因分析

### 3.1 问题现象

模型输出时仍会：
- ❌ 出现**原始小说中的地名**（如"龙国"、"玄天大陆"等）
- ❌ 出现**原始小说中的代词性引用**（"那位前辈"等上下文指代）
- ❌ 偶尔重现**训练数据中的人名**（虽有随机化但仍残留）

### 3.2 根因

| 层次 | 原因 | 严重度 |
|------|------|--------|
| **数据层** | dename_v5.py **只替换人名**，**不替换地名/地名** | 🔴 核心 |
| **数据层** | 人名检测仅用 2 种正则模式，漏检率高 | 🔴 核心 |
| **数据层** | 56,794 样本全部来自 5 本小说，模型记忆整段文本 | 🟡 |
| **训练层** | LoRA r=16 过大，记忆能力强于风格学习能力 | 🟡 |
| **训练层** | max_length=512 但小说章节很长，信息密度高 | 🟡 |
| **架构层** | Qwen3.5 MoE 多专家，某些专家专门"记住"内容 | 🟠 |

### 3.3 dename_v5.py 人名检测的盲区

```python
# 当前检测模式:
# 1. "XXX说/道/笑道..."  — 仅检测对话标签前的名字
# 2. "XXX伸手/点头/转身..." — 仅检测动作前的名字

# 以下类型完全未检测:
# ❌ 地名: "龙国"、"玄天大陆"、"青云宗"
# ❌ 门派名: "天机阁"、"幽冥殿"
# ❌ 法宝名: "诛仙剑"、"乾坤袋"
# ❌ 境界名: "金丹期"、"元婴期"、"化神期" (这些是风格元素，但可能被记住)
# ❌ 人名变体: 通过"他/她/它"指代的名字（上下文引用）
# ❌ 非对话/动作语境中的人名
```

---

## 四、优化方案

### 4.1 方案一: 数据清洗增强（推荐，优先级最高）

**核心思路**: 用 NLP 实体识别代替正则，覆盖所有实体类型。

```python
# 替代 dename_v5.py 的 extract_names_regex()

# 方案 A: 使用 LAC (百度中文 NER)
from lac import LAC
lac = LAC(mode='ner')
# lac.run("龙国皇帝在天机阁中修炼") → [(龙国, LOC), (天机阁, ORG), (修炼, O)]

# 方案 B: 使用 pkuseg + 自定义词典
import pkuseg
seg = pkuseg.pkuseg(user_dict=["人名","地名","门派名","法宝名"])
# seg.cut("牧神记主角在龙国") → 识别 PER/LOC/ORG

# 方案 C: 使用 HanLP (轻量版)
# hanlp.load(hanlp.pretrained.POSTAG.CLOSED_V6_ZH).tokenize(...)
```

**扩展检测策略**:

```python
ENTITY_TYPES = {
    "PER": "人名",      # 替换为随机中文名
    "LOC": "地名",      # 替换为通用地名模板
    "ORG": "组织名",    # 替换为通用门派名
    "ITEM": "法宝名",   # 替换为通用法宝名
}

PLACE_TEMPLATES = ["某地", "远方", "那片土地", "异世界", "某个大陆", "遥远的国度"]
ORG_TEMPLATES = ["某门派", "那个宗门", "某组织", "异世势力"]
ITEM_TEMPLATES = ["某法宝", "那件宝物", "某利器", "异世神物"]
```

**改进后的数据生成流程**:

```
1. 读取小说文本
2. 用 LAC/pkuseg 做全量 NER
3. 按实体类型分类替换:
   - PER → 随机中文名 (保持chunk内一致)
   - LOC → 随机地名模板
   - ORG → 随机门派名
   - ITEM → 随机法宝名
4. 上下文引用替换 ("他/她" → 具体角色名)
5. 多版本增强 (每chunk 2-3版本)
6. 输出 JSONL
```

### 4.2 方案二: 训练策略优化

**降低记忆能力的参数调整**:

```yaml
# 对比 V5 vs V6 (推荐)
lora_rank: 8        # V5: 16 → 降低，减少记忆容量
lora_alpha: 16      # 保持不变
lora_dropout: 0.2   # V5: 0.1 → 提高，增加正则化
lora_target:        # 移除 down_proj，仅注意力层
  - q_proj
  - v_proj
  - k_proj
  - o_proj
learning_rate: 1e-5  # V5: 2e-5 → 降低
num_train_epochs: 1.5 # V5: 2 → 降低
max_length: 384      # V5: 512 → 缩短，减少信息密度
```

**为什么移除 down_proj**:
- `down_proj` 是 MLP 的投影层，参与内容表征
- 仅保留注意力层 (q,k,v,o) 让模型学习**风格而非内容**
- 注意力层负责"怎么写"，MLP 层负责"写什么"

### 4.3 方案三: DPO 偏好优化（进阶）

在完成 SFT 后，用 DPO (Direct Preference Optimization) 进一步优化：

```
正样本: 风格浓郁但无具体实体引用的文本
负样本: 包含原始小说人名/地名的文本

DPO 奖励模型会惩罚出现训练数据实体的行为。
```

```yaml
# DPO 配置 (在 LLaMA-Factory 中)
stage: dpo
beta: 0.1
pref_beta: 0.1
sft_dpo_alpha: 1.0  # 同时保留 SFT 损失
```

### 4.4 方案四: 数据增强 — 多源泛化

```python
# 当前: 仅5本宅猪小说 → 风格单一
# 改进: 添加更多风格相似但实体不同的数据源

ADDITIONAL_SOURCES = [
    "我吃西红柿小说",   # 吞噬星空、星辰变等
    "辰东小说",          # 完美世界、遮天
    "萧鼎小说",          # 凡人修仙传
    "忘语小说",          # 凡人修仙传续
]

# 目标: 风格一致性高，但人名/地名完全不同
# 让模型学到"修仙小说风格"而非"宅猪小说内容"
```

### 4.5 优化路线图

```
Phase 1 (立即可做) ──────────────────────────────────────────────
├── 4.2 降低 LoRA r 从 16→8
├── 4.2 提高 dropout 从 0.1→0.2
├── 4.2 移除 down_proj target
├── 4.2 降低 LR 从 2e-5→1e-5
└── 4.1 用 LAC/pkuseg 替换正则检测，覆盖地名/组织名

Phase 2 (中期) ──────────────────────────────────────────────────
├── 切换到 LLaMA-Factory 训练
├── 启用 DeepSpeed ZeRO-2 提升训练效率
├── 添加 tensorboard 监控 eval loss 趋势
└── 测试 max_length=384 vs 512 的效果

Phase 3 (进阶) ─────────────────────────────────────────────────
├── DPO 偏好优化: 惩罚具体实体引用
├── 添加更多作者的小说数据 (10+ 本)
├── 构建"风格一致性"评估集
└── 对比实验: r=8 vs r=16, LR=1e-5 vs 2e-5
```

---

## 五、实施清单

- [ ] **环境**: 在 10.10.8.177 安装 LLaMA-Factory
- [ ] **数据**: 用 LAC/pkuseg 重写 dename_v5.py，输出 V6 数据
- [ ] **配置**: 创建 `novel_v6_lora.yaml` (见上方配置)
- [ ] **训练**: 先用 10% 数据快速验证 (~30分钟)
- [ ] **评估**: 人工评估 20 条生成文本，检查实体残留率
- [ ] **迭代**: 根据评估结果调整参数，重新训练
- [ ] **部署**: 合并 LoRA，更新 serve_v5_dual.py 指向新权重

---

## 参考来源

- [LLaMA-Factory GitHub](https://github.com/hiyouga/LLaMA-Factory) — 开源大模型微调框架
- [Qwen3.5 技术报告](https://qwenlm.github.io/blog/qwen3.5/) — 模型架构详情
- [Chinese NER with LAC](https://github.com/baidu/lac) — 百度中文实体识别
- [pkuseg 中文分词](https://github.com/lancopku/pkuseg-python) — 北大中文分词工具
