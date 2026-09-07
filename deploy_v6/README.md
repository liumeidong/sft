# LLaMA-Factory V6 部署包

## 背景

从 V5 (自定义 train_v5.py + GLOO DDP) 切换到 LLaMA-Factory QLoRA。

### V5 → V6 关键变化

| 项 | V5 | V6 |
|----|----|----|
| 训练框架 | 自定义 PyTorch 脚本 | LLaMA-Factory |
| 分布式 | DDP + GLOO | 原生 NCCL (加速) |
| LoRA r | 16 | **8** (减少过拟合) |
| LoRA targets | q,k,v,o,down_proj | **q,k,v,o** (移除 down_proj) |
| dropout | 0.1 | **0.2** (强化正则化) |
| LR | 2e-5 | **1e-5** (降低过拟合) |
| epochs | 2 | **1.5** |
| 实体替换 | 仅人名 (2 条正则) | **NER 全量实体** (人名+地名+组织+物品) |
| 监控 | 无 | TensorBoard |

### 解决的问题

**代词/地名残留** — V5 的 `dename_v5.py` 只替换人名（2 种正则模式），地名、组织名、法宝名完全未处理，导致训练数据中大量原始小说实体残留。模型在推理时输出这些残留实体。

V6 使用 LAC 中文 NER 自动识别 PER/LOC/ORG/ITEM 四种实体类型，全部替换。NER 不可用时自动 fallback 正则。

## 目录结构

```
deploy_v6/
├── README.md                    ← 本文件
├── config/
│   ├── llama_factory_config.yaml ← LLaMA-Factory 训练配置
│   └── dataset_info.json        ← 数据集注册
└── scripts/
    ├── setup.sh                 ← 安装 LLaMA-Factory + 依赖
    ├── run.sh                   ← 生成数据 + 训练 + 合并
    ├── test.sh                  ← 测试生成效果
    └── dename_v6.py             ← V6 数据生成 (NER 实体替换)
```

## 部署步骤

### Step 1: 打包并上传到服务器

```bash
# 在本地机器
cd D:\test\sft
scp -r deploy_v6 user@10.10.8.177:/opt/
```

### Step 2: 安装环境

```bash
# 在服务器 10.10.8.177
ssh user@10.10.8.177
cd /opt/deploy_v6/scripts
bash setup.sh
```

### Step 3: 训练

```bash
cd /opt/deploy_v6/scripts
bash run.sh
```

### Step 4: 测试

```bash
bash test.sh
```

### Step 5: 部署到推理服务器 (192.168.2.149)

```bash
# 在训练服务器上
scp -r /data/output_v6_lf_merged user@192.168.2.149:/data/models/novel_v6/
```

## 快速验证 (10% 数据)

如需快速验证，在 `llama_factory_config.yaml` 中设置：

```yaml
max_samples: 5679   # 56794 的 10%
num_train_epochs: 1  # 单 epoch
```

约 30 分钟完成，可验证训练是否正常。
