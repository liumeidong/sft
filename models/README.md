# 训练好的 LoRA Adapter 模型

## V4 (25MB)
- LoRA rank=8, target=`[q_proj, v_proj]`
- LR=5e-6, dropout=0.2
- 数据: 去名化 (37,375 样本)
- Eval Loss: 2.84 → 3.29
- 缺点: 输出占位符 `[主角]`，风格偏淡

## V5 (49MB) ✅
- LoRA rank=16, target=`[q,v,k,o,down_proj]`
- LR=2e-5, dropout=0.1, 2 epoch
- 数据: 人名随机化 (56,794 样本)
- Eval Loss: 3.12 → 2.84
- **输出真实人名，风格浓郁**

## 使用方式

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

base = "/path/to/Qwen3.5-9B"
adapter = "models/v5"

model = AutoModelForCausalLM.from_pretrained(
    base, trust_remote_code=True, device_map="auto",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16))

model = PeftModel.from_pretrained(model, adapter)
model.eval()
```