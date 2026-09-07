#!/bin/bash
# ============================================================
# V6 模型测试脚本
# 用法: bash test.sh
# ============================================================
set -e

source /opt/v6_venv/bin/activate
python3 -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

MODEL = '/data/models/Qwen3.5-9B'
ADAPTER = '/data/output_v6_lf'

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    trust_remote_code=True,
    dtype=torch.bfloat16,
    device_map='auto',
)
model = PeftModel.from_pretrained(model, ADAPTER)
model.eval()

prompts = [
    '写一段修仙小说片段：',
    '描写一个宗门比武的场景：',
    '写一段关于秘境探险的故事：',
]

for p in prompts:
    print(f'\n📝 {p}')
    inputs = tok(p, return_tensors='pt').to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.9,
            top_p=0.9,
            do_sample=True,
            repetition_penalty=1.1,
        )
    text = tok.decode(out[0], skip_special_tokens=True)
    print(text[:400])
    print('---')
"
