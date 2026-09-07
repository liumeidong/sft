# -*- coding: utf-8 -*-
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys, io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

MODEL_PATH = "/data/output_v6_lf_merged"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

prompt = "一个落魄书生在破庙避雨时，捡到一本泛黄的古书。翻开第一页，上面只写了四个字：\"切勿翻阅\"。他犹豫片刻，还是翻到了第二页。"

messages = [
    {"role": "system", "content": "你是一个优秀的小说创作助手，擅长悬疑和武侠风格。"},
    {"role": "user", "content": prompt}
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=500,
        do_sample=True,
        temperature=0.8,
        top_p=0.85,
        repetition_penalty=1.1
    )

response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

with open("/data/novel_v6_data/test_case.txt", "w", encoding="utf-8") as f:
    f.write("提示词:\n")
    f.write(prompt + "\n\n")
    f.write("模型生成:\n")
    f.write(response + "\n")

print("Done")
