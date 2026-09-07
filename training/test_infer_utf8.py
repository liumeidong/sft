# -*- coding: utf-8 -*-
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys, io

# Force UTF-8 output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

MODEL_PATH = "/data/output_v6_lf_merged"

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
print(f"Model loaded on: {next(model.parameters()).device}")

prompts = [
    "写一段武侠小说的开头，主角是一个年轻剑客",
    "续写：夜色如墨，长安城的街道上空无一人。突然，",
]

sep = "=" * 60
results = []

for prompt in prompts:
    messages = [
        {"role": "system", "content": "你是一个优秀的小说创作助手。"},
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            repetition_penalty=1.05
        )

    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    results.append((prompt, response))

# Write results to a UTF-8 file
with open("/data/novel_v6_data/test_results.txt", "w", encoding="utf-8") as f:
    for prompt, response in results:
        f.write(f"{sep}\n")
        f.write(f"Prompt: {prompt}\n")
        f.write(f"{sep}\n")
        f.write(f"Response: {response}\n\n")
    f.write("=== Test complete ===\n")

print("Results written to /data/novel_v6_data/test_results.txt")
