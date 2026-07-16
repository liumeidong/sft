#!/usr/bin/env python3
"""V5 Dual-GPU API — model split across 2 GPUs for larger context"""
import torch, uvicorn, time, uuid
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import List
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

M = "/data/models/Qwen3.5-9B"
A = "/data/output_v5/checkpoint-13774"

app = FastAPI(title="V5 Dual-GPU API")

class Message(BaseModel):
    role: str = "user"
    content: str

class ChatRequest(BaseModel):
    model: str = "novel-gen"
    messages: List[Message]
    max_tokens: int = Field(default=1024, le=16384)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_p: float = Field(default=0.92, ge=0.0, le=1.0)
    top_k: int = Field(default=60, ge=1, le=200)
    repetition_penalty: float = Field(default=1.15, ge=1.0, le=2.0)

class ChatChoice(BaseModel):
    index: int = 0
    message: Message
    finish_reason: str = "stop"

class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

class ChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str = "novel-gen"
    choices: List[ChatChoice]
    usage: Usage

class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "user"

class ModelList(BaseModel):
    object: str = "list"
    data: List[ModelInfo]

model, tok = None, None

@app.on_event("startup")
def load():
    global model, tok
    print("Loading V5 on 2 GPUs (device_map=auto)...")
    tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
    tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        M, trust_remote_code=True, dtype=torch.bfloat16,
        device_map="auto",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16))

    model = PeftModel.from_pretrained(model, A)
    model.eval()
    n = torch.cuda.device_count()
    print(f"Model ready on {n} GPUs!")

    # Show memory usage per GPU
    for i in range(n):
        alloc = torch.cuda.memory_allocated(i) / 1024**3
        print(f"  GPU {i}: {alloc:.1f}GB")

@app.get("/v1/models")
def list_models():
    return ModelList(data=[ModelInfo(id="novel-gen",created=int(time.time()),owned_by="user")])

@app.post("/v1/chat/completions", response_model=ChatResponse)
def chat(req: ChatRequest):
    parts = []
    for msg in req.messages:
        role = msg.role
        content = msg.content
        if role == "system":
            parts.append(f"<|im_start|>system\n{content}<|im_end|>")
        elif role == "user":
            parts.append(f"<|im_start|>user\n{content}<|im_end|>")
        elif role == "assistant":
            parts.append(f"<|im_start|>assistant\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    prompt = "\n".join(parts)

    inputs = tok(prompt, return_tensors="pt").to(model.device)
    prompt_len = len(inputs["input_ids"][0])

    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=req.max_tokens, temperature=req.temperature,
            top_p=req.top_p, top_k=req.top_k, repetition_penalty=req.repetition_penalty,
            no_repeat_ngram_size=3, do_sample=req.temperature > 0,
            pad_token_id=tok.eos_token_id, use_cache=True)

    generated = tok.decode(out[0][prompt_len:], skip_special_tokens=True)
    comp_tokens = len(out[0]) - prompt_len

    return ChatResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}", created=int(time.time()),
        choices=[ChatChoice(message=Message(role="assistant", content=generated))],
        usage=Usage(prompt_tokens=prompt_len, completion_tokens=comp_tokens,
                     total_tokens=prompt_len + comp_tokens))

@app.get("/health")
def health():
    return {
        "ok": True,
        "model": "V5 Dual-GPU",
        "gpUs": torch.cuda.device_count(),
        "format": "OpenAI-compatible",
        "max_tokens": 16384
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
