# -*- coding: utf-8 -*-
"""V6 SFT Model API Server — OpenAI-compatible chat completions."""
import time
import uuid
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
from pydantic import BaseModel

BASE_MODEL = "/data/models/models/models/Qwen--Qwen2.5-3B-Instruct/snapshots/master"
ADAPTER_PATH = "/data/output_v6_lf"
DEFAULT_SYSTEM = "你是一个优秀的小说创作助手，擅长撰写东方玄幻、武侠修仙类小说。"

app = FastAPI(title="V6 SFT Novel Model API", version="1.0")
tokenizer = None
model = None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "novel-v6"
    messages: list[ChatMessage]
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.8
    repetition_penalty: float = 1.05
    stream: bool = False


class ChatChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str


class ChatUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    usage: ChatUsage


@app.on_event("startup")
def load_model() -> None:
    global tokenizer, model
    print(f"Loading base model from {BASE_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to("cuda:0")
    print(f"Applying LoRA adapter from {ADAPTER_PATH} ...")
    model = PeftModel.from_pretrained(base, ADAPTER_PATH)
    model = model.merge_and_unload()
    model.eval()
    print(f"Model ready on cuda:0")


def build_prompt(messages: list[ChatMessage]) -> str:
    has_system = any(m.role == "system" for m in messages)
    chat = []
    if not has_system:
        chat.append({"role": "system", "content": DEFAULT_SYSTEM})
    for m in messages:
        chat.append({"role": m.role, "content": m.content})
    return tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)


@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(req: ChatRequest) -> JSONResponse:
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    prompt = build_prompt(req.messages)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=req.max_tokens,
            do_sample=True,
            temperature=req.temperature,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = outputs[0][prompt_len:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    completion_len = len(new_tokens)

    resp = ChatResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        created=int(time.time()),
        model=req.model,
        choices=[
            ChatChoice(
                index=0,
                message=ChatMessage(role="assistant", content=text),
                finish_reason="stop",
            )
        ],
        usage=ChatUsage(
            prompt_tokens=prompt_len,
            completion_tokens=completion_len,
            total_tokens=prompt_len + completion_len,
        ),
    )
    return JSONResponse(content=resp.model_dump())


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": "novel-v6",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "sft-v6",
            }
        ],
    }


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok" if model is not None else "loading"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1)
