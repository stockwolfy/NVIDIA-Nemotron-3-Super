"""
FastAPI server for programmatic access to Nemotron 3 Super.
OpenAI-compatible proxy with reasoning mode control.

Start: python api_server.py
Docs:  http://localhost:8000/docs
"""

import os
import time
import json
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import uvicorn
from openai import OpenAI

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
MODEL = "private/nvidia/nemotron-3-super-120b-a12b"
NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")

CLIENT = OpenAI(
    base_url=NVIDIA_BASE_URL,
    api_key=NVIDIA_API_KEY,
    default_headers={"NVCF-POLL-SECONDS": "1800"},
)

app = FastAPI(
    title="Nemotron 3 Super API",
    description="OpenAI-compatible API with reasoning mode control for NVIDIA Nemotron 3 Super",
    version="1.0.0",
)


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]
    reasoning_mode: str = Field(default="ON", description="ON, Low Effort, or OFF")
    reasoning_budget: int = Field(default=8192, ge=256, le=16384)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    max_tokens: int = Field(default=8192, ge=1, le=16384)
    stream: bool = False
    system_prompt: Optional[str] = None


class TokenStats(BaseModel):
    reasoning_tokens: int
    content_tokens: int
    total_tokens: int
    elapsed_seconds: float


class ChatResponse(BaseModel):
    reasoning: str
    content: str
    stats: TokenStats


def _build_extra_body(mode: str, budget: int) -> dict:
    if mode == "OFF":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    elif mode == "Low Effort":
        return {"chat_template_kwargs": {"enable_thinking": True, "low_effort": True}}
    else:
        return {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_budget": budget}


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL}


@app.get("/models")
def list_models():
    return {"models": [{"id": MODEL, "name": "Nemotron 3 Super 120B/12B"}]}


@app.post("/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Send a chat message and get a response with reasoning."""
    messages = []
    if req.system_prompt:
        messages.append({"role": "system", "content": req.system_prompt})
    for m in req.messages:
        messages.append({"role": m.role, "content": m.content})

    extra_body = _build_extra_body(req.reasoning_mode, req.reasoning_budget)
    t0 = time.time()

    try:
        response = CLIENT.chat.completions.create(
            model=MODEL,
            messages=messages,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            stream=True,
            timeout=1800,
            extra_body=extra_body,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

    reasoning_acc = ""
    content_acc = ""

    for chunk in response:
        for choice in chunk.choices:
            delta = choice.delta
            reasoning = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
            if reasoning:
                reasoning_acc += reasoning
            content = getattr(delta, "content", None)
            if content:
                content_acc += content

    elapsed = time.time() - t0
    r_tokens = len(reasoning_acc.split()) if reasoning_acc else 0
    c_tokens = len(content_acc.split()) if content_acc else 0

    return ChatResponse(
        reasoning=reasoning_acc,
        content=content_acc,
        stats=TokenStats(
            reasoning_tokens=r_tokens,
            content_tokens=c_tokens,
            total_tokens=r_tokens + c_tokens,
            elapsed_seconds=round(elapsed, 2),
        ),
    )


@app.post("/v1/chat/stream")
def chat_stream(req: ChatRequest):
    """Stream a chat response as server-sent events."""
    messages = []
    if req.system_prompt:
        messages.append({"role": "system", "content": req.system_prompt})
    for m in req.messages:
        messages.append({"role": m.role, "content": m.content})

    extra_body = _build_extra_body(req.reasoning_mode, req.reasoning_budget)

    def generate():
        try:
            response = CLIENT.chat.completions.create(
                model=MODEL,
                messages=messages,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                stream=True,
                timeout=1800,
                extra_body=extra_body,
            )
            for chunk in response:
                for choice in chunk.choices:
                    delta = choice.delta
                    reasoning = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
                    content = getattr(delta, "content", None)
                    event = {}
                    if reasoning:
                        event["reasoning"] = reasoning
                    if content:
                        event["content"] = content
                    if event:
                        yield f"data: {json.dumps(event)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/v1/compare")
def compare_modes(req: ChatRequest):
    """Run the same prompt across all three reasoning modes and return results."""
    results = {}
    for mode in ["ON", "Low Effort", "OFF"]:
        messages = []
        if req.system_prompt:
            messages.append({"role": "system", "content": req.system_prompt})
        for m in req.messages:
            messages.append({"role": m.role, "content": m.content})

        extra_body = _build_extra_body(mode, req.reasoning_budget)
        t0 = time.time()

        reasoning_acc = ""
        content_acc = ""

        try:
            response = CLIENT.chat.completions.create(
                model=MODEL,
                messages=messages,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                stream=True,
                timeout=1800,
                extra_body=extra_body,
            )
            for chunk in response:
                for choice in chunk.choices:
                    delta = choice.delta
                    reasoning = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
                    if reasoning:
                        reasoning_acc += reasoning
                    content = getattr(delta, "content", None)
                    if content:
                        content_acc += content

            elapsed = time.time() - t0
            r_tokens = len(reasoning_acc.split()) if reasoning_acc else 0
            c_tokens = len(content_acc.split()) if content_acc else 0

            results[mode] = {
                "reasoning": reasoning_acc,
                "content": content_acc,
                "reasoning_tokens": r_tokens,
                "content_tokens": c_tokens,
                "elapsed_seconds": round(elapsed, 2),
            }
        except Exception as e:
            results[mode] = {"error": str(e)}

    return {"prompt": req.messages[-1].content if req.messages else "", "results": results}


if __name__ == "__main__":
    port = int(os.environ.get("API_PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
