"""
Blog 2: Async Streaming — From Blocking Flask to Real-Time Token Delivery
Part of "Building an LLM Inference Engine from Scratch"

Replaces Blog 1's blocking Flask server with an async FastAPI server
that streams tokens to the client in real-time using Server-Sent Events.

This file teaches:
  - Why blocking servers are bad for LLM serving
  - WSGI (Flask) vs ASGI (FastAPI) and event loops
  - Server-Sent Events (SSE) for token streaming
  - Using run_in_executor to avoid blocking the event loop

Usage:
    # Demo mode (no server, no client needed — runs inference directly):
    python 02_async_streaming.py --demo

    # Server mode (starts FastAPI server, then use curl as client):
    python 02_async_streaming.py --port 5000

    # Client — non-streaming (returns full response as JSON):
    curl -X POST http://localhost:5000/generate \
      -H "Content-Type: application/json" \
      -d '{"prompt": "Hello", "max_tokens": 20, "stream": false}'

    # Client — streaming (tokens arrive one at a time via SSE):
    curl -N -X POST http://localhost:5000/generate \
      -H "Content-Type: application/json" \
      -d '{"prompt": "Hello", "max_tokens": 20, "stream": true}'

Prerequisites: 01_naive_inference.py
"""

import argparse
import asyncio
import json
import time
from typing import AsyncGenerator, Generator

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer


# ============================================================
# Section 1: Request / Response Models (just the classes, no logic)
# ============================================================

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 128
    temperature: float = 0.7
    stream: bool = False


class GenerateResponse(BaseModel):
    response: str
    num_tokens: int
    prompt_tokens: int
    prefill_time_ms: float
    decode_time_ms: float
    avg_token_time_ms: float


# ============================================================
# Section 2: Inference Engine (same core logic as Blog 1)
# ============================================================

class Engine:
    """Loads a model and generates text. Supports both batch and streaming."""

    def __init__(self, model_name: str):
        print(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32
        )
        self.model.eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        print(f"  Ready ({sum(p.numel() for p in self.model.parameters()) / 1e9:.1f}B params)")

    def _sample(self, logits: torch.Tensor, temperature: float = 0.7) -> int:
        if temperature <= 0:
            return logits.argmax(dim=-1).item()
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item()

    @torch.no_grad()
    def generate(self, prompt: str, max_tokens: int = 128, temperature: float = 0.7) -> dict:
        """Full generation — returns complete response at the end."""
        
       # Prefill step: run the model once on the full prompt to populate the KV cache. This is the same for both streaming and non-streaming; the difference is in the decoding loop
        t0 = time.perf_counter()
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt")
        prompt_len = input_ids.shape[1]

        out = self.model(input_ids=input_ids, use_cache=True) # the k-v cache and next token are generated here during the prefill step and saved in the "out" object 
        past = out.past_key_values # already computed and saved in "out"
        next_token = self._sample(out.logits[0, -1, :], temperature)
        prefill_ms = (time.perf_counter() - t0) * 1000

        tokens = [next_token]
        
        # Decoding loop: generate one token at a time, updating the cache and sampling the next token until we hit max_tokens or EOS
        t1 = time.perf_counter()

        for _ in range(max_tokens - 1):
            if next_token == self.tokenizer.eos_token_id:
                break
            out = self.model(
                input_ids=torch.tensor([[next_token]]),
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            next_token = self._sample(out.logits[0, -1, :], temperature)
            tokens.append(next_token)

        decode_ms = (time.perf_counter() - t1) * 1000
        return {
            "response": self.tokenizer.decode(tokens, skip_special_tokens=True),
            "num_tokens": len(tokens),
            "prompt_tokens": prompt_len,
            "prefill_time_ms": round(prefill_ms, 1),
            "decode_time_ms": round(decode_ms, 1),
            "avg_token_time_ms": round(decode_ms / max(len(tokens) - 1, 1), 1),
        }

    @torch.no_grad()
    def generate_stream(
        self, prompt: str, max_tokens: int = 128, temperature: float = 0.7
    ) -> Generator[dict, None, None]:
        """Yields one token at a time — used for SSE streaming."""
        
        #prefill step: run the model once on the full prompt to populate the KV cache. This is the same for both streaming and non-streaming; the difference is in the decoding loop
        t0 = time.perf_counter()
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt")
        prompt_len = input_ids.shape[1]

        out = self.model(input_ids=input_ids, use_cache=True)
        past = out.past_key_values
        next_token = self._sample(out.logits[0, -1, :], temperature)
        prefill_ms = (time.perf_counter() - t0) * 1000

        # Yield the first token immediately after prefill
        token_text = self.tokenizer.decode([next_token], skip_special_tokens=True)
        yield {
            "token": token_text,
            "token_id": next_token,
            "prefill_time_ms": round(prefill_ms, 1),
            "prompt_tokens": prompt_len,
        }

        #decoding loop: generate one token at a time, updating the cache and sampling the next token until we hit max_tokens or EOS. Each token is yielded immediately as it's generated, allowing the client to receive it in real-time via SSE
        for i in range(max_tokens - 1):
            if next_token == self.tokenizer.eos_token_id:
                break

            t_step = time.perf_counter()
            out = self.model(
                input_ids=torch.tensor([[next_token]]),
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            next_token = self._sample(out.logits[0, -1, :], temperature)
            step_ms = (time.perf_counter() - t_step) * 1000

            token_text = self.tokenizer.decode([next_token], skip_special_tokens=True)
            yield {
                "token": token_text,
                "token_id": next_token,
                "step_ms": round(step_ms, 1),
                "token_index": i + 2,
            }


# ============================================================
# Section 3: FastAPI Async Server with SSE Streaming
# ============================================================

app = FastAPI(title="Blog 2: Async Streaming LLM Server")
engine = None


@app.get("/health")
async def health():
    return {"status": "ok"}


async def stream_tokens(
    prompt: str, max_tokens: int, temperature: float
) -> AsyncGenerator[str, None]:
    """Wraps the synchronous generator in an async SSE stream.

    The inference engine is synchronous (blocking). We run it in a
    thread pool via run_in_executor so it doesn't block the event loop.
    This lets the server handle health checks and other requests while
    inference is running.
    """
    loop = asyncio.get_event_loop()

    # Create the synchronous generator
    gen = engine.generate_stream(prompt, max_tokens, temperature)

    # Wrap each blocking next(gen) call in run_in_executor
    while True:
        try:
            chunk = await loop.run_in_executor(None, next, gen)
            yield f"data: {json.dumps(chunk)}\n\n"
        except StopIteration:
            yield "data: [DONE]\n\n"
            break


@app.post("/generate")
async def generate_endpoint(req: GenerateRequest):
    if req.stream:
        # SSE streaming: tokens sent one at a time as they're generated
        return StreamingResponse(
            stream_tokens(req.prompt, req.max_tokens, req.temperature),
            media_type="text/event-stream",
        )
    else:
        # Non-streaming: run in thread pool, return complete response
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None, engine.generate, req.prompt, req.max_tokens, req.temperature
        )
        return GenerateResponse(**result)


# ============================================================
# Section 4: Demo & Entry Point
# ============================================================

def run_demo(engine_instance: Engine):
    """Show both non-streaming and streaming generation."""
    print("\n" + "=" * 60)
    print("DEMO: Async Streaming")
    print("=" * 60)

    # Non-streaming
    print("\n--- Non-Streaming (full response at end) ---")
    prompt = "The capital of France is"
    result = engine_instance.generate(prompt, max_tokens=30, temperature=0.0)
    print(f"Prompt: {prompt!r}")
    print(f"Output: {result['response']}")
    print(f"  Tokens: {result['num_tokens']}, Prefill: {result['prefill_time_ms']:.0f}ms")

    # Streaming
    print("\n--- Streaming (token by token) ---")
    prompt = "Explain gravity in one sentence:"
    print(f"Prompt: {prompt!r}")
    print("Output: ", end="", flush=True)
    token_count = 0
    for chunk in engine_instance.generate_stream(prompt, max_tokens=40, temperature=0.0):
        print(chunk["token"], end="", flush=True)
        token_count += 1
    print(f"\n  ({token_count} tokens streamed)")


def main():
    global engine

    parser = argparse.ArgumentParser(description="Blog 2: Async Streaming Server")
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--demo", action="store_true", help="Run demo instead of server")
    args = parser.parse_args()

    engine = Engine(args.model)

    if args.demo:
        run_demo(engine)
    else:
        print(f"\nServer: http://0.0.0.0:{args.port}")
        print(f"Docs:   http://0.0.0.0:{args.port}/docs")
        print("\nStreaming request:")
        print(f"  curl -N -X POST http://localhost:{args.port}/generate \\")
        print('    -H "Content-Type: application/json" \\')
        print("    -d '{\"prompt\": \"Hello\", \"max_tokens\": 20, \"stream\": true}'")
        uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
