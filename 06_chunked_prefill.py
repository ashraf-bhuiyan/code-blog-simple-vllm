"""
Blog 6: Chunked Prefill — Don't Let Long Prompts Starve Decode Requests
Part of "Building an LLM Inference Engine from Scratch"

In Blog 4's continuous batching, a long prompt (e.g., 5000 tokens) monopolizes
the model for one huge prefill step, causing decode requests to stall.
Chunked prefill splits the prompt into smaller pieces (e.g., 512 tokens),
interleaving them with decode steps to keep inter-token latency stable.

This file teaches:
  - Why long prefills hurt decode latency
  - How to split prefill into chunks with a token budget
  - Mixed prefill+decode batches
  - ITL (inter-token latency) stability

Usage:
    python 06_chunked_prefill.py --demo          # run a quick demo
    python 06_chunked_prefill.py --port 5000     # start server

Prerequisites: 04_continuous_batching.py
"""

import argparse
import asyncio
import json
import math
import time
import uuid
from enum import Enum
from typing import Optional

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


# ============================================================
# Section 1: Core Data Structures
# ============================================================

class SeqState(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


class Sequence:
    def __init__(self, seq_id: str, prompt: str, prompt_token_ids: list[int],
                 max_tokens: int, temperature: float):
        self.seq_id = seq_id
        self.prompt = prompt
        self.prompt_token_ids = prompt_token_ids
        self.prompt_len = len(prompt_token_ids)
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.state = SeqState.WAITING
        self.output_token_ids: list[int] = []
        self.num_computed_tokens = 0
        self.arrival_time = time.perf_counter()
        self.first_token_time: Optional[float] = None
        self.finish_time: Optional[float] = None

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids

    @property
    def total_len(self) -> int:
        return self.prompt_len + len(self.output_token_ids)

    @property
    def is_prefill(self) -> bool:
        return self.num_computed_tokens < self.prompt_len

    @property
    def remaining_prefill(self) -> int:
        return max(0, self.prompt_len - self.num_computed_tokens)

    @property
    def num_new_tokens(self) -> int:
        if self.is_prefill:
            return self.remaining_prefill
        return self.total_len - self.num_computed_tokens


# ============================================================
# Section 2: Paged KV Cache (from Blog 3)
# ============================================================

class PagedKVCache:
    def __init__(self, num_blocks: int, block_size: int, num_layers: int,
                 num_kv_heads: int, head_dim: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.k_blocks = torch.zeros(
            num_blocks, num_layers, block_size, num_kv_heads, head_dim
        )
        self.v_blocks = torch.zeros(
            num_blocks, num_layers, block_size, num_kv_heads, head_dim
        )
        self.free_blocks = list(range(num_blocks))
        self.block_tables: dict[str, list[int]] = {}
        self.seq_lengths: dict[str, int] = {}

    def allocate(self, seq_id: str, num_tokens: int) -> bool:
        if seq_id not in self.block_tables:
            self.block_tables[seq_id] = []
            self.seq_lengths[seq_id] = 0
        current_len = self.seq_lengths[seq_id]
        new_len = current_len + num_tokens
        blocks_needed = math.ceil(new_len / self.block_size)
        blocks_have = len(self.block_tables[seq_id])
        blocks_to_alloc = blocks_needed - blocks_have
        if blocks_to_alloc > len(self.free_blocks):
            return False
        for _ in range(blocks_to_alloc):
            self.block_tables[seq_id].append(self.free_blocks.pop())
        self.seq_lengths[seq_id] = new_len
        return True

    def update(self, seq_id: str, layer_idx: int,
               new_keys: torch.Tensor, new_values: torch.Tensor,
               start_pos: int) -> None:
        block_table = self.block_tables[seq_id]
        for i in range(new_keys.shape[0]):
            pos = start_pos + i
            logical_block = pos // self.block_size
            offset = pos % self.block_size
            physical_block = block_table[logical_block]
            self.k_blocks[physical_block, layer_idx, offset] = new_keys[i]
            self.v_blocks[physical_block, layer_idx, offset] = new_values[i]

    def get_kv_for_model(self, seq_id: str,
                         max_pos: Optional[int] = None) -> DynamicCache:
        cache = DynamicCache()
        seq_len = max_pos if max_pos is not None else self.seq_lengths[seq_id]
        block_table = self.block_tables[seq_id]
        for layer_idx in range(self.num_layers):
            k = torch.zeros(seq_len, self.num_kv_heads, self.head_dim)
            v = torch.zeros(seq_len, self.num_kv_heads, self.head_dim)
            for pos in range(seq_len):
                logical_block = pos // self.block_size
                offset = pos % self.block_size
                physical_block = block_table[logical_block]
                k[pos] = self.k_blocks[physical_block, layer_idx, offset]
                v[pos] = self.v_blocks[physical_block, layer_idx, offset]
            cache.update(
                k.permute(1, 0, 2).unsqueeze(0),
                v.permute(1, 0, 2).unsqueeze(0),
                layer_idx,
            )
        return cache

    def free(self, seq_id: str) -> None:
        if seq_id in self.block_tables:
            self.free_blocks.extend(self.block_tables[seq_id])
            del self.block_tables[seq_id]
            del self.seq_lengths[seq_id]

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def can_allocate(self, seq_id: str, num_tokens: int) -> bool:
        current_len = self.seq_lengths.get(seq_id, 0)
        new_len = current_len + num_tokens
        blocks_needed = math.ceil(new_len / self.block_size)
        blocks_have = len(self.block_tables.get(seq_id, []))
        return (blocks_needed - blocks_have) <= len(self.free_blocks)


# ============================================================
# Section 3: Chunked Scheduler
# ============================================================

class ChunkedScheduler:
    """Scheduler with chunked prefill support.

    Key difference from Blog 4's scheduler: long prefills are split
    into chunks that fit within the token budget. Each step can contain
    a mix of prefill chunks and decode tokens.
    """

    def __init__(self, kv_cache: PagedKVCache, max_num_seqs: int = 8,
                 max_num_tokens: int = 512, chunk_size: int = 64):
        self.kv_cache = kv_cache
        self.max_num_seqs = max_num_seqs
        self.max_num_tokens = max_num_tokens
        self.chunk_size = chunk_size

        self.waiting: list[Sequence] = []
        self.running: list[Sequence] = []
        self.finished: list[Sequence] = []

    def add_request(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def schedule(self) -> list[tuple[Sequence, int]]:
        """Schedule with chunked prefill.

        Priority order:
          1. Running decode requests (1 token each)
          2. Running prefill chunks (continuing partial prefills)
          3. New waiting requests (start prefill, possibly chunked)
        """
        scheduled: list[tuple[Sequence, int]] = []
        token_budget = self.max_num_tokens

        # Phase 1: Schedule decode requests (running, non-prefill)
        still_running = []
        for seq in self.running:
            if seq.is_prefill:
                still_running.append(seq)
                continue
            num_new = 1
            if num_new > token_budget:
                still_running.append(seq)
                continue
            if not self.kv_cache.can_allocate(seq.seq_id, num_new):
                still_running.append(seq)
                continue
            scheduled.append((seq, num_new))
            token_budget -= num_new
            still_running.append(seq)

        # Phase 2: Schedule continuing prefill chunks (running, is_prefill)
        for seq in self.running:
            if not seq.is_prefill:
                continue
            remaining = seq.remaining_prefill
            chunk = min(remaining, self.chunk_size, token_budget)
            if chunk <= 0:
                continue
            if not self.kv_cache.can_allocate(seq.seq_id, chunk):
                continue
            scheduled.append((seq, chunk))
            token_budget -= chunk

        self.running = still_running + [
            s for s in self.running
            if s.is_prefill and s not in still_running
        ]

        # Phase 3: Admit new waiting requests
        still_waiting = []
        for seq in self.waiting:
            if len(self.running) >= self.max_num_seqs:
                still_waiting.append(seq)
                continue

            chunk = min(seq.prompt_len, self.chunk_size, token_budget)
            if chunk <= 0:
                still_waiting.append(seq)
                continue

            if not self.kv_cache.can_allocate(seq.seq_id, chunk):
                still_waiting.append(seq)
                continue

            seq.state = SeqState.RUNNING
            self.running.append(seq)
            scheduled.append((seq, chunk))
            token_budget -= chunk

        self.waiting = still_waiting
        return scheduled

    def finish_sequence(self, seq: Sequence) -> None:
        seq.state = SeqState.FINISHED
        seq.finish_time = time.perf_counter()
        self.running = [s for s in self.running if s.seq_id != seq.seq_id]
        self.kv_cache.free(seq.seq_id)
        self.finished.append(seq)

    @property
    def has_work(self) -> bool:
        return len(self.waiting) > 0 or len(self.running) > 0


# ============================================================
# Section 4: Engine with Chunked Prefill
# ============================================================

class ChunkedEngine:
    """Engine supporting chunked prefill — long prompts are split into
    smaller pieces so decode requests don't starve."""

    def __init__(self, model_name: str, num_blocks: int = 256,
                 block_size: int = 16, max_num_seqs: int = 8,
                 chunk_size: int = 64):
        print(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32
        )
        self.model.eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        config = self.model.config
        self.num_layers = config.num_hidden_layers
        self.num_kv_heads = getattr(
            config, "num_key_value_heads", config.num_attention_heads
        )
        self.head_dim = config.hidden_size // config.num_attention_heads

        params = sum(p.numel() for p in self.model.parameters()) / 1e9
        print(f"  {params:.1f}B params, {self.num_layers} layers, "
              f"chunk_size={chunk_size}")

        kv_cache = PagedKVCache(
            num_blocks=num_blocks, block_size=block_size,
            num_layers=self.num_layers, num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
        )
        self.scheduler = ChunkedScheduler(
            kv_cache=kv_cache, max_num_seqs=max_num_seqs,
            chunk_size=chunk_size,
        )
        self.kv_cache = kv_cache
        self.chunk_size = chunk_size

    def _sample(self, logits: torch.Tensor, temperature: float) -> int:
        if temperature <= 0:
            return logits.argmax(dim=-1).item()
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item()

    @torch.no_grad()
    def _execute_prefill_chunk(self, seq: Sequence, chunk_tokens: int) -> Optional[int]:
        """Process a chunk of prefill tokens.

        If this is the last chunk (finishes the prompt), sample and return
        the first output token. Otherwise return None (no output yet).
        """
        start = seq.num_computed_tokens
        end = start + chunk_tokens
        chunk_ids = seq.prompt_token_ids[start:end]

        self.kv_cache.allocate(seq.seq_id, chunk_tokens)

        if start == 0:
            past_cache = None
        else:
            past_cache = self.kv_cache.get_kv_for_model(
                seq.seq_id, max_pos=start
            )

        input_ids = torch.tensor([chunk_ids])
        outputs = self.model(
            input_ids=input_ids,
            past_key_values=past_cache,
            use_cache=True,
        )

        past_out = outputs.past_key_values
        for layer_idx in range(self.num_layers):
            k, v = past_out[layer_idx]
            if start == 0:
                k_new = k.squeeze(0).permute(1, 0, 2)
                v_new = v.squeeze(0).permute(1, 0, 2)
            else:
                k_new = k[:, :, start:, :].squeeze(0).permute(1, 0, 2)
                v_new = v[:, :, start:, :].squeeze(0).permute(1, 0, 2)
            self.kv_cache.update(
                seq.seq_id, layer_idx, k_new, v_new, start_pos=start
            )

        seq.num_computed_tokens = end

        if end >= seq.prompt_len:
            next_token = self._sample(
                outputs.logits[0, -1, :], seq.temperature
            )
            seq.first_token_time = time.perf_counter()
            return next_token

        return None

    @torch.no_grad()
    def _execute_decode(self, seq: Sequence) -> int:
        last_token = seq.all_token_ids[-1]
        position = seq.total_len - 1

        self.kv_cache.allocate(seq.seq_id, 1)
        past_cache = self.kv_cache.get_kv_for_model(
            seq.seq_id, max_pos=position
        )

        outputs = self.model(
            input_ids=torch.tensor([[last_token]]),
            past_key_values=past_cache,
            use_cache=True,
        )

        past_out = outputs.past_key_values
        for layer_idx in range(self.num_layers):
            k_full, v_full = past_out[layer_idx]
            self.kv_cache.update(
                seq.seq_id, layer_idx,
                k_full[:, :, -1:, :].squeeze(0).permute(1, 0, 2),
                v_full[:, :, -1:, :].squeeze(0).permute(1, 0, 2),
                start_pos=position,
            )

        seq.num_computed_tokens += 1
        return self._sample(outputs.logits[0, -1, :], seq.temperature)

    def step(self) -> list[dict]:
        batch = self.scheduler.schedule()
        if not batch:
            return []

        outputs = []
        for seq, num_tokens in batch:
            if seq.is_prefill:
                result = self._execute_prefill_chunk(seq, num_tokens)
                if result is not None:
                    seq.output_token_ids.append(result)
                    finished = (
                        result == self.tokenizer.eos_token_id
                        or len(seq.output_token_ids) >= seq.max_tokens
                    )
                    if finished:
                        self.scheduler.finish_sequence(seq)
                    outputs.append({
                        "seq_id": seq.seq_id,
                        "token": self.tokenizer.decode(
                            [result], skip_special_tokens=True
                        ),
                        "token_id": result,
                        "finished": finished,
                        "type": "prefill_done",
                    })
                else:
                    outputs.append({
                        "seq_id": seq.seq_id,
                        "token": "",
                        "token_id": -1,
                        "finished": False,
                        "type": f"prefill_chunk({num_tokens})",
                    })
            else:
                next_token = self._execute_decode(seq)
                seq.output_token_ids.append(next_token)
                finished = (
                    next_token == self.tokenizer.eos_token_id
                    or len(seq.output_token_ids) >= seq.max_tokens
                )
                if finished:
                    self.scheduler.finish_sequence(seq)
                outputs.append({
                    "seq_id": seq.seq_id,
                    "token": self.tokenizer.decode(
                        [next_token], skip_special_tokens=True
                    ),
                    "token_id": next_token,
                    "finished": finished,
                    "type": "decode",
                })

        return outputs

    def add_request(self, prompt: str, max_tokens: int = 128,
                    temperature: float = 0.7) -> str:
        seq_id = str(uuid.uuid4())
        token_ids = self.tokenizer.encode(prompt)
        seq = Sequence(seq_id, prompt, token_ids, max_tokens, temperature)
        self.scheduler.add_request(seq)
        return seq_id


# ============================================================
# Section 5: FastAPI Server
# ============================================================

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 128
    temperature: float = 0.7
    stream: bool = False


app = FastAPI(title="Blog 6: Chunked Prefill Server")
engine: Optional[ChunkedEngine] = None
engine_loop_task = None
pending_requests: dict[str, asyncio.Queue] = {}


async def engine_loop():
    loop = asyncio.get_event_loop()
    while True:
        if not engine.scheduler.has_work:
            await asyncio.sleep(0.01)
            continue
        outputs = await loop.run_in_executor(None, engine.step)
        for out in outputs:
            if out["token_id"] < 0:
                continue
            sid = out["seq_id"]
            if sid in pending_requests:
                await pending_requests[sid].put(out)
        await asyncio.sleep(0)


@app.on_event("startup")
async def startup():
    global engine_loop_task
    engine_loop_task = asyncio.create_task(engine_loop())


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "running": len(engine.scheduler.running),
        "waiting": len(engine.scheduler.waiting),
        "free_blocks": engine.kv_cache.num_free_blocks,
    }


@app.post("/generate")
async def generate_endpoint(req: GenerateRequest):
    seq_id = engine.add_request(req.prompt, req.max_tokens, req.temperature)
    queue: asyncio.Queue = asyncio.Queue()
    pending_requests[seq_id] = queue

    if req.stream:
        async def stream_tokens():
            try:
                while True:
                    out = await queue.get()
                    yield f"data: {json.dumps(out)}\n\n"
                    if out["finished"]:
                        yield "data: [DONE]\n\n"
                        break
            finally:
                pending_requests.pop(seq_id, None)
        return StreamingResponse(
            stream_tokens(), media_type="text/event-stream"
        )
    else:
        tokens = []
        while True:
            out = await queue.get()
            tokens.append(out["token"])
            if out["finished"]:
                break
        pending_requests.pop(seq_id, None)
        return {"response": "".join(tokens), "num_tokens": len(tokens)}


# ============================================================
# Section 6: Demo
# ============================================================

def run_demo(eng: ChunkedEngine):
    print("\n" + "=" * 60)
    print("DEMO: Chunked Prefill")
    print("=" * 60)

    # Scenario: one long prompt + one short prompt arriving together
    long_prompt = (
        "Write a detailed explanation of how computers work, "
        "starting from transistors up to high-level programming. "
        "Cover logic gates, CPU architecture, memory hierarchy, "
        "operating systems, and compilation. Be thorough. "
    )
    short_prompt = "The capital of France is"

    long_tok = len(eng.tokenizer.encode(long_prompt))
    short_tok = len(eng.tokenizer.encode(short_prompt))

    print(f"\nLong prompt:  {long_tok} tokens (chunk_size={eng.chunk_size})")
    print(f"Short prompt: {short_tok} tokens")
    print(f"Long prompt needs {math.ceil(long_tok / eng.chunk_size)} "
          f"prefill chunks")

    # Submit both
    sid_long = eng.add_request(long_prompt, max_tokens=15, temperature=0.0)
    sid_short = eng.add_request(short_prompt, max_tokens=10, temperature=0.0)

    step_num = 0
    decode_times: dict[str, list[float]] = {sid_long: [], sid_short: []}

    while eng.scheduler.has_work:
        step_num += 1
        t0 = time.perf_counter()
        outputs = eng.step()
        step_ms = (time.perf_counter() - t0) * 1000

        actions = []
        for out in outputs:
            sid = out["seq_id"][:8]
            label = "L" if out["seq_id"] == sid_long else "S"
            if out["type"].startswith("prefill_chunk"):
                actions.append(f"[{label}:{out['type']}]")
            elif out["type"] == "prefill_done":
                actions.append(f"[{label}:prefill_done→{out['token']}]")
            elif out["type"] == "decode":
                status = "DONE" if out["finished"] else out["token"]
                actions.append(f"[{label}:D={status}]")
                if out["seq_id"] in decode_times:
                    decode_times[out["seq_id"]].append(step_ms)

        if step_num <= 20 or not eng.scheduler.has_work:
            print(f"  Step {step_num:3d} ({step_ms:6.0f}ms): "
                  f"{' '.join(actions)}")

    # Results
    print(f"\n--- Results ---")
    for seq in eng.scheduler.finished:
        text = eng.tokenizer.decode(
            seq.output_token_ids, skip_special_tokens=True
        )
        total = (seq.finish_time - seq.arrival_time) * 1000
        ttft = (seq.first_token_time - seq.arrival_time) * 1000
        label = "LONG " if seq.seq_id == sid_long else "SHORT"
        print(f"\n  [{label}] {seq.prompt[:50]!r}")
        print(f"  Output: {text[:80]}")
        print(f"  TTFT: {ttft:.0f}ms, Total: {total:.0f}ms, "
              f"Tokens: {len(seq.output_token_ids)}")

    # ITL analysis
    print(f"\n--- ITL (Inter-Token Latency) Analysis ---")
    for sid, label in [(sid_short, "SHORT"), (sid_long, "LONG")]:
        times = decode_times[sid]
        if times:
            avg = sum(times) / len(times)
            mx = max(times)
            mn = min(times)
            print(f"  {label}: avg={avg:.0f}ms, min={mn:.0f}ms, "
                  f"max={mx:.0f}ms, jitter={mx-mn:.0f}ms")

    print(f"\n  With chunked prefill, the short request's decode steps")
    print(f"  interleave with the long request's prefill chunks.")
    print(f"  Without chunking, the short request would wait for the")
    print(f"  entire long prefill to complete before getting any tokens.")


def main():
    global engine

    parser = argparse.ArgumentParser(
        description="Blog 6: Chunked Prefill Server"
    )
    parser.add_argument("--model",
                        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--num-blocks", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--demo", action="store_true",
                        help="Run demo")
    args = parser.parse_args()

    engine = ChunkedEngine(
        model_name=args.model,
        num_blocks=args.num_blocks,
        block_size=args.block_size,
        max_num_seqs=args.max_num_seqs,
        chunk_size=args.chunk_size,
    )

    if args.demo:
        run_demo(engine)
    else:
        print(f"\nServer: http://0.0.0.0:{args.port}")
        print(f"Docs:   http://0.0.0.0:{args.port}/docs")
        uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
