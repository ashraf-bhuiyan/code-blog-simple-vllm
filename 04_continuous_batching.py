"""
Blog 4: Continuous Batching — Serving Multiple Requests Simultaneously
Part of "Building an LLM Inference Engine from Scratch"

In Blog 3, we served one request at a time. While Request A generates 500
tokens, Request B waits in line. Continuous batching fixes this: requests
join and leave the batch at every step, keeping the model busy at all times.

This file teaches:
  - Why static batching wastes GPU cycles
  - Sequence states (WAITING, RUNNING, FINISHED)
  - The scheduler: budget management and KV cache allocation
  - The step() loop: schedule → execute → process outputs
  - Concurrent request handling via FastAPI

Usage:
    python 04_continuous_batching.py --demo          # run a quick demo
    python 04_continuous_batching.py --port 5000     # start async server

Prerequisites: 03_paged_attention.py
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
    """Tracks a single request through its lifecycle."""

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
    def num_new_tokens(self) -> int:
        return self.total_len - self.num_computed_tokens

    @property
    def is_prefill(self) -> bool:
        return self.num_computed_tokens < self.prompt_len

    @property
    def is_finished(self) -> bool:
        return self.state == SeqState.FINISHED


# ============================================================
# Section 2: Paged KV Cache (from Blog 3)
# ============================================================

class PagedKVCache:
    """Block-based KV cache manager (same as Blog 3)."""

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
        """Allocate blocks. Returns False if not enough blocks."""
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
# Section 3: Scheduler
# ============================================================

class Scheduler:
    """Decides which sequences to run each step.

    Manages two queues:
      - waiting: newly arrived requests, not yet running
      - running: actively generating tokens

    Each step:
      1. Schedule running sequences (1 decode token each)
      2. Admit waiting sequences if budget and KV blocks remain
      3. Return the batch of sequences to execute
    """

    def __init__(self, kv_cache: PagedKVCache, max_num_seqs: int = 8,
                 max_num_tokens: int = 512):
        self.kv_cache = kv_cache
        self.max_num_seqs = max_num_seqs
        self.max_num_tokens = max_num_tokens

        self.waiting: list[Sequence] = []
        self.running: list[Sequence] = []
        self.finished: list[Sequence] = []

    def add_request(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def schedule(self) -> list[tuple[Sequence, int]]:
        """Returns list of (sequence, num_new_tokens) to execute this step."""
        scheduled: list[tuple[Sequence, int]] = []
        token_budget = self.max_num_tokens

        # Phase 1: schedule running sequences (decode = 1 token each)
        still_running = []
        for seq in self.running:
            num_new = seq.num_new_tokens
            if num_new <= 0:
                still_running.append(seq)
                continue

            if num_new > token_budget:
                still_running.append(seq)
                continue

            if not self.kv_cache.can_allocate(seq.seq_id, num_new):
                still_running.append(seq)
                continue

            scheduled.append((seq, num_new))
            token_budget -= num_new
            still_running.append(seq)

        self.running = still_running

        # Phase 2: admit waiting sequences (prefill)
        still_waiting = []
        for seq in self.waiting:
            if len(self.running) >= self.max_num_seqs:
                still_waiting.append(seq)
                continue

            num_new = seq.prompt_len
            if num_new > token_budget:
                still_waiting.append(seq)
                continue

            if not self.kv_cache.can_allocate(seq.seq_id, num_new):
                still_waiting.append(seq)
                continue

            seq.state = SeqState.RUNNING
            self.running.append(seq)
            scheduled.append((seq, num_new))
            token_budget -= num_new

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
# Section 4: Batch Engine
# ============================================================

class BatchEngine:
    """Engine that processes multiple sequences per step using
    continuous batching with paged KV cache.

    The step() method is the core loop:
      1. Scheduler picks which sequences to run
      2. Execute each sequence (prefill or decode)
      3. Process outputs (append tokens, detect finished)
    """

    def __init__(self, model_name: str, num_blocks: int = 256,
                 block_size: int = 16, max_num_seqs: int = 8):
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
        print(f"  {params:.1f}B params, {self.num_layers} layers")

        kv_cache = PagedKVCache(
            num_blocks=num_blocks,
            block_size=block_size,
            num_layers=self.num_layers,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
        )

        self.scheduler = Scheduler(
            kv_cache=kv_cache,
            max_num_seqs=max_num_seqs,
        )
        self.kv_cache = kv_cache
        self.block_size = block_size

        self._results: dict[str, dict] = {}
        self._events: dict[str, asyncio.Event] = {}

    def _sample(self, logits: torch.Tensor, temperature: float) -> int:
        if temperature <= 0:
            return logits.argmax(dim=-1).item()
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item()

    @torch.no_grad()
    def _execute_prefill(self, seq: Sequence) -> int:
        """Run prefill for a sequence, store KV in paged cache."""
        input_ids = torch.tensor([seq.prompt_token_ids])

        self.kv_cache.allocate(seq.seq_id, seq.prompt_len)

        outputs = self.model(input_ids=input_ids, use_cache=True)

        past_out = outputs.past_key_values
        for layer_idx in range(self.num_layers):
            k, v = past_out[layer_idx]
            k_sq = k.squeeze(0).permute(1, 0, 2)
            v_sq = v.squeeze(0).permute(1, 0, 2)
            self.kv_cache.update(
                seq.seq_id, layer_idx, k_sq, v_sq, start_pos=0
            )

        next_token = self._sample(
            outputs.logits[0, -1, :], seq.temperature
        )
        return next_token

    @torch.no_grad()
    def _execute_decode(self, seq: Sequence) -> int:
        """Run one decode step for a sequence."""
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
            new_k = k_full[:, :, -1:, :].squeeze(0).permute(1, 0, 2)
            new_v = v_full[:, :, -1:, :].squeeze(0).permute(1, 0, 2)
            self.kv_cache.update(
                seq.seq_id, layer_idx, new_k, new_v, start_pos=position
            )

        next_token = self._sample(
            outputs.logits[0, -1, :], seq.temperature
        )
        return next_token

    def step(self) -> list[dict]:
        """One iteration of the continuous batching loop.

        Returns a list of output dicts for sequences that produced tokens
        or finished this step.
        """
        batch = self.scheduler.schedule()
        if not batch:
            return []

        outputs = []
        for seq, num_new_tokens in batch:
            if seq.is_prefill:
                next_token = self._execute_prefill(seq)
                seq.num_computed_tokens = seq.prompt_len
                seq.first_token_time = time.perf_counter()
            else:
                next_token = self._execute_decode(seq)
                seq.num_computed_tokens += 1

            seq.output_token_ids.append(next_token)
            token_text = self.tokenizer.decode(
                [next_token], skip_special_tokens=True
            )

            finished = (
                next_token == self.tokenizer.eos_token_id
                or len(seq.output_token_ids) >= seq.max_tokens
            )

            if finished:
                self.scheduler.finish_sequence(seq)

            outputs.append({
                "seq_id": seq.seq_id,
                "token": token_text,
                "token_id": next_token,
                "finished": finished,
                "is_prefill": seq.num_computed_tokens == seq.prompt_len
                              and len(seq.output_token_ids) == 1,
            })

        return outputs

    def add_request(self, prompt: str, max_tokens: int = 128,
                    temperature: float = 0.7) -> str:
        """Add a new request and return its sequence ID."""
        seq_id = str(uuid.uuid4())
        token_ids = self.tokenizer.encode(prompt)
        seq = Sequence(
            seq_id=seq_id,
            prompt=prompt,
            prompt_token_ids=token_ids,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self.scheduler.add_request(seq)
        return seq_id

    def run_to_completion(self) -> list[dict]:
        """Run the step loop until all requests are finished."""
        all_tokens: dict[str, list[str]] = {}
        all_stats: dict[str, dict] = {}

        while self.scheduler.has_work:
            step_outputs = self.step()
            for out in step_outputs:
                sid = out["seq_id"]
                if sid not in all_tokens:
                    all_tokens[sid] = []
                    all_stats[sid] = {}
                all_tokens[sid].append(out["token"])
                if out["finished"]:
                    seq = next(
                        s for s in self.scheduler.finished
                        if s.seq_id == sid
                    )
                    all_stats[sid] = {
                        "prompt": seq.prompt,
                        "prompt_tokens": seq.prompt_len,
                        "output_tokens": len(seq.output_token_ids),
                        "total_time_ms": round(
                            (seq.finish_time - seq.arrival_time) * 1000, 1
                        ),
                    }

        results = []
        for sid in all_tokens:
            text = "".join(all_tokens[sid])
            stats = all_stats.get(sid, {})
            results.append({
                "seq_id": sid,
                "response": text,
                **stats,
            })
        return results


# ============================================================
# Section 5: FastAPI Async Server
# ============================================================

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 128
    temperature: float = 0.7
    stream: bool = False


app = FastAPI(title="Blog 4: Continuous Batching Server")
engine: Optional[BatchEngine] = None
engine_loop_task: Optional[asyncio.Task] = None
pending_requests: dict[str, asyncio.Queue] = {}


async def engine_loop():
    """Background loop that runs engine.step() continuously."""
    loop = asyncio.get_event_loop()
    while True:
        if not engine.scheduler.has_work:
            await asyncio.sleep(0.01)
            continue

        outputs = await loop.run_in_executor(None, engine.step)

        for out in outputs:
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
    seq_id = engine.add_request(
        req.prompt, req.max_tokens, req.temperature
    )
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
        return {
            "response": "".join(tokens),
            "num_tokens": len(tokens),
        }


# ============================================================
# Section 6: Demo & Entry Point
# ============================================================

def run_demo(eng: BatchEngine):
    """Demo showing continuous batching with multiple concurrent requests."""
    print("\n" + "=" * 60)
    print("DEMO: Continuous Batching")
    print("=" * 60)

    # Submit three requests at once
    prompts = [
        ("The capital of France is", 20),
        ("What is 2+2? The answer is", 15),
        ("Explain gravity:", 25),
    ]

    print(f"\nSubmitting {len(prompts)} requests simultaneously:")
    seq_ids = []
    for prompt, max_tok in prompts:
        sid = eng.add_request(prompt, max_tokens=max_tok, temperature=0.0)
        seq_ids.append(sid)
        print(f"  [{sid[:8]}] {prompt!r} (max_tokens={max_tok})")

    # Run step-by-step to show interleaving
    print(f"\n--- Step-by-step execution ---")
    step_num = 0
    token_counts: dict[str, int] = {sid: 0 for sid in seq_ids}
    prompt_map = {sid: p for sid, (p, _) in zip(seq_ids, prompts)}

    while eng.scheduler.has_work:
        step_num += 1
        outputs = eng.step()

        active_sids = [o["seq_id"][:8] for o in outputs]
        actions = []
        for out in outputs:
            sid = out["seq_id"]
            token_counts[sid] = token_counts.get(sid, 0) + 1
            tag = "P" if out.get("is_prefill") else "D"
            status = "DONE" if out["finished"] else out["token"]
            actions.append(f"[{sid[:8]}:{tag}={status}]")

        if step_num <= 10 or step_num % 5 == 0 or not eng.scheduler.has_work:
            running = len(eng.scheduler.running)
            waiting = len(eng.scheduler.waiting)
            print(f"  Step {step_num:3d}: {' '.join(actions)}  "
                  f"(running={running}, waiting={waiting})")

    # Summary
    print(f"\n--- Results ---")
    for seq in eng.scheduler.finished:
        text = eng.tokenizer.decode(
            seq.output_token_ids, skip_special_tokens=True
        )
        total_ms = (seq.finish_time - seq.arrival_time) * 1000
        ttft_ms = (seq.first_token_time - seq.arrival_time) * 1000
        print(f"\n  [{seq.seq_id[:8]}] {seq.prompt!r}")
        print(f"  Output: {text}")
        print(f"  Tokens: {len(seq.output_token_ids)}, "
              f"TTFT: {ttft_ms:.0f}ms, Total: {total_ms:.0f}ms")

    print(f"\nTotal steps: {step_num}")
    print(f"Without batching: {sum(t for t in token_counts.values())} "
          f"sequential steps")
    print(f"With continuous batching: {step_num} steps "
          f"({len(prompts)} requests interleaved)")


def main():
    global engine

    parser = argparse.ArgumentParser(
        description="Blog 4: Continuous Batching Server"
    )
    parser.add_argument("--model",
                        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--num-blocks", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--demo", action="store_true",
                        help="Run demo instead of server")
    args = parser.parse_args()

    engine = BatchEngine(
        model_name=args.model,
        num_blocks=args.num_blocks,
        block_size=args.block_size,
        max_num_seqs=args.max_num_seqs,
    )

    if args.demo:
        run_demo(engine)
    else:
        print(f"\nServer: http://0.0.0.0:{args.port}")
        print(f"Docs:   http://0.0.0.0:{args.port}/docs")
        print("\nStreaming request:")
        print(f"  curl -N -X POST http://localhost:{args.port}/generate \\")
        print('    -H "Content-Type: application/json" \\')
        print("    -d '{\"prompt\": \"Hello\", \"max_tokens\": 20, "
              "\"stream\": true}'")
        uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
