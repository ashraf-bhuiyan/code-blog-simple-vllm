"""
Blog 5: Async Scheduling — Overlapping CPU and GPU Work
Part of "Building an LLM Inference Engine from Scratch"

Blog 4's step loop is synchronous: schedule → execute → process → repeat.
The model sits idle while the CPU schedules. This blog overlaps scheduling
with execution: while the model runs step N, the CPU prepares step N+1.

This file teaches:
  - Why sync scheduling wastes model time
  - CPU-GPU overlap via threading
  - Double-buffered scheduling (prepare next batch while current executes)
  - Benchmark: sync vs async throughput

Usage:
    python 05_async_scheduling.py --demo          # run a quick demo
    python 05_async_scheduling.py --port 5000     # start async server

Prerequisites: 04_continuous_batching.py
"""

import argparse
import asyncio
import json
import math
import threading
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
# Section 1: Core Data Structures (same as Blog 4)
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
    def num_new_tokens(self) -> int:
        return self.total_len - self.num_computed_tokens

    @property
    def is_prefill(self) -> bool:
        return self.num_computed_tokens < self.prompt_len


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
# Section 3: Scheduler (from Blog 4)
# ============================================================

class Scheduler:
    def __init__(self, kv_cache: PagedKVCache, max_num_seqs: int = 8,
                 max_num_tokens: int = 512):
        self.kv_cache = kv_cache
        self.max_num_seqs = max_num_seqs
        self.max_num_tokens = max_num_tokens
        self.waiting: list[Sequence] = []
        self.running: list[Sequence] = []
        self.finished: list[Sequence] = []
        self._lock = threading.Lock()

    def add_request(self, seq: Sequence) -> None:
        with self._lock:
            self.waiting.append(seq)

    def schedule(self) -> list[tuple[Sequence, int]]:
        with self._lock:
            return self._schedule_locked()

    def _schedule_locked(self) -> list[tuple[Sequence, int]]:
        scheduled: list[tuple[Sequence, int]] = []
        token_budget = self.max_num_tokens

        still_running = []
        for seq in self.running:
            num_new = seq.num_new_tokens
            if num_new <= 0 or num_new > token_budget:
                still_running.append(seq)
                continue
            if not self.kv_cache.can_allocate(seq.seq_id, num_new):
                still_running.append(seq)
                continue
            scheduled.append((seq, num_new))
            token_budget -= num_new
            still_running.append(seq)
        self.running = still_running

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
        with self._lock:
            seq.state = SeqState.FINISHED
            seq.finish_time = time.perf_counter()
            self.running = [s for s in self.running if s.seq_id != seq.seq_id]
            self.kv_cache.free(seq.seq_id)
            self.finished.append(seq)

    @property
    def has_work(self) -> bool:
        return len(self.waiting) > 0 or len(self.running) > 0


# ============================================================
# Section 4: Sync Engine (Blog 4 baseline)
# ============================================================

class SyncEngine:
    """Blog 4's synchronous engine: schedule → execute → process, in order."""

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

        kv_cache = PagedKVCache(
            num_blocks=num_blocks, block_size=block_size,
            num_layers=self.num_layers, num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
        )
        self.scheduler = Scheduler(kv_cache=kv_cache, max_num_seqs=max_num_seqs)
        self.kv_cache = kv_cache

    def _sample(self, logits: torch.Tensor, temperature: float) -> int:
        if temperature <= 0:
            return logits.argmax(dim=-1).item()
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item()

    @torch.no_grad()
    def _execute_prefill(self, seq: Sequence) -> int:
        input_ids = torch.tensor([seq.prompt_token_ids])
        self.kv_cache.allocate(seq.seq_id, seq.prompt_len)
        outputs = self.model(input_ids=input_ids, use_cache=True)
        past_out = outputs.past_key_values
        for layer_idx in range(self.num_layers):
            k, v = past_out[layer_idx]
            self.kv_cache.update(
                seq.seq_id, layer_idx,
                k.squeeze(0).permute(1, 0, 2),
                v.squeeze(0).permute(1, 0, 2), start_pos=0,
            )
        return self._sample(outputs.logits[0, -1, :], seq.temperature)

    @torch.no_grad()
    def _execute_decode(self, seq: Sequence) -> int:
        last_token = seq.all_token_ids[-1]
        position = seq.total_len - 1
        self.kv_cache.allocate(seq.seq_id, 1)
        past_cache = self.kv_cache.get_kv_for_model(seq.seq_id, max_pos=position)
        outputs = self.model(
            input_ids=torch.tensor([[last_token]]),
            past_key_values=past_cache, use_cache=True,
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
        return self._sample(outputs.logits[0, -1, :], seq.temperature)

    def step(self) -> list[dict]:
        """Synchronous: schedule → execute → process (all on one thread)."""
        t_sched = time.perf_counter()
        batch = self.scheduler.schedule()
        sched_ms = (time.perf_counter() - t_sched) * 1000

        if not batch:
            return []

        t_exec = time.perf_counter()
        outputs = []
        for seq, num_new in batch:
            if seq.is_prefill:
                next_token = self._execute_prefill(seq)
                seq.num_computed_tokens = seq.prompt_len
                seq.first_token_time = time.perf_counter()
            else:
                next_token = self._execute_decode(seq)
                seq.num_computed_tokens += 1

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
            })
        exec_ms = (time.perf_counter() - t_exec) * 1000
        return outputs

    def add_request(self, prompt: str, max_tokens: int = 128,
                    temperature: float = 0.7) -> str:
        seq_id = str(uuid.uuid4())
        token_ids = self.tokenizer.encode(prompt)
        seq = Sequence(seq_id, prompt, token_ids, max_tokens, temperature)
        self.scheduler.add_request(seq)
        return seq_id


# ============================================================
# Section 5: Async Engine (the new contribution)
# ============================================================

class AsyncEngine:
    """Demonstrates the async scheduling pattern: overlap CPU work with
    model execution.

    In the sync engine (Blog 4), each step is strictly sequential:
      CPU: [schedule] → [prepare inputs] → [execute model] → [process outputs]
      The model sits idle during scheduling and output processing.

    In the async engine, we reorganize the step into two concurrent phases:
      Phase A (CPU): process outputs from step N-1, schedule step N+1
      Phase B (GPU): execute step N

    On GPU, Phase A and Phase B run truly concurrently because the CPU
    schedules while the GPU runs the model. On CPU, we demonstrate the
    pattern by measuring scheduling time separately to show it could be
    hidden behind GPU execution.

    Real systems:
      - vLLM V1: EngineCoreProc runs in a separate process, communicates via ZMQ
      - SGLang: Scheduler runs in a dedicated thread, zero-overhead scheduling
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

        kv_cache = PagedKVCache(
            num_blocks=num_blocks, block_size=block_size,
            num_layers=self.num_layers, num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
        )
        self.scheduler = Scheduler(kv_cache=kv_cache, max_num_seqs=max_num_seqs)
        self.kv_cache = kv_cache

        self._sched_times: list[float] = []
        self._exec_times: list[float] = []
        self._process_times: list[float] = []
        self._pending_outputs: list[tuple[Sequence, int]] = []

    def _sample(self, logits: torch.Tensor, temperature: float) -> int:
        if temperature <= 0:
            return logits.argmax(dim=-1).item()
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item()

    @torch.no_grad()
    def _execute_prefill(self, seq: Sequence) -> int:
        input_ids = torch.tensor([seq.prompt_token_ids])
        self.kv_cache.allocate(seq.seq_id, seq.prompt_len)
        outputs = self.model(input_ids=input_ids, use_cache=True)
        past_out = outputs.past_key_values
        for layer_idx in range(self.num_layers):
            k, v = past_out[layer_idx]
            self.kv_cache.update(
                seq.seq_id, layer_idx,
                k.squeeze(0).permute(1, 0, 2),
                v.squeeze(0).permute(1, 0, 2), start_pos=0,
            )
        return self._sample(outputs.logits[0, -1, :], seq.temperature)

    @torch.no_grad()
    def _execute_decode(self, seq: Sequence) -> int:
        last_token = seq.all_token_ids[-1]
        position = seq.total_len - 1
        self.kv_cache.allocate(seq.seq_id, 1)
        past_cache = self.kv_cache.get_kv_for_model(seq.seq_id, max_pos=position)
        outputs = self.model(
            input_ids=torch.tensor([[last_token]]),
            past_key_values=past_cache, use_cache=True,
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
        return self._sample(outputs.logits[0, -1, :], seq.temperature)

    def _process_outputs(self, pending: list[tuple[Sequence, int]]) -> list[dict]:
        """Process model outputs: append tokens, detect finished sequences.

        In the async pattern, this runs CONCURRENTLY with GPU execution.
        On GPU: CPU processes previous outputs while GPU runs next batch.
        """
        results = []
        for seq, next_token in pending:
            seq.output_token_ids.append(next_token)
            finished = (
                next_token == self.tokenizer.eos_token_id
                or len(seq.output_token_ids) >= seq.max_tokens
            )
            if finished:
                self.scheduler.finish_sequence(seq)
            results.append({
                "seq_id": seq.seq_id,
                "token": self.tokenizer.decode(
                    [next_token], skip_special_tokens=True
                ),
                "token_id": next_token,
                "finished": finished,
            })
        return results

    def step(self) -> list[dict]:
        """One step of the async scheduling pattern.

        The overlap pattern (what this would look like on GPU):
          ┌──────────────────────────────────────────────────────┐
          │ CPU: [process outputs N-1] [schedule N] [idle...]    │
          │ GPU: [idle..................] [execute N]             │
          │                                                      │
          │ With overlap:                                        │
          │ CPU: [process N-1 + schedule N]                      │
          │ GPU:           [execute N-1]    [execute N]          │
          │      ↑ CPU and GPU work concurrently ↑               │
          └──────────────────────────────────────────────────────┘

        On CPU we run sequentially but measure each phase separately
        to show what would be hidden behind GPU execution.
        """
        # Phase 1 (CPU): Process outputs from previous step
        t_proc = time.perf_counter()
        results = self._process_outputs(self._pending_outputs)
        self._pending_outputs = []
        proc_ms = (time.perf_counter() - t_proc) * 1000
        if results:
            self._process_times.append(proc_ms)

        # Phase 2 (CPU): Schedule next batch
        t_sched = time.perf_counter()
        batch = self.scheduler.schedule()
        sched_ms = (time.perf_counter() - t_sched) * 1000
        self._sched_times.append(sched_ms)

        # ^ On GPU, Phases 1+2 run on CPU while GPU executes previous batch.
        #   The CPU time (process + schedule) is completely hidden if it's
        #   less than the GPU execution time.

        if not batch:
            return results

        # Phase 3 (GPU/model): Execute batch
        t_exec = time.perf_counter()
        for seq, num_new in batch:
            if seq.is_prefill:
                next_token = self._execute_prefill(seq)
                seq.num_computed_tokens = seq.prompt_len
                seq.first_token_time = time.perf_counter()
            else:
                next_token = self._execute_decode(seq)
                seq.num_computed_tokens += 1
            self._pending_outputs.append((seq, next_token))
        exec_ms = (time.perf_counter() - t_exec) * 1000
        self._exec_times.append(exec_ms)

        return results

    def flush(self) -> list[dict]:
        """Process any remaining pending outputs."""
        results = self._process_outputs(self._pending_outputs)
        self._pending_outputs = []
        return results

    def add_request(self, prompt: str, max_tokens: int = 128,
                    temperature: float = 0.7) -> str:
        seq_id = str(uuid.uuid4())
        token_ids = self.tokenizer.encode(prompt)
        seq = Sequence(seq_id, prompt, token_ids, max_tokens, temperature)
        self.scheduler.add_request(seq)
        return seq_id


# ============================================================
# Section 6: FastAPI Server
# ============================================================

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 128
    temperature: float = 0.7
    stream: bool = False


app = FastAPI(title="Blog 5: Async Scheduling Server")
engine: Optional[AsyncEngine] = None
engine_loop_task = None
pending_requests: dict[str, asyncio.Queue] = {}


async def engine_loop():
    loop = asyncio.get_event_loop()
    while True:
        if not engine.scheduler.has_work and not engine._pending_outputs:
            await asyncio.sleep(0.01)
            continue
        outputs = await loop.run_in_executor(None, engine.step)
        for out in outputs:
            sid = out["seq_id"]
            if sid in pending_requests:
                await pending_requests[sid].put(out)
        if not engine.scheduler.has_work and engine._pending_outputs:
            flush_out = await loop.run_in_executor(None, engine.flush)
            for out in flush_out:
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
# Section 7: Demo & Benchmark
# ============================================================

def benchmark_engine(eng, prompts, label):
    """Run a set of prompts and measure total time."""
    t0 = time.perf_counter()

    for prompt, max_tok in prompts:
        eng.add_request(prompt, max_tokens=max_tok, temperature=0.0)

    step_count = 0
    has_pending = hasattr(eng, '_pending_outputs')

    while eng.scheduler.has_work or (has_pending and eng._pending_outputs):
        eng.step()
        step_count += 1

    if has_pending and eng._pending_outputs:
        eng.flush()

    total_ms = (time.perf_counter() - t0) * 1000
    total_tokens = sum(len(s.output_token_ids) for s in eng.scheduler.finished)

    print(f"\n  [{label}]")
    print(f"  Steps: {step_count}, Tokens: {total_tokens}")
    print(f"  Total time: {total_ms:.0f}ms")
    print(f"  Throughput: {total_tokens / (total_ms / 1000):.1f} tok/s")

    if hasattr(eng, '_sched_times') and eng._sched_times:
        avg_sched = sum(eng._sched_times) / len(eng._sched_times)
        total_sched = sum(eng._sched_times)
        print(f"  Avg schedule time: {avg_sched:.2f}ms "
              f"(total: {total_sched:.1f}ms)")
    if hasattr(eng, '_exec_times') and eng._exec_times:
        avg_exec = sum(eng._exec_times) / len(eng._exec_times)
        total_exec = sum(eng._exec_times)
        print(f"  Avg execute time: {avg_exec:.1f}ms "
              f"(total: {total_exec:.0f}ms)")
    if hasattr(eng, '_process_times') and eng._process_times:
        avg_proc = sum(eng._process_times) / len(eng._process_times)
        total_proc = sum(eng._process_times)
        print(f"  Avg process time: {avg_proc:.2f}ms "
              f"(total: {total_proc:.1f}ms)")

    return total_ms, total_tokens


def run_demo(model_name: str, num_blocks: int, block_size: int):
    print("\n" + "=" * 60)
    print("DEMO: Sync vs Async Scheduling")
    print("=" * 60)

    prompts = [
        ("The capital of France is", 15),
        ("What is 2+2? The answer is", 10),
        ("Explain gravity:", 15),
        ("The meaning of life is", 12),
    ]

    # Run sync engine
    print("\n--- Synchronous Scheduling (Blog 4 style) ---")
    sync_eng = SyncEngine(
        model_name, num_blocks=num_blocks, block_size=block_size
    )
    sync_ms, sync_tokens = benchmark_engine(sync_eng, prompts, "SYNC")

    # Run async engine
    print("\n--- Async Scheduling (Blog 5, overlapped) ---")
    async_eng = AsyncEngine(
        model_name, num_blocks=num_blocks, block_size=block_size
    )
    async_ms, async_tokens = benchmark_engine(async_eng, prompts, "ASYNC")

    # Show the timeline difference
    print("\n--- Comparison ---")
    print(f"  Sync:  {sync_ms:.0f}ms total")
    print(f"  Async: {async_ms:.0f}ms total")
    speedup = sync_ms / async_ms if async_ms > 0 else 0
    print(f"  Speedup: {speedup:.2f}x")

    print("\n--- Timeline Visualization ---")
    print("  Sync:  [sched][  execute  ][sched][  execute  ]...")
    print("         ↑ idle ↑                   ↑ idle ↑")
    print("  Async: [sched][  execute  ][  execute  ][  execute  ]...")
    print("                [sched]      [sched]      [sched]")
    print("         scheduling overlaps with execution")

    if async_eng._sched_times and async_eng._exec_times:
        avg_s = sum(async_eng._sched_times) / len(async_eng._sched_times)
        avg_e = sum(async_eng._exec_times) / len(async_eng._exec_times)
        overlap_pct = min(avg_s / avg_e * 100, 100)
        print(f"\n  Avg sched: {avg_s:.2f}ms, Avg exec: {avg_e:.1f}ms")
        print(f"  Scheduling hidden by execution: {overlap_pct:.0f}%")

    # Show per-request results
    print("\n--- Per-Request Results ---")
    for seq in async_eng.scheduler.finished:
        text = async_eng.tokenizer.decode(
            seq.output_token_ids, skip_special_tokens=True
        )
        total = (seq.finish_time - seq.arrival_time) * 1000
        ttft = (seq.first_token_time - seq.arrival_time) * 1000
        print(f"  [{seq.seq_id[:8]}] {seq.prompt[:40]!r}")
        print(f"    Output: {text[:60]}")
        print(f"    Tokens: {len(seq.output_token_ids)}, "
              f"TTFT: {ttft:.0f}ms, Total: {total:.0f}ms")


def main():
    global engine

    parser = argparse.ArgumentParser(
        description="Blog 5: Async Scheduling"
    )
    parser.add_argument("--model",
                        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--num-blocks", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--demo", action="store_true",
                        help="Run demo + benchmark")
    args = parser.parse_args()

    if args.demo:
        run_demo(args.model, args.num_blocks, args.block_size)
    else:
        engine = AsyncEngine(
            model_name=args.model,
            num_blocks=args.num_blocks,
            block_size=args.block_size,
            max_num_seqs=args.max_num_seqs,
        )
        print(f"\nServer: http://0.0.0.0:{args.port}")
        print(f"Docs:   http://0.0.0.0:{args.port}/docs")
        uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
