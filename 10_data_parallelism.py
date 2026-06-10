"""
Blog 10: Data Parallelism — Replicate the Model for Higher Throughput
Part of "Building an LLM Inference Engine from Scratch"

When the model fits on one GPU but you need to serve many concurrent
requests, data parallelism (DP) replicates the model across GPUs.
Each replica handles different requests independently. A load balancer
distributes incoming requests across replicas, multiplying throughput.

This file teaches:
  - Why DP is simpler than TP
  - Load balancing strategies (round-robin, least-pending)
  - DP × TP composition (e.g., 8 GPUs = DP=2 × TP=4)
  - Throughput scaling with replicas

Usage:
    python 10_data_parallelism.py --demo                # run demo
    python 10_data_parallelism.py --port 5000 --dp 4    # server with 4 replicas

Prerequisites: 01_naive_inference.py
Requires: Multiple CUDA GPUs
"""

import argparse
import os
import queue
import threading
import time
import uuid
from typing import Optional

import torch
from flask import Flask, jsonify, request
from transformers import AutoModelForCausalLM, AutoTokenizer


# ============================================================
# Section 1: Single-GPU Worker
# ============================================================

class InferenceWorker:
    """A single model replica on one GPU."""

    def __init__(self, worker_id: int, model_name: str,
                 device: torch.device):
        self.worker_id = worker_id
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32
        ).to(device)
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.requests_served = 0
        self.total_tokens = 0
        self.lock = threading.Lock()

    @torch.no_grad()
    def generate(self, prompt: str, max_tokens: int = 64,
                 temperature: float = 0.0) -> dict:
        t0 = time.perf_counter()
        token_ids = self.tokenizer.encode(prompt)
        input_ids = torch.tensor([token_ids], device=self.device)

        outputs = self.model(input_ids=input_ids, use_cache=True)
        past = outputs.past_key_values
        next_token = self._sample(outputs.logits[0, -1, :], temperature)

        gen_tokens = [next_token]
        for _ in range(max_tokens - 1):
            if next_token == self.tokenizer.eos_token_id:
                break
            out = self.model(
                input_ids=torch.tensor([[next_token]], device=self.device),
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            next_token = self._sample(out.logits[0, -1, :], temperature)
            gen_tokens.append(next_token)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        with self.lock:
            self.requests_served += 1
            self.total_tokens += len(gen_tokens)

        return {
            "response": self.tokenizer.decode(
                gen_tokens, skip_special_tokens=True
            ),
            "num_tokens": len(gen_tokens),
            "worker_id": self.worker_id,
            "device": str(self.device),
            "time_ms": round(elapsed_ms, 1),
        }

    def _sample(self, logits: torch.Tensor, temperature: float) -> int:
        if temperature <= 0:
            return logits.argmax(dim=-1).item()
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item()


# ============================================================
# Section 2: Load Balancer
# ============================================================

class LoadBalancer:
    """Distributes requests across DP workers.

    Strategies:
      - round_robin: cycle through workers in order
      - least_pending: send to the worker with fewest in-flight requests
    """

    def __init__(self, workers: list[InferenceWorker],
                 strategy: str = "round_robin"):
        self.workers = workers
        self.strategy = strategy
        self._rr_counter = 0
        self._pending = {i: 0 for i in range(len(workers))}
        self._lock = threading.Lock()

    def select_worker(self) -> InferenceWorker:
        with self._lock:
            if self.strategy == "round_robin":
                idx = self._rr_counter % len(self.workers)
                self._rr_counter += 1
            elif self.strategy == "least_pending":
                idx = min(self._pending, key=self._pending.get)
            else:
                idx = 0

            self._pending[idx] += 1
            return self.workers[idx]

    def release_worker(self, worker: InferenceWorker):
        with self._lock:
            self._pending[worker.worker_id] -= 1

    def generate(self, prompt: str, max_tokens: int = 64,
                 temperature: float = 0.0) -> dict:
        worker = self.select_worker()
        try:
            return worker.generate(prompt, max_tokens, temperature)
        finally:
            self.release_worker(worker)


# ============================================================
# Section 3: Data-Parallel Engine
# ============================================================

class DataParallelEngine:
    """Engine that manages multiple model replicas across GPUs."""

    def __init__(self, model_name: str, dp_degree: int,
                 strategy: str = "round_robin"):
        num_gpus = torch.cuda.device_count()
        if dp_degree > num_gpus:
            raise ValueError(
                f"Requested DP={dp_degree} but only {num_gpus} GPUs available"
            )

        print(f"Creating {dp_degree} model replicas...")
        self.workers = []
        for i in range(dp_degree):
            device = torch.device(f"cuda:{i}")
            print(f"  Worker {i}: loading on {device} "
                  f"({torch.cuda.get_device_name(i)})")
            worker = InferenceWorker(i, model_name, device)
            self.workers.append(worker)

        self.lb = LoadBalancer(self.workers, strategy=strategy)
        self.dp_degree = dp_degree
        print(f"  Strategy: {strategy}")

    def generate(self, prompt: str, max_tokens: int = 64,
                 temperature: float = 0.0) -> dict:
        return self.lb.generate(prompt, max_tokens, temperature)

    def stats(self) -> dict:
        worker_stats = []
        for w in self.workers:
            worker_stats.append({
                "worker_id": w.worker_id,
                "device": str(w.device),
                "requests_served": w.requests_served,
                "total_tokens": w.total_tokens,
            })
        return {
            "dp_degree": self.dp_degree,
            "workers": worker_stats,
        }


# ============================================================
# Section 4: Flask Server
# ============================================================

app = Flask(__name__)
engine: Optional[DataParallelEngine] = None


@app.route("/health")
def health():
    return jsonify(engine.stats())


@app.route("/generate", methods=["POST"])
def generate_endpoint():
    data = request.get_json()
    if not data or "prompt" not in data:
        return jsonify({"error": "Missing 'prompt'"}), 400
    return jsonify(engine.generate(
        data["prompt"],
        max_tokens=data.get("max_tokens", 64),
        temperature=data.get("temperature", 0.0),
    ))


# ============================================================
# Section 5: Demo
# ============================================================

def run_demo(model_name: str, dp_degree: int):
    print("\n" + "=" * 60)
    print("DEMO: Data Parallelism")
    print("=" * 60)

    print(f"\n  DP degree: {dp_degree}")
    print(f"  GPUs: {dp_degree}x {torch.cuda.get_device_name(0)}")

    eng = DataParallelEngine(model_name, dp_degree, strategy="round_robin")

    prompts = [
        "The capital of France is",
        "The largest planet in our solar system is",
        "Water freezes at",
        "The speed of light is approximately",
        "Python is a programming language that",
        "Machine learning is",
        "The Earth orbits the",
        "Artificial intelligence can",
    ]

    # ---- Part 1: Sequential (single worker) ----
    print(f"\n--- Part 1: Sequential (1 worker) ---")
    single_eng = DataParallelEngine(model_name, 1, strategy="round_robin")

    t0 = time.perf_counter()
    for p in prompts:
        single_eng.generate(p, max_tokens=20, temperature=0.0)
    seq_time = time.perf_counter() - t0
    seq_tok = sum(w.total_tokens for w in single_eng.workers)

    print(f"  {len(prompts)} requests, 1 GPU")
    print(f"  Total time: {seq_time:.1f}s")
    print(f"  Throughput: {seq_tok / seq_time:.1f} tok/s")

    # ---- Part 2: Parallel (all workers) ----
    print(f"\n--- Part 2: Concurrent ({dp_degree} workers) ---")

    results = [None] * len(prompts)

    def run_request(idx, prompt):
        results[idx] = eng.generate(prompt, max_tokens=20, temperature=0.0)

    t0 = time.perf_counter()
    threads = []
    for i, p in enumerate(prompts):
        t = threading.Thread(target=run_request, args=(i, p))
        threads.append(t)
        t.start()
    for t in threads:
        t.join()
    par_time = time.perf_counter() - t0
    par_tok = sum(w.total_tokens for w in eng.workers)

    print(f"  {len(prompts)} requests, {dp_degree} GPUs")
    print(f"  Total time: {par_time:.1f}s")
    print(f"  Throughput: {par_tok / par_time:.1f} tok/s")
    print(f"  Speedup: {seq_time / par_time:.1f}x")

    # Show which worker handled which request
    print(f"\n  Request distribution:")
    for i, r in enumerate(results):
        if r:
            short = prompts[i][:40]
            print(f"    Request {i} → Worker {r['worker_id']} "
                  f"({r['device']}): \"{short}...\"")

    # Worker stats
    print(f"\n  Per-worker stats:")
    for w in eng.workers:
        print(f"    Worker {w.worker_id} ({w.device}): "
              f"{w.requests_served} requests, "
              f"{w.total_tokens} tokens")

    # ---- Part 3: DP × TP composition ----
    print(f"\n--- Part 3: DP × TP Composition ---")
    print(f"  With 8 GPUs, you can compose DP and TP:")
    print(f"")
    print(f"  DP=8, TP=1: 8 independent replicas")
    print(f"    [GPU0: full model] [GPU1: full model] ... [GPU7: full model]")
    print(f"    Best for: small models that fit on 1 GPU")
    print(f"    Throughput: ~8x single GPU")
    print(f"")
    print(f"  DP=4, TP=2: 4 replicas, each split across 2 GPUs")
    print(f"    [GPU0+1: model] [GPU2+3: model] [GPU4+5: model] [GPU6+7: model]")
    print(f"    Best for: models that need 2 GPUs (70B at FP16)")
    print(f"    Throughput: ~4x single TP=2 pair")
    print(f"")
    print(f"  DP=2, TP=4: 2 replicas, each split across 4 GPUs")
    print(f"    [GPU0+1+2+3: model] [GPU4+5+6+7: model]")
    print(f"    Best for: models that need 4 GPUs (large models)")
    print(f"    Throughput: ~2x single TP=4 group")
    print(f"")
    print(f"  DP=1, TP=8: 1 replica across all 8 GPUs")
    print(f"    [GPU0+1+2+3+4+5+6+7: model]")
    print(f"    Best for: models that need 8 GPUs (405B)")
    print(f"    Throughput: 1x (no replication)")
    print(f"")
    print(f"  Rule: DP × TP = total GPUs")
    print(f"  DP scales throughput, TP enables larger models")

    # ---- Part 4: Cache-aware routing ----
    print(f"\n--- Part 4: Cache-Aware Routing (SGLang) ---")
    print(f"  SGLang routes requests to the replica most likely to")
    print(f"  have a prefix cache hit. If two requests share the")
    print(f"  same system prompt, routing them to the same replica")
    print(f"  means the second request's prefix is already cached.")
    print(f"")
    print(f"  Naive round-robin: each request goes to a different")
    print(f"  replica → no cache reuse across requests.")
    print(f"")
    print(f"  Cache-aware: hash the prompt prefix → always route")
    print(f"  requests with the same prefix to the same replica")
    print(f"  → maximize prefix cache hits.")

    # ---- Summary ----
    print(f"\n--- Summary ---")
    print(f"  Data parallelism replicates the model for throughput.")
    print(f"  No communication between replicas (unlike TP).")
    if par_time < seq_time:
        print(f"  With {dp_degree} replicas: ~{seq_time / par_time:.1f}x "
              f"throughput improvement.")
    else:
        print(f"  Note: with TinyLlama on H100, Python GIL overhead")
        print(f"  dominates (GPU compute is tiny). In production with")
        print(f"  larger models and separate processes, DP gives ~Nx")
        print(f"  throughput scaling.")
    print(f"  Compose with TP when models don't fit on one GPU.")


def main():
    global engine

    parser = argparse.ArgumentParser(
        description="Blog 10: Data Parallelism"
    )
    parser.add_argument("--model",
                        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--dp", type=int, default=2,
                        help="Data parallelism degree")
    parser.add_argument("--strategy", default="round_robin",
                        choices=["round_robin", "least_pending"])
    parser.add_argument("--demo", action="store_true", help="Run demo")
    args = parser.parse_args()

    if args.demo:
        run_demo(args.model, args.dp)
    else:
        engine = DataParallelEngine(
            args.model, args.dp, strategy=args.strategy
        )
        print(f"\nServer: http://0.0.0.0:{args.port}")
        print(f"DP={args.dp}, Strategy={args.strategy}")
        app.run(host="0.0.0.0", port=args.port, debug=False)


if __name__ == "__main__":
    main()
