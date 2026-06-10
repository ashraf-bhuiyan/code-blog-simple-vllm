"""
Blog 13: Disaggregated Serving — Separate Prefill and Decode
Part of "Building an LLM Inference Engine from Scratch"

Prefill and decode have opposite hardware profiles. Prefill is
compute-bound (processing many tokens at once). Decode is memory-
bandwidth bound (generating one token at a time). Running both on
the same GPU means neither workload is optimally served.

Disaggregated serving splits them: prefill workers handle prompt
processing, then transfer the KV cache to decode workers that
handle token generation. Each pool can be independently sized
and optimized.

This file teaches:
  - Why prefill and decode have different hardware needs
  - The P/D architecture with KV transfer
  - KV Connector abstraction
  - End-to-end request lifecycle across prefill and decode

Usage:
    python 13_disaggregated_serving.py --demo
    python 13_disaggregated_serving.py --port 5000

Prerequisites: 01_naive_inference.py, 03_paged_attention.py
"""

import argparse
import hashlib
import math
import multiprocessing
import queue
import time
import uuid
from typing import Optional

import torch
from flask import Flask, jsonify, request
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


# ============================================================
# Section 1: KV Connector (Transport Abstraction)
# ============================================================

class KVConnector:
    """Abstract transport for KV cache between prefill and decode.

    In production, this could be:
      - Shared memory (same node)
      - RDMA/InfiniBand (across nodes)
      - NVLink (same node, GPU-to-GPU)
      - TCP sockets (fallback)

    We simulate with multiprocessing Queues.
    """

    def __init__(self):
        self.kv_queue = multiprocessing.Queue()
        self.result_queue = multiprocessing.Queue()

    def send_kv(self, request_id: str, token_ids: list[int],
                kv_data: list[tuple[torch.Tensor, torch.Tensor]],
                next_token: int):
        """Prefill worker sends computed KV cache to decode worker."""
        kv_cpu = [
            (k.cpu(), v.cpu()) for k, v in kv_data
        ]
        self.kv_queue.put({
            "request_id": request_id,
            "token_ids": token_ids,
            "kv_data": kv_cpu,
            "next_token": next_token,
        })

    def recv_kv(self, timeout: float = 30.0):
        """Decode worker receives KV cache from prefill worker."""
        try:
            return self.kv_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def send_result(self, request_id: str, response: str,
                    stats: dict):
        """Decode worker sends final result back."""
        self.result_queue.put({
            "request_id": request_id,
            "response": response,
            "stats": stats,
        })

    def recv_result(self, timeout: float = 60.0):
        """Get completed result."""
        try:
            return self.result_queue.get(timeout=timeout)
        except queue.Empty:
            return None


# ============================================================
# Section 2: Prefill Worker
# ============================================================

class PrefillWorker:
    """Handles prompt processing (compute-bound).

    This worker:
      1. Receives a prompt
      2. Runs the full prefill forward pass
      3. Sends the computed KV cache + first token to the decode worker
    """

    def __init__(self, model_name: str, connector: KVConnector):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32
        )
        self.model.eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.connector = connector

    @torch.no_grad()
    def process(self, request_id: str, prompt: str,
                temperature: float = 0.0) -> dict:
        """Run prefill and send KV to decode worker."""
        token_ids = self.tokenizer.encode(prompt)
        input_ids = torch.tensor([token_ids])

        t0 = time.perf_counter()
        outputs = self.model(input_ids=input_ids, use_cache=True)
        prefill_ms = (time.perf_counter() - t0) * 1000

        next_token = self._sample(outputs.logits[0, -1, :], temperature)

        # Extract KV cache as list of (K, V) tensors per layer
        kv_data = []
        past = outputs.past_key_values
        if isinstance(past, DynamicCache):
            for layer_idx in range(len(past)):
                k, v = past[layer_idx]
                kv_data.append((k.squeeze(0), v.squeeze(0)))
        else:
            for k, v in past:
                kv_data.append((k.squeeze(0), v.squeeze(0)))

        # Send KV to decode worker
        t_send = time.perf_counter()
        self.connector.send_kv(request_id, token_ids, kv_data, next_token)
        transfer_ms = (time.perf_counter() - t_send) * 1000

        return {
            "request_id": request_id,
            "prompt_tokens": len(token_ids),
            "first_token": self.tokenizer.decode([next_token]),
            "prefill_ms": round(prefill_ms, 1),
            "transfer_ms": round(transfer_ms, 1),
        }

    def _sample(self, logits, temperature):
        if temperature <= 0:
            return logits.argmax(dim=-1).item()
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item()


# ============================================================
# Section 3: Decode Worker
# ============================================================

class DecodeWorker:
    """Handles token generation (memory-bandwidth bound).

    This worker:
      1. Receives KV cache + first token from prefill worker
      2. Continues autoregressive generation
      3. Returns the full response
    """

    def __init__(self, model_name: str, connector: KVConnector):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32
        )
        self.model.eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.connector = connector

    @torch.no_grad()
    def process_one(self, max_tokens: int = 64,
                    temperature: float = 0.0) -> Optional[dict]:
        """Receive KV and generate tokens."""
        msg = self.connector.recv_kv(timeout=30.0)
        if msg is None:
            return None

        request_id = msg["request_id"]
        token_ids = msg["token_ids"]
        kv_cpu = msg["kv_data"]
        next_token = msg["next_token"]

        # Reconstruct KV cache
        t0 = time.perf_counter()
        past = DynamicCache()
        for layer_idx, (k, v) in enumerate(kv_cpu):
            past.update(k.unsqueeze(0), v.unsqueeze(0), layer_idx)
        restore_ms = (time.perf_counter() - t0) * 1000

        # Decode loop
        gen_tokens = [next_token]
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
            gen_tokens.append(next_token)

        decode_ms = (time.perf_counter() - t1) * 1000

        response = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)

        stats = {
            "num_tokens": len(gen_tokens),
            "restore_ms": round(restore_ms, 1),
            "decode_ms": round(decode_ms, 1),
            "prompt_tokens": len(token_ids),
        }

        self.connector.send_result(request_id, response, stats)
        return stats

    def _sample(self, logits, temperature):
        if temperature <= 0:
            return logits.argmax(dim=-1).item()
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item()


# ============================================================
# Section 4: Disaggregated Engine (Orchestrator)
# ============================================================

class DisaggregatedEngine:
    """Orchestrator that splits requests between P and D workers."""

    def __init__(self, model_name: str):
        print(f"Loading disaggregated engine: {model_name}")
        self.connector = KVConnector()
        print(f"  Loading prefill worker...")
        self.prefill_worker = PrefillWorker(model_name, self.connector)
        print(f"  Loading decode worker...")
        self.decode_worker = DecodeWorker(model_name, self.connector)
        self.tokenizer = self.prefill_worker.tokenizer

    def generate(self, prompt: str, max_tokens: int = 64,
                 temperature: float = 0.0) -> dict:
        request_id = str(uuid.uuid4())

        # Phase 1: Prefill
        prefill_stats = self.prefill_worker.process(
            request_id, prompt, temperature
        )

        # Phase 2: Decode
        decode_stats = self.decode_worker.process_one(
            max_tokens, temperature
        )

        # Phase 3: Get result
        result = self.connector.recv_result(timeout=5.0)

        return {
            "response": result["response"] if result else "",
            "request_id": request_id,
            "prefill_ms": prefill_stats["prefill_ms"],
            "transfer_ms": prefill_stats["transfer_ms"],
            "restore_ms": decode_stats["restore_ms"] if decode_stats else 0,
            "decode_ms": decode_stats["decode_ms"] if decode_stats else 0,
            "prompt_tokens": prefill_stats["prompt_tokens"],
            "gen_tokens": decode_stats["num_tokens"] if decode_stats else 0,
        }


# ============================================================
# Section 5: Flask Server
# ============================================================

app = Flask(__name__)
engine: Optional[DisaggregatedEngine] = None


@app.route("/health")
def health():
    return jsonify({"status": "ok", "mode": "disaggregated"})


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
# Section 6: Demo
# ============================================================

def run_demo(model_name: str):
    print("\n" + "=" * 60)
    print("DEMO: Disaggregated Serving (Prefill/Decode Split)")
    print("=" * 60)

    eng = DisaggregatedEngine(model_name)

    prompts = [
        "The capital of France is",
        "Machine learning is a type of",
        "The speed of light is approximately",
    ]

    print(f"\n--- Part 1: End-to-End Requests ---\n")
    for i, prompt in enumerate(prompts):
        result = eng.generate(prompt, max_tokens=20, temperature=0.0)
        print(f"  Request {i+1}: \"{prompt}\"")
        print(f"    Phase 1 (Prefill):  {result['prefill_ms']:.0f}ms "
              f"({result['prompt_tokens']} tokens)")
        print(f"    KV Transfer:        {result['transfer_ms']:.0f}ms")
        print(f"    KV Restore:         {result['restore_ms']:.0f}ms")
        print(f"    Phase 2 (Decode):   {result['decode_ms']:.0f}ms "
              f"({result['gen_tokens']} tokens)")
        print(f"    Response: \"{result['response'][:60]}\"")
        print()

    # Part 2: Why disaggregate?
    print(f"--- Part 2: Why Disaggregate? ---\n")
    print(f"  Prefill vs Decode hardware profiles:")
    print(f"")
    print(f"  ┌──────────────┬─────────────────┬───────────────────┐")
    print(f"  │              │     Prefill      │      Decode       │")
    print(f"  ├──────────────┼─────────────────┼───────────────────┤")
    print(f"  │ Bottleneck   │ Compute (FLOPs) │ Memory bandwidth  │")
    print(f"  │ Tokens/step  │ Many (prompt)   │ One               │")
    print(f"  │ GPU util     │ High (80-100%)  │ Low (5-20%)       │")
    print(f"  │ Latency goal │ Low TTFT        │ Low ITL           │")
    print(f"  │ Batch size   │ Large OK        │ Large helps       │")
    print(f"  │ Ideal GPU    │ High compute    │ High bandwidth    │")
    print(f"  └──────────────┴─────────────────┴───────────────────┘")
    print(f"")
    print(f"  With disaggregation:")
    print(f"    • Prefill pool: sized for peak prompt processing")
    print(f"    • Decode pool: sized for concurrent active sequences")
    print(f"    • Each pool independently scaled and optimized")
    print(f"    • No more long prefills starving decode requests")

    # Part 3: Architecture
    print(f"\n--- Part 3: Architecture ---\n")
    print(f"  ┌────────────┐     ┌────────────────┐     ┌────────────┐")
    print(f"  │   Client   │────►│  API Router    │────►│  Response   │")
    print(f"  └────────────┘     └───────┬────────┘     └────────────┘")
    print(f"                             │                     ▲")
    print(f"                     ┌───────┴───────┐             │")
    print(f"                     │               │             │")
    print(f"              ┌──────▼──────┐  ┌─────▼──────┐      │")
    print(f"              │  Prefill    │  │  Prefill   │      │")
    print(f"              │  Worker 0   │  │  Worker 1  │      │")
    print(f"              └──────┬──────┘  └─────┬──────┘      │")
    print(f"                     │               │             │")
    print(f"                     │  KV Transfer  │             │")
    print(f"                     │  (RDMA/NVLink)│             │")
    print(f"                     │               │             │")
    print(f"              ┌──────▼──────┐  ┌─────▼──────┐      │")
    print(f"              │  Decode     │  │  Decode    │      │")
    print(f"              │  Worker 0   │──│  Worker 1  │──────┘")
    print(f"              └─────────────┘  └────────────┘")

    # Part 4: KV transfer cost
    print(f"\n--- Part 4: KV Transfer Cost ---\n")
    r = eng.generate(prompts[0], max_tokens=10, temperature=0.0)
    total = (r['prefill_ms'] + r['transfer_ms'] +
             r['restore_ms'] + r['decode_ms'])
    print(f"  Latency breakdown:")
    print(f"    Prefill:   {r['prefill_ms']:6.1f}ms "
          f"({r['prefill_ms']/total*100:.0f}%)")
    print(f"    Transfer:  {r['transfer_ms']:6.1f}ms "
          f"({r['transfer_ms']/total*100:.0f}%)")
    print(f"    Restore:   {r['restore_ms']:6.1f}ms "
          f"({r['restore_ms']/total*100:.0f}%)")
    print(f"    Decode:    {r['decode_ms']:6.1f}ms "
          f"({r['decode_ms']/total*100:.0f}%)")
    print(f"    Total:     {total:6.1f}ms")
    print(f"")
    print(f"  KV transfer cost for a 70B model:")
    print(f"    Per token per layer: 2 × num_kv_heads × head_dim × 2 bytes")
    print(f"    Llama 70B: 2 × 8 × 128 × 2 = 4 KB/token/layer")
    print(f"    80 layers, 1000 tokens: 80 × 1000 × 4KB = 320 MB")
    print(f"    At 100 GB/s NVLink: 3.2 ms")
    print(f"    At 25 GB/s InfiniBand: 12.8 ms")

    print(f"\n--- Summary ---")
    print(f"  Disaggregated serving separates prefill and decode.")
    print(f"  Prefill workers process prompts (compute-bound).")
    print(f"  Decode workers generate tokens (memory-bound).")
    print(f"  KV cache transfers via KVConnector (pluggable transport).")
    print(f"  Each pool scales independently for optimal resource use.")


def main():
    global engine

    parser = argparse.ArgumentParser(
        description="Blog 13: Disaggregated Serving"
    )
    parser.add_argument("--model",
                        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--demo", action="store_true", help="Run demo")
    args = parser.parse_args()

    if args.demo:
        run_demo(args.model)
    else:
        engine = DisaggregatedEngine(args.model)
        print(f"\nServer: http://0.0.0.0:{args.port}")
        app.run(host="0.0.0.0", port=args.port, debug=False)


if __name__ == "__main__":
    main()
