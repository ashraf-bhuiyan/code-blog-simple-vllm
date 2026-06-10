"""
Blog 12: KV CPU Offloading — Use CPU Memory as Extended Cache
Part of "Building an LLM Inference Engine from Scratch"

GPU memory limits how many concurrent requests you can serve. When
GPU KV cache blocks run out, new requests must wait. KV CPU offloading
uses CPU DRAM (typically 10-100x larger than GPU HBM) as a backing
store: completed sequences' KV blocks are saved to CPU, and restored
if a matching prefix arrives later — avoiding recomputation.

This file teaches:
  - GPU vs CPU memory hierarchy for KV cache
  - Swap-out: GPU → CPU (pinned memory, async transfer)
  - Swap-in: CPU → GPU (restore cached KV)
  - Two-tier cache: GPU hot cache + CPU cold cache
  - Integration with prefix caching

Usage:
    python 12_kv_cpu_offloading.py --demo
    python 12_kv_cpu_offloading.py --port 5000

Prerequisites: 03_paged_attention.py, 07_prefix_caching.py
"""

import argparse
import hashlib
import math
import time
import uuid
from collections import OrderedDict
from typing import Optional

import torch
from flask import Flask, jsonify, request
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


# ============================================================
# Section 1: Two-Tier KV Cache (GPU + CPU)
# ============================================================

class TwoTierKVCache:
    """KV cache with GPU hot tier and CPU cold tier.

    GPU tier: fast, limited (e.g., 80GB on H100)
    CPU tier: slower, large (e.g., 512GB system RAM)

    When a sequence finishes on GPU:
      1. Its KV blocks are hashed (prefix caching)
      2. Blocks are copied to CPU pinned memory (swap-out)
      3. GPU blocks are freed for new requests

    When a new request arrives with a matching prefix:
      1. Hash lookup finds matching blocks in CPU tier
      2. Blocks are copied back to GPU (swap-in)
      3. Request skips prefill for cached tokens
    """

    def __init__(self, num_gpu_blocks: int, num_cpu_blocks: int,
                 block_size: int, num_layers: int,
                 num_kv_heads: int, head_dim: int,
                 device: torch.device = None):
        self.block_size = block_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = device or torch.device("cpu")

        # GPU tier
        self.gpu_k = torch.zeros(
            num_gpu_blocks, num_layers, block_size, num_kv_heads, head_dim,
            device=self.device,
        )
        self.gpu_v = torch.zeros(
            num_gpu_blocks, num_layers, block_size, num_kv_heads, head_dim,
            device=self.device,
        )
        self.gpu_free = list(range(num_gpu_blocks))

        # CPU tier (pinned memory for fast GPU↔CPU transfer)
        self.cpu_k = torch.zeros(
            num_cpu_blocks, num_layers, block_size, num_kv_heads, head_dim,
            pin_memory=(self.device.type == "cuda"),
        )
        self.cpu_v = torch.zeros(
            num_cpu_blocks, num_layers, block_size, num_kv_heads, head_dim,
            pin_memory=(self.device.type == "cuda"),
        )
        self.cpu_free = list(range(num_cpu_blocks))

        # Hash-based cache lookup (prefix caching)
        self.gpu_hash_to_block: OrderedDict[str, int] = OrderedDict()
        self.cpu_hash_to_block: OrderedDict[str, int] = OrderedDict()

        # Per-sequence state
        self.block_tables: dict[str, list[int]] = {}
        self.seq_lengths: dict[str, int] = {}

        # Stats
        self.gpu_hits = 0
        self.cpu_hits = 0
        self.misses = 0
        self.swap_outs = 0
        self.swap_ins = 0

    def _hash_block(self, parent_hash: Optional[str],
                    token_ids: tuple) -> str:
        data = f"{parent_hash}:{token_ids}"
        return hashlib.sha256(data.encode()).hexdigest()[:16]

    def compute_block_hashes(self, token_ids: list[int]) -> list[str]:
        hashes = []
        parent = None
        for i in range(0, len(token_ids), self.block_size):
            block_tokens = tuple(token_ids[i:i + self.block_size])
            if len(block_tokens) < self.block_size:
                break
            h = self._hash_block(parent, block_tokens)
            hashes.append(h)
            parent = h
        return hashes

    def allocate(self, seq_id: str, token_ids: list[int]) -> tuple:
        """Allocate blocks with two-tier cache lookup.

        Returns: (cached_tokens, new_tokens, source)
          source: 'gpu_hit', 'cpu_hit', or 'miss'
        """
        self.block_tables[seq_id] = []
        self.seq_lengths[seq_id] = len(token_ids)
        hashes = self.compute_block_hashes(token_ids)

        cached_blocks = 0
        source = "miss"

        for h in hashes:
            if h in self.gpu_hash_to_block:
                # GPU cache hit — reuse directly
                gpu_block = self.gpu_hash_to_block[h]
                self.gpu_hash_to_block.move_to_end(h)
                self.block_tables[seq_id].append(gpu_block)
                cached_blocks += 1
                self.gpu_hits += 1
                source = "gpu_hit"

            elif h in self.cpu_hash_to_block:
                # CPU cache hit — swap in to GPU
                cpu_block = self.cpu_hash_to_block[h]
                gpu_block = self._alloc_gpu_block()
                if gpu_block is None:
                    break
                self._swap_in(cpu_block, gpu_block)
                self.gpu_hash_to_block[h] = gpu_block
                self.block_tables[seq_id].append(gpu_block)
                cached_blocks += 1
                self.cpu_hits += 1
                self.swap_ins += 1
                source = "cpu_hit"
            else:
                break

        cached_tokens = cached_blocks * self.block_size
        remaining = len(token_ids) - cached_tokens
        new_blocks = math.ceil(remaining / self.block_size)

        for _ in range(new_blocks):
            gpu_block = self._alloc_gpu_block()
            if gpu_block is None:
                raise RuntimeError("Out of GPU KV cache blocks")
            self.block_tables[seq_id].append(gpu_block)
            self.misses += 1

        if cached_blocks == 0:
            source = "miss"

        return cached_tokens, remaining, source

    def _alloc_gpu_block(self) -> Optional[int]:
        if self.gpu_free:
            return self.gpu_free.pop()
        # Evict LRU cached block from GPU
        for h, block in list(self.gpu_hash_to_block.items()):
            del self.gpu_hash_to_block[h]
            return block
        return None

    def _swap_in(self, cpu_block: int, gpu_block: int):
        """Copy KV data from CPU to GPU."""
        self.gpu_k[gpu_block].copy_(self.cpu_k[cpu_block])
        self.gpu_v[gpu_block].copy_(self.cpu_v[cpu_block])

    def swap_out_sequence(self, seq_id: str, token_ids: list[int]):
        """Move a completed sequence's KV blocks to CPU tier."""
        if seq_id not in self.block_tables:
            return

        hashes = self.compute_block_hashes(token_ids)
        block_table = self.block_tables[seq_id]

        for i, h in enumerate(hashes):
            if i >= len(block_table):
                break
            if h in self.gpu_hash_to_block or h in self.cpu_hash_to_block:
                continue

            gpu_block = block_table[i]
            if self.cpu_free:
                cpu_block = self.cpu_free.pop()
                self.cpu_k[cpu_block].copy_(self.gpu_k[gpu_block])
                self.cpu_v[cpu_block].copy_(self.gpu_v[gpu_block])
                self.cpu_hash_to_block[h] = cpu_block
                self.swap_outs += 1

    def free_gpu(self, seq_id: str):
        """Free GPU blocks for a sequence."""
        if seq_id in self.block_tables:
            for block in self.block_tables[seq_id]:
                if block not in self.gpu_hash_to_block.values():
                    self.gpu_free.append(block)
            del self.block_tables[seq_id]
            del self.seq_lengths[seq_id]

    def update(self, seq_id: str, layer_idx: int,
               keys: torch.Tensor, values: torch.Tensor,
               start_pos: int):
        block_table = self.block_tables[seq_id]
        for i in range(keys.shape[0]):
            pos = start_pos + i
            logical = pos // self.block_size
            offset = pos % self.block_size
            physical = block_table[logical]
            self.gpu_k[physical, layer_idx, offset] = keys[i]
            self.gpu_v[physical, layer_idx, offset] = values[i]

    def get_kv_for_model(self, seq_id: str,
                         max_pos: Optional[int] = None) -> DynamicCache:
        cache = DynamicCache()
        seq_len = max_pos or self.seq_lengths[seq_id]
        block_table = self.block_tables[seq_id]
        for layer_idx in range(self.num_layers):
            k = torch.zeros(
                seq_len, self.num_kv_heads, self.head_dim,
                device=self.device,
            )
            v = torch.zeros(
                seq_len, self.num_kv_heads, self.head_dim,
                device=self.device,
            )
            for pos in range(seq_len):
                logical = pos // self.block_size
                offset = pos % self.block_size
                physical = block_table[logical]
                k[pos] = self.gpu_k[physical, layer_idx, offset]
                v[pos] = self.gpu_v[physical, layer_idx, offset]
            cache.update(
                k.permute(1, 0, 2).unsqueeze(0),
                v.permute(1, 0, 2).unsqueeze(0),
                layer_idx,
            )
        return cache

    def allocate_decode(self, seq_id: str, num_tokens: int) -> bool:
        current = self.seq_lengths[seq_id]
        new_len = current + num_tokens
        needed = math.ceil(new_len / self.block_size)
        have = len(self.block_tables[seq_id])
        to_alloc = needed - have
        if to_alloc <= 0:
            self.seq_lengths[seq_id] = new_len
            return True
        for _ in range(to_alloc):
            block = self._alloc_gpu_block()
            if block is None:
                return False
            self.block_tables[seq_id].append(block)
        self.seq_lengths[seq_id] = new_len
        return True

    def register_computed_blocks(self, seq_id: str,
                                 token_ids: list[int]):
        hashes = self.compute_block_hashes(token_ids)
        block_table = self.block_tables[seq_id]
        for i, h in enumerate(hashes):
            if i < len(block_table) and h not in self.gpu_hash_to_block:
                self.gpu_hash_to_block[h] = block_table[i]


# ============================================================
# Section 2: Engine with CPU Offloading
# ============================================================

class OffloadingEngine:
    """Inference engine with two-tier KV cache."""

    def __init__(self, model_name: str, num_gpu_blocks: int = 64,
                 num_cpu_blocks: int = 256, block_size: int = 16):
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

        self.cache = TwoTierKVCache(
            num_gpu_blocks=num_gpu_blocks,
            num_cpu_blocks=num_cpu_blocks,
            block_size=block_size,
            num_layers=self.num_layers,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
        )
        self.block_size = block_size

    @torch.no_grad()
    def generate(self, prompt: str, max_tokens: int = 64,
                 temperature: float = 0.0,
                 offload_after: bool = True) -> dict:
        seq_id = str(uuid.uuid4())
        token_ids = self.tokenizer.encode(prompt)
        prompt_len = len(token_ids)

        t0 = time.perf_counter()
        cached_tokens, new_tokens, source = self.cache.allocate(
            seq_id, token_ids
        )

        if cached_tokens > 0 and new_tokens > 0:
            past = self.cache.get_kv_for_model(seq_id, max_pos=cached_tokens)
            new_ids = torch.tensor([token_ids[cached_tokens:]])
            out = self.model(
                input_ids=new_ids, past_key_values=past, use_cache=True
            )
            past_out = out.past_key_values
            for li in range(self.num_layers):
                k, v = past_out[li]
                k_new = k[:, :, cached_tokens:, :].squeeze(0).permute(1, 0, 2)
                v_new = v[:, :, cached_tokens:, :].squeeze(0).permute(1, 0, 2)
                self.cache.update(
                    seq_id, li, k_new, v_new, start_pos=cached_tokens
                )
        elif cached_tokens == 0:
            input_ids = torch.tensor([token_ids])
            out = self.model(input_ids=input_ids, use_cache=True)
            past_out = out.past_key_values
            for li in range(self.num_layers):
                k, v = past_out[li]
                self.cache.update(
                    seq_id, li,
                    k.squeeze(0).permute(1, 0, 2),
                    v.squeeze(0).permute(1, 0, 2),
                    start_pos=0,
                )
        else:
            past = self.cache.get_kv_for_model(
                seq_id, max_pos=prompt_len - 1
            )
            out = self.model(
                input_ids=torch.tensor([token_ids[-1:]]),
                past_key_values=past,
                use_cache=True,
            )
            past_out = out.past_key_values
            for li in range(self.num_layers):
                k, v = past_out[li]
                self.cache.update(
                    seq_id, li,
                    k[:, :, -1:, :].squeeze(0).permute(1, 0, 2),
                    v[:, :, -1:, :].squeeze(0).permute(1, 0, 2),
                    start_pos=prompt_len - 1,
                )

        self.cache.register_computed_blocks(seq_id, token_ids)

        next_token = self._sample(out.logits[0, -1, :], temperature)
        prefill_ms = (time.perf_counter() - t0) * 1000

        gen_tokens = [next_token]
        position = prompt_len

        for _ in range(max_tokens - 1):
            if next_token == self.tokenizer.eos_token_id:
                break
            self.cache.allocate_decode(seq_id, 1)
            past = self.cache.get_kv_for_model(seq_id, max_pos=position)
            o = self.model(
                input_ids=torch.tensor([[next_token]]),
                past_key_values=past,
                use_cache=True,
            )
            past_out = o.past_key_values
            for li in range(self.num_layers):
                kf, vf = past_out[li]
                self.cache.update(
                    seq_id, li,
                    kf[:, :, -1:, :].squeeze(0).permute(1, 0, 2),
                    vf[:, :, -1:, :].squeeze(0).permute(1, 0, 2),
                    start_pos=position,
                )
            next_token = self._sample(o.logits[0, -1, :], temperature)
            gen_tokens.append(next_token)
            position += 1

        total_ms = (time.perf_counter() - t0) * 1000

        if offload_after:
            self.cache.swap_out_sequence(seq_id, token_ids)

        self.cache.free_gpu(seq_id)

        return {
            "response": self.tokenizer.decode(
                gen_tokens, skip_special_tokens=True
            ),
            "num_tokens": len(gen_tokens),
            "cached_tokens": cached_tokens,
            "new_tokens": new_tokens,
            "source": source,
            "prefill_ms": round(prefill_ms, 1),
            "total_ms": round(total_ms, 1),
        }

    def _sample(self, logits, temperature):
        if temperature <= 0:
            return logits.argmax(dim=-1).item()
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item()

    def stats(self) -> dict:
        c = self.cache
        total_lookups = c.gpu_hits + c.cpu_hits + c.misses
        return {
            "gpu_free_blocks": len(c.gpu_free),
            "cpu_free_blocks": len(c.cpu_free),
            "gpu_cached_blocks": len(c.gpu_hash_to_block),
            "cpu_cached_blocks": len(c.cpu_hash_to_block),
            "gpu_hits": c.gpu_hits,
            "cpu_hits": c.cpu_hits,
            "misses": c.misses,
            "swap_outs": c.swap_outs,
            "swap_ins": c.swap_ins,
            "hit_rate": round(
                (c.gpu_hits + c.cpu_hits) / max(1, total_lookups), 3
            ),
        }


# ============================================================
# Section 3: Flask Server
# ============================================================

app = Flask(__name__)
engine: Optional[OffloadingEngine] = None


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
# Section 4: Demo
# ============================================================

def run_demo(eng: OffloadingEngine):
    print("\n" + "=" * 60)
    print("DEMO: KV CPU Offloading")
    print("=" * 60)

    system_prompt = (
        "You are a helpful AI assistant. You provide clear, "
        "concise, and accurate answers to questions. "
    )
    questions = [
        "What is the capital of France?",
        "Explain gravity in one sentence.",
        "What is 2+2?",
        "Name three colors.",
        "What is Python?",
    ]

    print(f"\n--- Phase 1: Initial requests (cold cache) ---")
    for i, q in enumerate(questions[:3]):
        prompt = system_prompt + q
        result = eng.generate(prompt, max_tokens=15, temperature=0.0)
        print(f"  Request {i+1} [{result['source']}]: {q}")
        print(f"    Cached: {result['cached_tokens']} tokens, "
              f"Prefill: {result['prefill_ms']:.0f}ms")

    stats = eng.stats()
    print(f"\n  After Phase 1:")
    print(f"    GPU cached blocks: {stats['gpu_cached_blocks']}")
    print(f"    CPU cached blocks: {stats['cpu_cached_blocks']}")
    print(f"    Swap-outs: {stats['swap_outs']}")

    print(f"\n--- Phase 2: Repeat with same prefix (GPU cache hit) ---")
    for i, q in enumerate(questions[3:5]):
        prompt = system_prompt + q
        result = eng.generate(prompt, max_tokens=15, temperature=0.0)
        print(f"  Request {i+4} [{result['source']}]: {q}")
        print(f"    Cached: {result['cached_tokens']} tokens, "
              f"Prefill: {result['prefill_ms']:.0f}ms")

    stats = eng.stats()
    print(f"\n  After Phase 2:")
    print(f"    GPU hits: {stats['gpu_hits']}")
    print(f"    CPU hits: {stats['cpu_hits']}")
    print(f"    Misses: {stats['misses']}")
    print(f"    Swap-ins: {stats['swap_ins']}")
    print(f"    Swap-outs: {stats['swap_outs']}")

    print(f"\n--- Phase 3: Simulate GPU pressure + CPU restore ---")
    print(f"  (Using small GPU cache to force eviction)")

    small_eng = OffloadingEngine(
        model_name=eng.tokenizer.name_or_path,
        num_gpu_blocks=8,
        num_cpu_blocks=64,
        block_size=eng.block_size,
    )

    prompt_a = system_prompt + "What is machine learning?"
    prompt_b = system_prompt + "Explain quantum computing."

    r1 = small_eng.generate(prompt_a, max_tokens=10, temperature=0.0)
    print(f"  Request A [{r1['source']}]: {r1['cached_tokens']} cached")

    r2 = small_eng.generate(prompt_b, max_tokens=10, temperature=0.0)
    print(f"  Request B [{r2['source']}]: {r2['cached_tokens']} cached")

    stats = small_eng.stats()
    print(f"    CPU cached: {stats['cpu_cached_blocks']} blocks "
          f"(from swap-out)")

    r3 = small_eng.generate(prompt_a, max_tokens=10, temperature=0.0)
    print(f"  Request A again [{r3['source']}]: {r3['cached_tokens']} cached")
    print(f"    Swap-ins: {small_eng.stats()['swap_ins']} "
          f"(restored from CPU)")

    print(f"\n--- Summary ---")
    print(f"  Two-tier KV cache: GPU (fast, small) + CPU (slow, large)")
    print(f"  Completed sequences' KV blocks are swapped to CPU")
    print(f"  Matching prefixes check GPU first, then CPU")
    print(f"  CPU hits avoid recomputation at the cost of a memory copy")
    print(f"  Pinned memory enables async GPU↔CPU transfers on GPU")


def main():
    global engine

    parser = argparse.ArgumentParser(
        description="Blog 12: KV CPU Offloading"
    )
    parser.add_argument("--model",
                        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--gpu-blocks", type=int, default=64)
    parser.add_argument("--cpu-blocks", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--demo", action="store_true", help="Run demo")
    args = parser.parse_args()

    engine = OffloadingEngine(
        model_name=args.model,
        num_gpu_blocks=args.gpu_blocks,
        num_cpu_blocks=args.cpu_blocks,
        block_size=args.block_size,
    )

    if args.demo:
        run_demo(engine)
    else:
        print(f"\nServer: http://0.0.0.0:{args.port}")
        app.run(host="0.0.0.0", port=args.port, debug=False)


if __name__ == "__main__":
    main()
