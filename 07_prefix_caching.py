"""
Blog 7: Prefix Caching — Skip Recomputing Shared Prefixes
Part of "Building an LLM Inference Engine from Scratch"

When many requests share the same system prompt ("You are a helpful
assistant..."), each one re-prefills those same tokens. Prefix caching
hashes blocks of tokens and reuses cached KV blocks for matching prefixes,
skipping redundant computation entirely.

This file teaches:
  - Why shared prefixes waste compute
  - Hash-chained block matching
  - LRU eviction for cache management
  - Cache hit rates and speedup

Usage:
    python 07_prefix_caching.py --demo          # run a quick demo
    python 07_prefix_caching.py --port 5000     # start server

Prerequisites: 03_paged_attention.py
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
# Section 1: Prefix-Caching Block Allocator
# ============================================================

class PrefixCachingAllocator:
    """Block allocator with prefix caching via hash-based lookup.

    Each block of tokens gets a hash computed from:
      - The hash of the previous block (chained hashing)
      - The token IDs in the current block

    When a new request arrives, we hash its prompt blocks and check
    if matching blocks already exist in the cache. Cache hits skip
    both allocation and KV computation.

    Eviction: LRU — least recently used cached blocks are freed first
    when we run out of free blocks.
    """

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

        # hash → physical block index (for prefix cache lookup)
        self.hash_to_block: OrderedDict[str, int] = OrderedDict()

        # block → reference count (how many sequences use this block)
        self.block_ref_count: dict[int, int] = {}

        # Per-sequence state
        self.block_tables: dict[str, list[int]] = {}
        self.seq_lengths: dict[str, int] = {}
        self.seq_block_hashes: dict[str, list[str]] = {}

        # Stats
        self.cache_hits = 0
        self.cache_misses = 0

    def _hash_block(self, parent_hash: Optional[str],
                    token_ids: tuple[int, ...]) -> str:
        """Compute a chained hash for a block of tokens."""
        data = f"{parent_hash}:{token_ids}"
        return hashlib.sha256(data.encode()).hexdigest()[:16]

    def compute_block_hashes(self, token_ids: list[int]) -> list[str]:
        """Compute hash chain for a sequence of tokens."""
        hashes = []
        parent_hash = None
        for i in range(0, len(token_ids), self.block_size):
            block_tokens = tuple(token_ids[i:i + self.block_size])
            if len(block_tokens) < self.block_size:
                break
            h = self._hash_block(parent_hash, block_tokens)
            hashes.append(h)
            parent_hash = h
        return hashes

    def allocate_with_prefix(self, seq_id: str,
                             token_ids: list[int]) -> tuple[int, int]:
        """Allocate blocks for a sequence, reusing cached prefix blocks.

        Returns: (num_cached_tokens, num_new_tokens)
        """
        self.block_tables[seq_id] = []
        self.seq_lengths[seq_id] = len(token_ids)

        block_hashes = self.compute_block_hashes(token_ids)
        self.seq_block_hashes[seq_id] = block_hashes

        cached_blocks = 0
        for h in block_hashes:
            if h in self.hash_to_block:
                phys = self.hash_to_block[h]
                self.hash_to_block.move_to_end(h)
                self.block_tables[seq_id].append(phys)
                self.block_ref_count[phys] = \
                    self.block_ref_count.get(phys, 0) + 1
                cached_blocks += 1
                self.cache_hits += 1
            else:
                break

        cached_tokens = cached_blocks * self.block_size
        remaining_tokens = len(token_ids) - cached_tokens
        new_blocks_needed = math.ceil(remaining_tokens / self.block_size)

        while new_blocks_needed > len(self.free_blocks):
            if not self._evict_one():
                raise RuntimeError("Out of KV cache blocks!")

        for _ in range(new_blocks_needed):
            phys = self.free_blocks.pop()
            self.block_tables[seq_id].append(phys)
            self.block_ref_count[phys] = 1
            self.cache_misses += 1

        return cached_tokens, remaining_tokens

    def register_computed_blocks(self, seq_id: str) -> None:
        """After computing KV for new blocks, register them in the cache."""
        hashes = self.seq_block_hashes.get(seq_id, [])
        block_table = self.block_tables[seq_id]

        for i, h in enumerate(hashes):
            if i < len(block_table) and h not in self.hash_to_block:
                self.hash_to_block[h] = block_table[i]

    def allocate_decode(self, seq_id: str, num_tokens: int) -> bool:
        """Allocate blocks for decode tokens (no caching for partial blocks)."""
        current_len = self.seq_lengths[seq_id]
        new_len = current_len + num_tokens
        blocks_needed = math.ceil(new_len / self.block_size)
        blocks_have = len(self.block_tables[seq_id])
        blocks_to_alloc = blocks_needed - blocks_have

        if blocks_to_alloc <= 0:
            self.seq_lengths[seq_id] = new_len
            return True

        while blocks_to_alloc > len(self.free_blocks):
            if not self._evict_one():
                return False

        for _ in range(blocks_to_alloc):
            phys = self.free_blocks.pop()
            self.block_tables[seq_id].append(phys)
            self.block_ref_count[phys] = 1

        self.seq_lengths[seq_id] = new_len
        return True

    def _evict_one(self) -> bool:
        """Evict the least recently used cached block."""
        for h, phys in list(self.hash_to_block.items()):
            ref = self.block_ref_count.get(phys, 0)
            if ref <= 0:
                del self.hash_to_block[h]
                self.block_ref_count.pop(phys, None)
                self.free_blocks.append(phys)
                return True
        return False

    def free(self, seq_id: str) -> None:
        """Decrement ref counts; blocks with ref=0 stay cached for reuse."""
        if seq_id in self.block_tables:
            for phys in self.block_tables[seq_id]:
                if phys in self.block_ref_count:
                    self.block_ref_count[phys] -= 1
            del self.block_tables[seq_id]
            del self.seq_lengths[seq_id]
            self.seq_block_hashes.pop(seq_id, None)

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

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    @property
    def num_cached_blocks(self) -> int:
        return len(self.hash_to_block)

    @property
    def hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return self.cache_hits / total if total > 0 else 0.0


# ============================================================
# Section 2: Engine with Prefix Caching
# ============================================================

class PrefixCachingEngine:
    """Inference engine that caches and reuses prefix KV blocks."""

    def __init__(self, model_name: str, num_blocks: int = 256,
                 block_size: int = 16):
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

        self.cache = PrefixCachingAllocator(
            num_blocks=num_blocks, block_size=block_size,
            num_layers=self.num_layers, num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
        )
        self.block_size = block_size

    def _sample(self, logits: torch.Tensor, temperature: float) -> int:
        if temperature <= 0:
            return logits.argmax(dim=-1).item()
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item()

    @torch.no_grad()
    def generate(self, prompt: str, max_tokens: int = 128,
                 temperature: float = 0.7) -> dict:
        seq_id = str(uuid.uuid4())
        token_ids = self.tokenizer.encode(prompt)
        prompt_len = len(token_ids)

        t0 = time.perf_counter()

        # Allocate with prefix cache lookup
        cached_tokens, new_tokens = self.cache.allocate_with_prefix(
            seq_id, token_ids
        )

        # Prefill: only compute KV for tokens not in cache
        if cached_tokens > 0 and new_tokens > 0:
            past_cache = self.cache.get_kv_for_model(
                seq_id, max_pos=cached_tokens
            )
            new_ids = torch.tensor([token_ids[cached_tokens:]])
            outputs = self.model(
                input_ids=new_ids,
                past_key_values=past_cache,
                use_cache=True,
            )
            past_out = outputs.past_key_values
            for layer_idx in range(self.num_layers):
                k, v = past_out[layer_idx]
                k_new = k[:, :, cached_tokens:, :].squeeze(0).permute(1, 0, 2)
                v_new = v[:, :, cached_tokens:, :].squeeze(0).permute(1, 0, 2)
                self.cache.update(
                    seq_id, layer_idx, k_new, v_new,
                    start_pos=cached_tokens,
                )
        elif cached_tokens == 0:
            input_ids = torch.tensor([token_ids])
            outputs = self.model(input_ids=input_ids, use_cache=True)
            past_out = outputs.past_key_values
            for layer_idx in range(self.num_layers):
                k, v = past_out[layer_idx]
                k_sq = k.squeeze(0).permute(1, 0, 2)
                v_sq = v.squeeze(0).permute(1, 0, 2)
                self.cache.update(
                    seq_id, layer_idx, k_sq, v_sq, start_pos=0,
                )
        else:
            past_cache = self.cache.get_kv_for_model(seq_id)
            outputs = self.model(
                input_ids=torch.tensor([token_ids[-1:]]),
                past_key_values=self.cache.get_kv_for_model(
                    seq_id, max_pos=prompt_len - 1
                ),
                use_cache=True,
            )
            past_out = outputs.past_key_values
            for layer_idx in range(self.num_layers):
                k, v = past_out[layer_idx]
                k_new = k[:, :, -1:, :].squeeze(0).permute(1, 0, 2)
                v_new = v[:, :, -1:, :].squeeze(0).permute(1, 0, 2)
                self.cache.update(
                    seq_id, layer_idx, k_new, v_new,
                    start_pos=prompt_len - 1,
                )

        self.cache.register_computed_blocks(seq_id)

        next_token = self._sample(outputs.logits[0, -1, :], temperature)
        prefill_ms = (time.perf_counter() - t0) * 1000

        # Decode loop
        gen_tokens = [next_token]
        t1 = time.perf_counter()
        position = prompt_len

        for _ in range(max_tokens - 1):
            if next_token == self.tokenizer.eos_token_id:
                break
            self.cache.allocate_decode(seq_id, 1)
            past_cache = self.cache.get_kv_for_model(
                seq_id, max_pos=position
            )
            out = self.model(
                input_ids=torch.tensor([[next_token]]),
                past_key_values=past_cache,
                use_cache=True,
            )
            past_out = out.past_key_values
            for layer_idx in range(self.num_layers):
                k_full, v_full = past_out[layer_idx]
                self.cache.update(
                    seq_id, layer_idx,
                    k_full[:, :, -1:, :].squeeze(0).permute(1, 0, 2),
                    v_full[:, :, -1:, :].squeeze(0).permute(1, 0, 2),
                    start_pos=position,
                )
            next_token = self._sample(out.logits[0, -1, :], temperature)
            gen_tokens.append(next_token)
            position += 1

        decode_ms = (time.perf_counter() - t1) * 1000

        self.cache.free(seq_id)

        return {
            "response": self.tokenizer.decode(
                gen_tokens, skip_special_tokens=True
            ),
            "num_tokens": len(gen_tokens),
            "prompt_tokens": prompt_len,
            "cached_tokens": cached_tokens,
            "new_prefill_tokens": new_tokens,
            "prefill_time_ms": round(prefill_ms, 1),
            "decode_time_ms": round(decode_ms, 1),
            "cache_hit_rate": round(self.cache.hit_rate, 3),
        }


# ============================================================
# Section 3: Flask Server
# ============================================================

app = Flask(__name__)
engine: Optional[PrefixCachingEngine] = None


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "free_blocks": engine.cache.num_free_blocks,
        "cached_blocks": engine.cache.num_cached_blocks,
        "hit_rate": round(engine.cache.hit_rate, 3),
    })


@app.route("/generate", methods=["POST"])
def generate_endpoint():
    data = request.get_json()
    if not data or "prompt" not in data:
        return jsonify({"error": "Missing 'prompt'"}), 400
    return jsonify(engine.generate(
        data["prompt"],
        max_tokens=data.get("max_tokens", 128),
        temperature=data.get("temperature", 0.7),
    ))


# ============================================================
# Section 4: Demo
# ============================================================

def run_demo(eng: PrefixCachingEngine):
    print("\n" + "=" * 60)
    print("DEMO: Prefix Caching")
    print("=" * 60)

    system_prompt = (
        "You are a helpful AI assistant. You provide clear, "
        "concise, and accurate answers to questions. "
    )
    sys_tokens = len(eng.tokenizer.encode(system_prompt))
    print(f"\nSystem prompt: {sys_tokens} tokens "
          f"({math.ceil(sys_tokens / eng.block_size)} blocks)")

    questions = [
        "What is the capital of France?",
        "Explain gravity in one sentence.",
        "What is 2+2?",
        "Name three colors.",
        "What is Python?",
    ]

    print(f"Running {len(questions)} requests with shared system prompt...\n")

    for i, q in enumerate(questions):
        prompt = system_prompt + q
        result = eng.generate(prompt, max_tokens=20, temperature=0.0)

        prefix_tag = "MISS" if result["cached_tokens"] == 0 else "HIT"
        print(f"  Request {i+1} [{prefix_tag}]: {q}")
        print(f"    Cached: {result['cached_tokens']} tokens, "
              f"New: {result['new_prefill_tokens']} tokens")
        print(f"    Prefill: {result['prefill_time_ms']:.0f}ms, "
              f"Output: {result['response'][:50]}")
        print(f"    Hit rate: {result['cache_hit_rate']:.0%}")

    print(f"\n--- Summary ---")
    print(f"  Total cache hits: {eng.cache.cache_hits}")
    print(f"  Total cache misses: {eng.cache.cache_misses}")
    print(f"  Overall hit rate: {eng.cache.hit_rate:.0%}")
    print(f"  Cached blocks: {eng.cache.num_cached_blocks}")

    print(f"\n  The first request is always a MISS (cold cache).")
    print(f"  Subsequent requests with the same system prompt hit the")
    print(f"  cache for the shared prefix, skipping ~{sys_tokens} tokens")
    print(f"  of prefill computation.")


def main():
    global engine

    parser = argparse.ArgumentParser(
        description="Blog 7: Prefix Caching Server"
    )
    parser.add_argument("--model",
                        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--num-blocks", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--demo", action="store_true",
                        help="Run demo")
    args = parser.parse_args()

    engine = PrefixCachingEngine(
        model_name=args.model,
        num_blocks=args.num_blocks,
        block_size=args.block_size,
    )

    if args.demo:
        run_demo(engine)
    else:
        print(f"\nServer: http://0.0.0.0:{args.port}")
        print(f"Try requests with shared system prompts to see cache hits!")
        app.run(host="0.0.0.0", port=args.port, debug=False)


if __name__ == "__main__":
    main()
