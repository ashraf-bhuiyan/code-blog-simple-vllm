"""
Blog 3: Paged Attention — Managing KV Cache Like an OS Manages RAM
Part of "Building an LLM Inference Engine from Scratch"

Replaces Blog 1's contiguous KV cache with a block-based paged KV cache.
Instead of allocating one big tensor per sequence, we split the KV cache
into fixed-size blocks that are allocated on demand and freed when done —
exactly like how an OS manages RAM with virtual memory pages.

This file teaches:
  - Why contiguous KV cache wastes memory
  - How block-based allocation eliminates fragmentation
  - The block table: mapping logical positions to physical blocks
  - Scatter (write to blocks) and gather (read from blocks) operations

Usage:
    python 03_paged_attention.py --demo          # run a quick demo
    python 03_paged_attention.py --port 5000     # start HTTP server

Prerequisites: 01_naive_inference.py, 02_async_streaming.py
"""

import argparse
import math
import time
import uuid
from typing import Optional

import torch
from flask import Flask, jsonify, request
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


# ============================================================
# Section 1: Paged KV Cache
# ============================================================

class PagedKVCache:
    """Block-based KV cache manager.

    Pre-allocates a fixed pool of blocks. Each block holds `block_size`
    tokens worth of K and V tensors for all layers. Sequences get a
    "block table" mapping logical block indices to physical blocks.

    Physical layout:
        k_blocks: [num_blocks, num_layers, block_size, num_kv_heads, head_dim]
        v_blocks: [num_blocks, num_layers, block_size, num_kv_heads, head_dim]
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
        self.block_tables: dict[str, list[int]] = {}
        self.seq_lengths: dict[str, int] = {}

        total_mb = (2 * num_blocks * num_layers * block_size *
                    num_kv_heads * head_dim * 4) / (1024 * 1024)
        print(f"[PagedKVCache] {num_blocks} blocks x {block_size} tokens, "
              f"pool: {total_mb:.1f} MB")

    def allocate(self, seq_id: str, num_tokens: int) -> None:
        """Allocate blocks for `num_tokens` new tokens."""
        if seq_id not in self.block_tables:
            self.block_tables[seq_id] = []
            self.seq_lengths[seq_id] = 0

        current_len = self.seq_lengths[seq_id]
        new_len = current_len + num_tokens
        blocks_needed = math.ceil(new_len / self.block_size)
        blocks_have = len(self.block_tables[seq_id])
        blocks_to_alloc = blocks_needed - blocks_have

        if blocks_to_alloc > len(self.free_blocks):
            raise RuntimeError(
                f"Out of KV cache blocks! Need {blocks_to_alloc}, "
                f"have {len(self.free_blocks)} free."
            )

        for _ in range(blocks_to_alloc):
            self.block_tables[seq_id].append(self.free_blocks.pop())

        self.seq_lengths[seq_id] = new_len

    def update(self, seq_id: str, layer_idx: int,
               new_keys: torch.Tensor, new_values: torch.Tensor,
               start_pos: int) -> None:
        """Write K/V pairs into paged blocks at the correct positions.

        Each token position maps to:
            logical_block = position // block_size
            offset        = position % block_size
            physical_block = block_table[logical_block]
        """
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
        """Gather paged KV into a HuggingFace DynamicCache for model.forward().

        In real vLLM, the paged attention CUDA kernel reads blocks directly
        using the block table. On CPU we gather into contiguous tensors.
        """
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
        """Return all blocks for a sequence to the free pool."""
        if seq_id in self.block_tables:
            self.free_blocks.extend(self.block_tables[seq_id])
            del self.block_tables[seq_id]
            del self.seq_lengths[seq_id]

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)


# ============================================================
# Section 2: Engine with Paged KV Cache
# ============================================================

class PagedEngine:
    """Inference engine that uses paged KV cache instead of HuggingFace's
    built-in contiguous DynamicCache."""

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
        print(f"  {params:.1f}B params, {self.num_layers} layers, "
              f"{self.num_kv_heads} KV heads, head_dim={self.head_dim}")

        self.kv_cache = PagedKVCache(
            num_blocks=num_blocks,
            block_size=block_size,
            num_layers=self.num_layers,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
        )
        self.block_size = block_size

    def _sample(self, logits: torch.Tensor, temperature: float = 0.7) -> int:
        if temperature <= 0:
            return logits.argmax(dim=-1).item()
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item()

    @torch.no_grad()
    def prefill(self, prompt: str, seq_id: str,
                temperature: float = 0.7) -> tuple[int, int, float]:
        """Process the full prompt, fill paged KV cache, return first token.

        Returns: (first_token_id, prompt_length, prefill_time_ms)
        """
        t0 = time.perf_counter()
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt")
        prompt_len = input_ids.shape[1]

        self.kv_cache.allocate(seq_id, prompt_len)

        outputs = self.model(input_ids=input_ids, use_cache=True)

        # Scatter: copy KV from model output into paged blocks
        past_out = outputs.past_key_values
        for layer_idx in range(self.num_layers):
            k, v = past_out[layer_idx]
            k_sq = k.squeeze(0).permute(1, 0, 2)
            v_sq = v.squeeze(0).permute(1, 0, 2)
            self.kv_cache.update(seq_id, layer_idx, k_sq, v_sq, start_pos=0)

        next_token = self._sample(outputs.logits[0, -1, :], temperature)
        elapsed = (time.perf_counter() - t0) * 1000
        return next_token, prompt_len, elapsed

    @torch.no_grad()
    def decode_step(self, token_id: int, seq_id: str, position: int,
                    temperature: float = 0.7) -> tuple[int, float]:
        """Generate one token using paged KV cache.

        Returns: (next_token_id, step_time_ms)
        """
        t0 = time.perf_counter()

        self.kv_cache.allocate(seq_id, 1)

        # Gather: assemble contiguous KV from paged blocks
        past_cache = self.kv_cache.get_kv_for_model(seq_id, max_pos=position)

        outputs = self.model(
            input_ids=torch.tensor([[token_id]]),
            past_key_values=past_cache,
            use_cache=True,
        )

        # Scatter: write the new single-token KV into paged blocks
        past_out = outputs.past_key_values
        for layer_idx in range(self.num_layers):
            k_full, v_full = past_out[layer_idx]
            new_k = k_full[:, :, -1:, :].squeeze(0).permute(1, 0, 2)
            new_v = v_full[:, :, -1:, :].squeeze(0).permute(1, 0, 2)
            self.kv_cache.update(seq_id, layer_idx, new_k, new_v,
                                 start_pos=position)

        next_token = self._sample(outputs.logits[0, -1, :], temperature)
        elapsed = (time.perf_counter() - t0) * 1000
        return next_token, elapsed

    def generate(self, prompt: str, max_tokens: int = 128,
                 temperature: float = 0.7) -> dict:
        """Full generation: prefill + decode loop with paged KV cache."""
        seq_id = str(uuid.uuid4())

        next_token, prompt_len, prefill_ms = self.prefill(
            prompt, seq_id, temperature
        )

        tokens = [next_token]
        decode_times = []
        position = prompt_len

        for _ in range(max_tokens - 1):
            if next_token == self.tokenizer.eos_token_id:
                break
            next_token, step_ms = self.decode_step(
                next_token, seq_id, position, temperature
            )
            tokens.append(next_token)
            decode_times.append(step_ms)
            position += 1

        self.kv_cache.free(seq_id)

        total_decode = sum(decode_times)
        n_decode = len(decode_times)
        return {
            "response": self.tokenizer.decode(tokens, skip_special_tokens=True),
            "num_tokens": len(tokens),
            "prompt_tokens": prompt_len,
            "prefill_time_ms": round(prefill_ms, 1),
            "decode_time_ms": round(total_decode, 1),
            "avg_token_time_ms": round(
                total_decode / max(n_decode, 1), 1
            ),
            "blocks_used": math.ceil(position / self.block_size),
        }


# ============================================================
# Section 3: Flask HTTP Server
# ============================================================

app = Flask(__name__)
engine: Optional[PagedEngine] = None


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "free_blocks": engine.kv_cache.num_free_blocks,
        "total_blocks": engine.kv_cache.num_blocks,
    })


@app.route("/generate", methods=["POST"])
def generate_endpoint():
    data = request.get_json()
    if not data or "prompt" not in data:
        return jsonify({"error": "Missing 'prompt'"}), 400
    result = engine.generate(
        data["prompt"],
        max_tokens=data.get("max_tokens", 128),
        temperature=data.get("temperature", 0.7),
    )
    return jsonify(result)


# ============================================================
# Section 4: Demo & Entry Point
# ============================================================

def run_demo(eng: PagedEngine):
    """Demo showing paged KV cache allocation, generation, and freeing."""
    print("\n" + "=" * 60)
    print("DEMO: Paged Attention")
    print("=" * 60)

    # Show block allocation
    print(f"\nBlock pool: {eng.kv_cache.num_blocks} blocks "
          f"x {eng.block_size} tokens/block")
    print(f"Free blocks before: {eng.kv_cache.num_free_blocks}")

    # Generate with a short prompt
    print("\n--- Request 1: Short prompt ---")
    prompt1 = "The capital of France is"
    result1 = eng.generate(prompt1, max_tokens=30, temperature=0.0)
    print(f"Prompt: {prompt1!r}")
    print(f"Output: {result1['response']}")
    print(f"  Prefill: {result1['prefill_time_ms']:.0f}ms "
          f"({result1['prompt_tokens']} tokens)")
    print(f"  Decode:  {result1['decode_time_ms']:.0f}ms "
          f"({result1['num_tokens']} tokens, "
          f"{result1['avg_token_time_ms']:.0f}ms/tok)")
    print(f"  Blocks used: {result1['blocks_used']}")
    print(f"  Free blocks after: {eng.kv_cache.num_free_blocks}")

    # Generate with a longer prompt to show more block allocation
    print("\n--- Request 2: Longer prompt ---")
    prompt2 = ("Explain the difference between paged memory and "
               "contiguous memory allocation in operating systems. "
               "Give a simple analogy:")
    result2 = eng.generate(prompt2, max_tokens=40, temperature=0.0)
    print(f"Prompt: {prompt2[:60]}...")
    print(f"Output: {result2['response']}")
    print(f"  Prefill: {result2['prefill_time_ms']:.0f}ms "
          f"({result2['prompt_tokens']} tokens)")
    print(f"  Decode:  {result2['decode_time_ms']:.0f}ms "
          f"({result2['num_tokens']} tokens, "
          f"{result2['avg_token_time_ms']:.0f}ms/tok)")
    print(f"  Blocks used: {result2['blocks_used']}")
    print(f"  Free blocks after: {eng.kv_cache.num_free_blocks}")

    # Show block table visualization
    print("\n--- Block Table Visualization ---")
    seq_id = str(uuid.uuid4())
    eng.kv_cache.allocate(seq_id, 42)
    block_table = eng.kv_cache.block_tables[seq_id]
    print(f"  Sequence with 42 tokens (block_size={eng.block_size}):")
    print(f"  Logical blocks needed: {math.ceil(42 / eng.block_size)}")
    print(f"  Block table: {block_table}")
    print(f"  Token 0  -> block {block_table[0]}, offset 0")
    print(f"  Token {eng.block_size-1}  -> block {block_table[0]}, "
          f"offset {eng.block_size-1}")
    print(f"  Token {eng.block_size} -> block {block_table[1]}, offset 0")
    print(f"  Token 41 -> block {block_table[41 // eng.block_size]}, "
          f"offset {41 % eng.block_size}")
    eng.kv_cache.free(seq_id)
    print(f"  After free: {eng.kv_cache.num_free_blocks} blocks available")


def main():
    global engine

    parser = argparse.ArgumentParser(
        description="Blog 3: Paged Attention LLM Server"
    )
    parser.add_argument("--model",
                        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--num-blocks", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--demo", action="store_true",
                        help="Run demo instead of server")
    args = parser.parse_args()

    engine = PagedEngine(
        model_name=args.model,
        num_blocks=args.num_blocks,
        block_size=args.block_size,
    )

    if args.demo:
        run_demo(engine)
    else:
        print(f"\nServer: http://0.0.0.0:{args.port}")
        print(f"Free blocks: {engine.kv_cache.num_free_blocks}")
        print("\nTry:")
        print(f"  curl -X POST http://localhost:{args.port}/generate \\")
        print('    -H "Content-Type: application/json" \\')
        print("    -d '{\"prompt\": \"Hello\", \"max_tokens\": 20}'")
        app.run(host="0.0.0.0", port=args.port, debug=False)


if __name__ == "__main__":
    main()
