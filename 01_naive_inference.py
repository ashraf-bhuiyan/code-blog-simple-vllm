"""
Blog 1: The Simplest LLM Server
Part of "Building an LLM Inference Engine from Scratch"

The absolute minimum code to serve an LLM over HTTP. Loads a model,
runs autoregressive generation with KV caching, and returns text via
a Flask REST API.

This file teaches:
  - How autoregressive generation works (one token at a time)
  - What the KV cache is and why it matters
  - The difference between prefill (compute-bound) and decode (memory-bound)
  - Temperature-based sampling (greedy vs stochastic)

Usage:
    python 01_naive_inference.py --demo          # run a quick demo
    python 01_naive_inference.py --port 5000     # start HTTP server

Prerequisites: none (this is Blog 1)
"""

import argparse
import time
import torch
from flask import Flask, jsonify, request
from transformers import AutoModelForCausalLM, AutoTokenizer


# ============================================================
# Section 1: Inference Engine
# ============================================================

class Engine:
    """Loads a HuggingFace model and generates text autoregressively."""

    def __init__(self, model_name: str):
        print(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32
        )
        self.model.eval()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        config = self.model.config
        print(f"  Parameters: {sum(p.numel() for p in self.model.parameters()) / 1e9:.1f}B")
        print(f"  Layers: {config.num_hidden_layers}")
        print(f"  Hidden dim: {config.hidden_size}")
        print(f"  Vocab size: {config.vocab_size}")

    def _sample(self, logits: torch.Tensor, temperature: float = 0.7) -> int:
        """Pick one token from the logits distribution.

        temperature=0  -> greedy (always pick highest score)
        temperature>0  -> stochastic (sample from softmax distribution)
        """
        if temperature <= 0:
            return logits.argmax(dim=-1).item()
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item()

    @torch.no_grad()
    def generate(self, prompt: str, max_tokens: int = 128, temperature: float = 0.7) -> dict:
        """Run prefill + decode loop. Returns generated text and timing stats."""

        t0 = time.perf_counter()

        # Tokenize: "What is 2+2?" -> tensor([[1, 1724, 338, ...]])
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt")
        prompt_len = input_ids.shape[1]

        # ── PREFILL ─────────────────────────────────────────────
        # Feed ALL prompt tokens at once. The model computes attention
        # over the full prompt in one efficient matrix multiply.
        # This is compute-bound: the GPU/CPU is busy doing math.
        #
        # use_cache=True tells the model to save the Key and Value
        # tensors from each attention layer. These are the "memories"
        # that let future decode steps skip recomputing the prompt.
        out = self.model(input_ids=input_ids, use_cache=True)
        past = out.past_key_values

        # Sample the first output token from the last position's logits
        next_token = self._sample(out.logits[0, -1, :], temperature)
        prefill_ms = (time.perf_counter() - t0) * 1000

        tokens = [next_token]
        t1 = time.perf_counter()

        # ── DECODE ──────────────────────────────────────────────
        # Generate tokens one at a time. Each step:
        #   1. Feed ONLY the new token (not the whole history)
        #   2. Model reads the KV cache for all prior tokens
        #   3. Model outputs logits for the next token
        #   4. Sample and repeat
        #
        # This is memory-bound: the actual compute for 1 token is tiny,
        # but reading the full KV cache from memory is expensive.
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


# ============================================================
# Section 2: Flask HTTP Server
# ============================================================

app = Flask(__name__)
engine = None


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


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
# Section 3: Demo & Entry Point
# ============================================================

def run_demo(engine: Engine):
    """Quick self-contained demo showing prefill + decode."""
    prompts = [
        "What is 2+2?",
        "The capital of France is",
        "Explain gravity in one sentence:",
    ]
    print("\n" + "=" * 60)
    print("DEMO: Naive LLM Inference")
    print("=" * 60)

    for prompt in prompts:
        print(f"\nPrompt: {prompt!r}")
        result = engine.generate(prompt, max_tokens=50, temperature=0.0)
        print(f"Output: {result['response']}")
        print(f"  Prefill: {result['prefill_time_ms']:.0f}ms ({result['prompt_tokens']} tokens)")
        print(f"  Decode:  {result['decode_time_ms']:.0f}ms ({result['num_tokens']} tokens, "
              f"{result['avg_token_time_ms']:.0f}ms/tok)")


def main():
    global engine

    parser = argparse.ArgumentParser(description="Blog 1: Naive LLM Inference Server")
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--demo", action="store_true", help="Run demo instead of server")
    args = parser.parse_args()

    engine = Engine(args.model)

    if args.demo:
        run_demo(engine)
    else:
        print(f"\nServer starting on http://0.0.0.0:{args.port}")
        print("Try: curl -X POST http://localhost:5000/generate "
              '-H "Content-Type: application/json" '
              "-d '{\"prompt\": \"Hello\", \"max_tokens\": 20}'")
        app.run(host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
