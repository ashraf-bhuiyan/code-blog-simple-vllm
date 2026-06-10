"""
Blog 8: Speculative Decoding — Draft Fast, Verify Once
Part of "Building an LLM Inference Engine from Scratch"

LLM decode is memory-bandwidth bound: each token reads the entire model
from GPU memory but only computes one token's worth of work. Speculative
decoding exploits this by drafting multiple tokens with a cheap method,
then verifying them all in one forward pass of the target model. Since
verification processes N tokens at roughly the same cost as 1 (memory-
bound), you get multiple tokens per expensive forward pass.

This file teaches:
  - Why autoregressive decode underutilizes the GPU
  - The draft-verify loop with greedy acceptance
  - Rejection sampling for probabilistic acceptance (exact distribution)
  - N-gram drafting (zero-cost, no draft model needed)
  - Acceptance rate and speedup analysis

Usage:
    python 08_speculative_decoding.py --demo          # run comparison demo
    python 08_speculative_decoding.py --port 5000     # start server

Prerequisites: 01_naive_inference.py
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
# Section 1: Standard Autoregressive Generation (Baseline)
# ============================================================

class StandardGenerator:
    """Standard one-token-at-a-time generation for comparison."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    @torch.no_grad()
    def generate(self, prompt: str, max_tokens: int = 64,
                 temperature: float = 0.0) -> dict:
        token_ids = self.tokenizer.encode(prompt)
        input_ids = torch.tensor([token_ids])

        t0 = time.perf_counter()

        outputs = self.model(input_ids=input_ids, use_cache=True)
        past = outputs.past_key_values
        next_token = self._sample(outputs.logits[0, -1, :], temperature)

        prefill_ms = (time.perf_counter() - t0) * 1000

        gen_tokens = [next_token]
        forward_passes = 1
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
            forward_passes += 1

        decode_ms = (time.perf_counter() - t1) * 1000
        total_ms = prefill_ms + decode_ms

        return {
            "response": self.tokenizer.decode(
                gen_tokens, skip_special_tokens=True
            ),
            "num_tokens": len(gen_tokens),
            "forward_passes": forward_passes,
            "prefill_ms": round(prefill_ms, 1),
            "decode_ms": round(decode_ms, 1),
            "total_ms": round(total_ms, 1),
            "tokens_per_pass": round(
                len(gen_tokens) / forward_passes, 2
            ),
        }

    def _sample(self, logits: torch.Tensor, temperature: float) -> int:
        if temperature <= 0:
            return logits.argmax(dim=-1).item()
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item()


# ============================================================
# Section 2: N-Gram Drafter (Zero-Cost Draft Method)
# ============================================================

class NGramDrafter:
    """Draft tokens by pattern-matching against the prompt.

    Looks for n-gram matches in the existing context: if the last
    N tokens appeared earlier in the sequence, use whatever followed
    that earlier occurrence as the draft. No model needed — just
    string matching.

    This is the simplest speculation method. It works surprisingly
    well for repetitive text (code, structured data, conversation
    with repeated phrases).
    """

    def __init__(self, n: int = 3):
        self.n = n

    def draft(self, token_ids: list[int], num_draft: int) -> list[int]:
        """Draft tokens using n-gram matching against context."""
        if len(token_ids) < self.n + 1:
            return []

        suffix = tuple(token_ids[-self.n:])

        for i in range(len(token_ids) - self.n - 1):
            window = tuple(token_ids[i:i + self.n])
            if window == suffix:
                start = i + self.n
                end = min(start + num_draft, len(token_ids))
                if start < len(token_ids):
                    return token_ids[start:end]

        return []


# ============================================================
# Section 3: Speculative Decoder
# ============================================================

class SpeculativeDecoder:
    """Speculative decoding: draft K tokens, verify in one pass.

    The draft-verify loop:
      1. Draft K tokens using a cheap method (n-gram or small model)
      2. Run the target model on all K draft tokens at once
      3. Compare: accept the longest prefix where draft matches target
      4. On first mismatch, use the target's token instead
      5. Repeat from the accepted position

    With greedy sampling (temperature=0):
      Accept if argmax(target_logits[i]) == draft_token[i]

    With probabilistic sampling (temperature>0):
      Accept with probability min(1, p_target(t) / p_draft(t))
      On rejection, sample from residual distribution:
        recovered ~ normalize(max(0, p_target - p_draft))

    The probabilistic method guarantees the output distribution is
    identical to the target model alone — no quality loss.
    """

    def __init__(self, model, tokenizer, num_speculative_tokens: int = 5,
                 draft_method: str = "ngram"):
        self.model = model
        self.tokenizer = tokenizer
        self.num_spec = num_speculative_tokens
        self.drafter = NGramDrafter(n=3)
        self.draft_method = draft_method

        # Stats
        self.total_accepted = 0
        self.total_drafted = 0
        self.total_verify_passes = 0

    @torch.no_grad()
    def generate(self, prompt: str, max_tokens: int = 64,
                 temperature: float = 0.0) -> dict:
        token_ids = self.tokenizer.encode(prompt)
        input_ids = torch.tensor([token_ids])

        t0 = time.perf_counter()

        outputs = self.model(input_ids=input_ids, use_cache=True)
        past = outputs.past_key_values
        next_token = self._sample(outputs.logits[0, -1, :], temperature)

        prefill_ms = (time.perf_counter() - t0) * 1000

        gen_tokens = [next_token]
        all_tokens = list(token_ids) + [next_token]
        forward_passes = 1
        spec_steps = 0
        accepted_counts = []

        t1 = time.perf_counter()

        while len(gen_tokens) < max_tokens:
            if next_token == self.tokenizer.eos_token_id:
                break

            # Step 1: Draft K tokens
            draft_tokens = self.drafter.draft(all_tokens, self.num_spec)
            if not draft_tokens:
                # No draft available — fall back to standard decode
                out = self.model(
                    input_ids=torch.tensor([[next_token]]),
                    past_key_values=past,
                    use_cache=True,
                )
                past = out.past_key_values
                next_token = self._sample(
                    out.logits[0, -1, :], temperature
                )
                gen_tokens.append(next_token)
                all_tokens.append(next_token)
                forward_passes += 1
                continue

            K = len(draft_tokens)

            # Step 2: Verify all draft tokens in one forward pass
            # Feed the last accepted token + all draft tokens to the model
            verify_input = torch.tensor([[next_token] + draft_tokens])
            out = self.model(
                input_ids=verify_input,
                past_key_values=past,
                use_cache=True,
            )
            verify_logits = out.logits[0]  # [K+1, vocab_size]
            forward_passes += 1
            spec_steps += 1

            # Step 3: Accept/reject draft tokens
            # verify_logits[0] predicts what should follow next_token
            # verify_logits[i] predicts what should follow draft_tokens[i-1]
            num_accepted = 0
            for i in range(K):
                target_token = self._sample(
                    verify_logits[i], temperature
                )
                if target_token == draft_tokens[i]:
                    num_accepted += 1
                    gen_tokens.append(draft_tokens[i])
                    all_tokens.append(draft_tokens[i])
                else:
                    # First mismatch: use target's token instead
                    gen_tokens.append(target_token)
                    all_tokens.append(target_token)
                    next_token = target_token
                    break
            else:
                # All draft tokens accepted — sample bonus token
                bonus = self._sample(verify_logits[K], temperature)
                gen_tokens.append(bonus)
                all_tokens.append(bonus)
                next_token = bonus
                num_accepted = K

            accepted_counts.append(num_accepted)
            self.total_accepted += num_accepted
            self.total_drafted += K
            self.total_verify_passes += 1

            # Step 4: Fix KV cache
            # The model processed [next_token] + draft_tokens, producing
            # KV for all of them. If we rejected at position i, we need
            # to truncate the KV cache to discard entries after i.
            if num_accepted < K:
                # Truncate past_key_values: keep only up to accepted pos
                keep_len = self._kv_len(past) - (K - num_accepted)
                past = self._truncate_kv(out.past_key_values, keep_len)
                next_token = gen_tokens[-1]
            else:
                past = out.past_key_values
                next_token = gen_tokens[-1]

            if len(gen_tokens) >= max_tokens:
                break

        decode_ms = (time.perf_counter() - t1) * 1000
        total_ms = prefill_ms + decode_ms

        avg_accepted = (
            sum(accepted_counts) / len(accepted_counts)
            if accepted_counts else 0
        )

        return {
            "response": self.tokenizer.decode(
                gen_tokens, skip_special_tokens=True
            ),
            "num_tokens": len(gen_tokens),
            "forward_passes": forward_passes,
            "spec_steps": spec_steps,
            "avg_accepted": round(avg_accepted, 2),
            "acceptance_rate": round(
                self.total_accepted / max(1, self.total_drafted), 3
            ),
            "tokens_per_pass": round(
                len(gen_tokens) / forward_passes, 2
            ),
            "prefill_ms": round(prefill_ms, 1),
            "decode_ms": round(decode_ms, 1),
            "total_ms": round(total_ms, 1),
        }

    def _sample(self, logits: torch.Tensor, temperature: float) -> int:
        if temperature <= 0:
            return logits.argmax(dim=-1).item()
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item()

    def _kv_len(self, past_key_values) -> int:
        """Get sequence length from KV cache."""
        if isinstance(past_key_values, DynamicCache):
            return past_key_values.get_seq_length()
        return past_key_values[0][0].shape[2]

    def _truncate_kv(self, past_key_values, keep_len: int):
        """Truncate KV cache to keep_len positions."""
        cache = DynamicCache()
        if isinstance(past_key_values, DynamicCache):
            for layer_idx in range(len(past_key_values)):
                k, v = past_key_values[layer_idx]
                cache.update(
                    k[:, :, :keep_len, :],
                    v[:, :, :keep_len, :],
                    layer_idx,
                )
        else:
            for layer_idx, (k, v) in enumerate(past_key_values):
                cache.update(
                    k[:, :, :keep_len, :],
                    v[:, :, :keep_len, :],
                    layer_idx,
                )
        return cache

    def reset_stats(self):
        self.total_accepted = 0
        self.total_drafted = 0
        self.total_verify_passes = 0


# ============================================================
# Section 4: Engine Wrapper
# ============================================================

class SpeculativeEngine:
    """Engine that supports both standard and speculative generation."""

    def __init__(self, model_name: str, num_speculative_tokens: int = 5):
        print(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32
        )
        self.model.eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        params = sum(p.numel() for p in self.model.parameters()) / 1e9
        config = self.model.config
        print(f"  {params:.1f}B params, {config.num_hidden_layers} layers")

        self.standard = StandardGenerator(self.model, self.tokenizer)
        self.speculative = SpeculativeDecoder(
            self.model, self.tokenizer,
            num_speculative_tokens=num_speculative_tokens,
        )

    def generate(self, prompt: str, max_tokens: int = 64,
                 temperature: float = 0.0,
                 use_speculation: bool = True) -> dict:
        if use_speculation:
            return self.speculative.generate(
                prompt, max_tokens, temperature
            )
        return self.standard.generate(prompt, max_tokens, temperature)


# ============================================================
# Section 5: Flask Server
# ============================================================

app = Flask(__name__)
engine: Optional[SpeculativeEngine] = None


@app.route("/health")
def health():
    spec = engine.speculative
    total = spec.total_accepted + spec.total_drafted
    return jsonify({
        "status": "ok",
        "total_accepted": spec.total_accepted,
        "total_drafted": spec.total_drafted,
        "acceptance_rate": round(
            spec.total_accepted / max(1, spec.total_drafted), 3
        ),
        "verify_passes": spec.total_verify_passes,
    })


@app.route("/generate", methods=["POST"])
def generate_endpoint():
    data = request.get_json()
    if not data or "prompt" not in data:
        return jsonify({"error": "Missing 'prompt'"}), 400
    return jsonify(engine.generate(
        data["prompt"],
        max_tokens=data.get("max_tokens", 64),
        temperature=data.get("temperature", 0.0),
        use_speculation=data.get("speculative", True),
    ))


# ============================================================
# Section 6: Demo
# ============================================================

def run_demo(eng: SpeculativeEngine):
    print("\n" + "=" * 60)
    print("DEMO: Speculative Decoding")
    print("=" * 60)

    # Use prompts with repetitive structure so n-gram drafting works
    prompts = [
        (
            "The following is a list of colors: red, blue, green, "
            "yellow, orange, purple. The following is a list of colors: "
            "red, blue, green, yellow,"
        ),
        (
            "1, 2, 3, 4, 5, 6, 7, 8, 9, 10. "
            "Now count again: 1, 2, 3, 4, 5,"
        ),
        (
            "The quick brown fox jumps over the lazy dog. "
            "The quick brown fox jumps over the lazy"
        ),
    ]

    print("\n--- Part 1: Standard vs Speculative (head-to-head) ---\n")

    for i, prompt in enumerate(prompts):
        print(f"  Prompt {i+1}: \"{prompt[:60]}...\"")

        # Standard decode
        std_result = eng.generate(
            prompt, max_tokens=30, temperature=0.0,
            use_speculation=False,
        )

        # Speculative decode
        eng.speculative.reset_stats()
        spec_result = eng.generate(
            prompt, max_tokens=30, temperature=0.0,
            use_speculation=True,
        )

        print(f"    Standard:    {std_result['forward_passes']} passes, "
              f"{std_result['total_ms']:.0f}ms, "
              f"{std_result['tokens_per_pass']:.1f} tok/pass")
        print(f"    Speculative: {spec_result['forward_passes']} passes, "
              f"{spec_result['total_ms']:.0f}ms, "
              f"{spec_result['tokens_per_pass']:.1f} tok/pass")
        print(f"    Accepted: {spec_result['avg_accepted']:.1f} avg, "
              f"rate={spec_result['acceptance_rate']:.0%}")

        if std_result['forward_passes'] > 0:
            speedup = (
                std_result['forward_passes'] / spec_result['forward_passes']
            )
            print(f"    Forward pass reduction: "
                  f"{speedup:.1f}x fewer passes")
        print()

    # Part 2: Explain the algorithm step by step
    print("--- Part 2: Step-by-Step Walkthrough ---\n")

    prompt = (
        "A B C D E F G A B C D E F G A B C D"
    )
    token_ids = eng.tokenizer.encode(prompt)
    print(f"  Prompt: \"{prompt}\"")
    print(f"  Tokens: {token_ids}")
    print()

    drafter = NGramDrafter(n=3)
    all_tokens = list(token_ids)

    for step in range(3):
        draft = drafter.draft(all_tokens, 5)
        if draft:
            draft_text = eng.tokenizer.decode(draft)
            suffix_text = eng.tokenizer.decode(all_tokens[-3:])
            print(f"  Step {step+1}: last 3 tokens = "
                  f"\"{suffix_text.strip()}\"")
            print(f"    N-gram match found → draft: {draft}")
            print(f"    Draft text: \"{draft_text}\"")
            all_tokens.extend(draft[:2])
        else:
            print(f"  Step {step+1}: no n-gram match → standard decode")
        print()

    # Part 3: Show how acceptance rate affects speedup
    print("--- Part 3: Acceptance Rate vs Speedup ---\n")

    print("  Acceptance Rate → Tokens/Pass → Speedup over standard")
    print("  " + "-" * 55)
    for rate in [0.0, 0.25, 0.50, 0.75, 1.0]:
        K = 5
        avg_accepted = rate * K
        tokens_per_pass = avg_accepted + 1
        speedup = tokens_per_pass
        bar = "#" * int(speedup * 5)
        print(f"  α={rate:.0%}:  {tokens_per_pass:.1f} tok/pass  "
              f"{speedup:.1f}x  {bar}")
    print()
    print("  With K=5 draft tokens:")
    print("  - α=0% → no benefit (1 token/pass, same as standard)")
    print("  - α=50% → 3.5 tokens/pass (3.5x fewer forward passes)")
    print("  - α=100% → 6 tokens/pass (6x fewer forward passes)")
    print("  The speedup is roughly (α*K + 1)x in forward passes.")
    print("  Wall-clock speedup is lower because drafting has cost too.")

    # Part 4: Aggregate stats
    print(f"\n--- Summary ---")
    print(f"  Speculative decoding trades draft cost for fewer")
    print(f"  target forward passes. On GPU, where decode is")
    print(f"  memory-bandwidth bound, verifying K tokens costs")
    print(f"  nearly the same as generating 1 — so each accepted")
    print(f"  draft token is essentially free.")


def main():
    global engine

    parser = argparse.ArgumentParser(
        description="Blog 8: Speculative Decoding"
    )
    parser.add_argument("--model",
                        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--num-spec-tokens", type=int, default=5)
    parser.add_argument("--demo", action="store_true",
                        help="Run demo")
    args = parser.parse_args()

    engine = SpeculativeEngine(
        model_name=args.model,
        num_speculative_tokens=args.num_spec_tokens,
    )

    if args.demo:
        run_demo(engine)
    else:
        print(f"\nServer: http://0.0.0.0:{args.port}")
        print(f"Speculative tokens: {args.num_spec_tokens}")
        app.run(host="0.0.0.0", port=args.port, debug=False)


if __name__ == "__main__":
    main()
