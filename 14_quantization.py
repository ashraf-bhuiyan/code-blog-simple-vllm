"""
Blog 14: Quantization — Serving Models in Lower Precision
Part of "Building an LLM Inference Engine from Scratch"

Quantization reduces model memory by representing weights in fewer
bits: FP16 (2 bytes) → INT8 (1 byte) → INT4 (0.5 bytes). A 70B
model goes from 140GB (FP16) to 35GB (INT4) — fitting on a single
80GB GPU instead of two.

This file teaches:
  - How quantization works (scale + zero_point → integer)
  - Per-tensor vs per-channel quantization
  - Weight-only quantization with dequantize-on-the-fly
  - INT8 and INT4 quantization from scratch
  - Memory savings and accuracy tradeoffs

Usage:
    python 14_quantization.py --demo
    python 14_quantization.py --port 5000

Prerequisites: 01_naive_inference.py
"""

import argparse
import math
import time
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, jsonify, request as flask_request
from transformers import AutoModelForCausalLM, AutoTokenizer


# ============================================================
# Section 1: Quantization Primitives
# ============================================================

def quantize_per_tensor_int8(weight: torch.Tensor):
    """Quantize a FP16/FP32 weight tensor to INT8.

    Symmetric quantization:
      scale = max(|W|) / 127
      W_int8 = round(W / scale)
      W_approx = W_int8 * scale

    Returns (quantized_weight, scale).
    """
    w_max = weight.abs().max()
    scale = w_max / 127.0
    if scale == 0:
        scale = torch.tensor(1.0, dtype=weight.dtype)
    w_int8 = torch.clamp(torch.round(weight / scale), -128, 127).to(torch.int8)
    return w_int8, scale


def quantize_per_channel_int8(weight: torch.Tensor):
    """Quantize per output channel (row) for better accuracy.

    Each row of the weight matrix gets its own scale factor.
    This captures different magnitude distributions across neurons.

    weight: [out_features, in_features]
    Returns (quantized_weight, scales) where scales: [out_features].
    """
    w_max = weight.abs().amax(dim=1)
    scales = w_max / 127.0
    scales = scales.clamp(min=1e-10)
    w_scaled = weight / scales.unsqueeze(1)
    w_int8 = torch.clamp(torch.round(w_scaled), -128, 127).to(torch.int8)
    return w_int8, scales


def dequantize_int8(w_int8: torch.Tensor, scale) -> torch.Tensor:
    """Dequantize INT8 back to float."""
    if isinstance(scale, torch.Tensor) and scale.dim() > 0:
        return w_int8.float() * scale.unsqueeze(1)
    return w_int8.float() * scale


def quantize_per_channel_int4(weight: torch.Tensor):
    """Quantize to INT4 (4-bit signed: -8 to 7).

    INT4 has only 16 levels but saves 4x memory vs FP16.
    We store two INT4 values packed into one INT8 byte.

    weight: [out_features, in_features]
    Returns (packed_weight, scales, shape).
    """
    out_features, in_features = weight.shape
    w_max = weight.abs().amax(dim=1)
    scales = w_max / 7.0
    scales = scales.clamp(min=1e-10)
    w_scaled = weight / scales.unsqueeze(1)
    w_int4 = torch.clamp(torch.round(w_scaled), -8, 7).to(torch.int8)

    # Pack two INT4 values into one INT8 byte
    # Pad in_features to even if needed
    if in_features % 2 != 0:
        w_int4 = F.pad(w_int4, (0, 1))
        in_features += 1

    # Pack: high nibble = even columns, low nibble = odd columns
    even = (w_int4[:, 0::2] & 0x0F).to(torch.uint8)
    odd = (w_int4[:, 1::2] & 0x0F).to(torch.uint8)
    packed = (even << 4) | odd

    return packed, scales, weight.shape


def dequantize_int4(packed: torch.Tensor, scales: torch.Tensor,
                    orig_shape: tuple) -> torch.Tensor:
    """Unpack INT4 from packed INT8 and dequantize."""
    out_features, in_features = orig_shape

    # Unpack
    high = ((packed >> 4) & 0x0F).to(torch.int8)
    low = (packed & 0x0F).to(torch.int8)

    # Sign-extend from 4 bits
    high = torch.where(high > 7, high.to(torch.int16) - 16, high.to(torch.int16)).to(torch.float32)
    low = torch.where(low > 7, low.to(torch.int16) - 16, low.to(torch.int16)).to(torch.float32)

    # Interleave back
    unpacked = torch.zeros(out_features, high.shape[1] * 2,
                           device=packed.device)
    unpacked[:, 0::2] = high
    unpacked[:, 1::2] = low

    # Trim padding
    unpacked = unpacked[:, :in_features]

    return unpacked * scales.unsqueeze(1)


# ============================================================
# Section 2: Quantized Linear Layers
# ============================================================

class QuantizedLinearINT8(nn.Module):
    """Linear layer with INT8 weights, dequantized on-the-fly.

    Weights are stored as INT8 (1 byte each) instead of FP16 (2 bytes).
    During forward pass: dequantize weights → matmul with FP16 input.

    Memory: 50% of FP16.
    Compute: same FLOPs (dequantize is cheap).
    """

    def __init__(self, in_features: int, out_features: int,
                 bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer('weight_int8',
                             torch.zeros(out_features, in_features,
                                         dtype=torch.int8))
        self.register_buffer('scales',
                             torch.zeros(out_features, dtype=torch.float32))
        if bias:
            self.register_buffer('bias',
                                 torch.zeros(out_features, dtype=torch.float32))
        else:
            self.bias = None

    @classmethod
    def from_float(cls, linear: nn.Linear):
        """Convert a regular Linear layer to INT8."""
        q = cls(linear.in_features, linear.out_features,
                bias=linear.bias is not None)
        w_int8, scales = quantize_per_channel_int8(linear.weight.data)
        q.weight_int8.copy_(w_int8)
        q.scales.copy_(scales)
        if linear.bias is not None:
            q.bias.copy_(linear.bias.data.float())
        return q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_float = dequantize_int8(self.weight_int8, self.scales).to(x.dtype)
        out = F.linear(x, w_float)
        if self.bias is not None:
            out = out + self.bias.to(x.dtype)
        return out

    def memory_bytes(self):
        """Actual memory used by this layer."""
        w_bytes = self.weight_int8.nelement() * 1  # INT8 = 1 byte
        s_bytes = self.scales.nelement() * 4  # FP32 scale
        b_bytes = (self.bias.nelement() * 4) if self.bias is not None else 0
        return w_bytes + s_bytes + b_bytes


class QuantizedLinearINT4(nn.Module):
    """Linear layer with INT4 weights (packed into INT8).

    Two weights per byte. Memory: 25% of FP16.
    Dequantize on-the-fly during forward pass.
    """

    def __init__(self, in_features: int, out_features: int,
                 bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        packed_cols = math.ceil(in_features / 2)
        self.register_buffer('weight_packed',
                             torch.zeros(out_features, packed_cols,
                                         dtype=torch.uint8))
        self.register_buffer('scales',
                             torch.zeros(out_features, dtype=torch.float32))
        self.orig_shape = (out_features, in_features)
        if bias:
            self.register_buffer('bias',
                                 torch.zeros(out_features, dtype=torch.float32))
        else:
            self.bias = None

    @classmethod
    def from_float(cls, linear: nn.Linear):
        """Convert a regular Linear layer to INT4."""
        q = cls(linear.in_features, linear.out_features,
                bias=linear.bias is not None)
        packed, scales, shape = quantize_per_channel_int4(
            linear.weight.data
        )
        q.weight_packed.copy_(packed)
        q.scales.copy_(scales)
        q.orig_shape = shape
        if linear.bias is not None:
            q.bias.copy_(linear.bias.data.float())
        return q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_float = dequantize_int4(
            self.weight_packed, self.scales, self.orig_shape
        ).to(x.dtype)
        out = F.linear(x, w_float)
        if self.bias is not None:
            out = out + self.bias.to(x.dtype)
        return out

    def memory_bytes(self):
        w_bytes = self.weight_packed.nelement() * 1  # packed INT4 in uint8
        s_bytes = self.scales.nelement() * 4
        b_bytes = (self.bias.nelement() * 4) if self.bias is not None else 0
        return w_bytes + s_bytes + b_bytes


# ============================================================
# Section 3: Model Quantization
# ============================================================

def quantize_model(model: nn.Module, bits: int = 8) -> nn.Module:
    """Replace all nn.Linear layers with quantized versions.

    bits: 8 for INT8, 4 for INT4.
    """
    QuantizedClass = QuantizedLinearINT8 if bits == 8 else QuantizedLinearINT4

    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            if isinstance(child, nn.Linear):
                quantized = QuantizedClass.from_float(child)
                setattr(module, child_name, quantized)

    return model


def model_memory_mb(model: nn.Module) -> float:
    """Estimate model memory in MB."""
    total = 0
    for param in model.parameters():
        total += param.nelement() * param.element_size()
    for buf in model.buffers():
        total += buf.nelement() * buf.element_size()
    return total / (1024 * 1024)


def count_linear_memory(model: nn.Module) -> dict:
    """Count memory in Linear layers specifically."""
    fp_bytes = 0
    q_bytes = 0
    for module in model.modules():
        if isinstance(module, nn.Linear):
            fp_bytes += (module.weight.nelement() *
                         module.weight.element_size())
            if module.bias is not None:
                fp_bytes += (module.bias.nelement() *
                             module.bias.element_size())
        elif isinstance(module, (QuantizedLinearINT8, QuantizedLinearINT4)):
            q_bytes += module.memory_bytes()
    return {"fp_bytes": fp_bytes, "quantized_bytes": q_bytes}


# ============================================================
# Section 4: Quantized Engine
# ============================================================

class QuantizedEngine:
    """Inference engine that can run at FP32, INT8, or INT4."""

    def __init__(self, model_name: str, bits: Optional[int] = None):
        """
        bits: None for FP32, 8 for INT8, 4 for INT4.
        """
        self.bits = bits
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32
        )
        self.model.eval()

        self.fp32_memory = model_memory_mb(self.model)

        if bits is not None:
            quantize_model(self.model, bits=bits)

        self.quantized_memory = model_memory_mb(self.model)

    @torch.no_grad()
    def generate(self, prompt: str, max_tokens: int = 64,
                 temperature: float = 0.0) -> dict:
        token_ids = self.tokenizer.encode(prompt)
        input_ids = torch.tensor([token_ids])

        t0 = time.perf_counter()
        outputs = self.model(input_ids=input_ids, use_cache=True)
        past = outputs.past_key_values
        prefill_ms = (time.perf_counter() - t0) * 1000

        next_token = self._sample(outputs.logits[0, -1, :], temperature)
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
        total_ms = prefill_ms + decode_ms

        return {
            "response": response,
            "prompt_tokens": len(token_ids),
            "gen_tokens": len(gen_tokens),
            "prefill_ms": round(prefill_ms, 1),
            "decode_ms": round(decode_ms, 1),
            "total_ms": round(total_ms, 1),
            "tokens_per_sec": round(len(gen_tokens) / (total_ms / 1000), 1)
                              if total_ms > 0 else 0,
        }

    def _sample(self, logits, temperature):
        if temperature <= 0:
            return logits.argmax(dim=-1).item()
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item()


# ============================================================
# Section 5: Flask Server
# ============================================================

app = Flask(__name__)
engine: Optional[QuantizedEngine] = None


@app.route("/health")
def health():
    bits_str = f"INT{engine.bits}" if engine.bits else "FP32"
    return jsonify({
        "status": "ok",
        "precision": bits_str,
        "memory_mb": round(engine.quantized_memory, 1),
    })


@app.route("/generate", methods=["POST"])
def generate_endpoint():
    data = flask_request.get_json()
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
    print("DEMO: Quantization (FP32 → INT8 → INT4)")
    print("=" * 60)

    # ---- Part 1: Quantization basics ----
    print(f"\n--- Part 1: How Quantization Works ---\n")

    w = torch.tensor([0.0723, -0.1541, 0.2890, -0.0312,
                       0.4156, -0.3678, 0.1234, -0.0891])
    print(f"  Original FP32 weights (8 values):")
    print(f"    {[f'{v:.4f}' for v in w.tolist()]}")
    print(f"    Memory: {w.nelement() * 4} bytes (4 bytes each)")

    # INT8
    w_int8, scale8 = quantize_per_tensor_int8(w)
    w_deq8 = dequantize_int8(w_int8, scale8)
    err8 = (w - w_deq8).abs().max().item()
    print(f"\n  INT8 quantized (scale={scale8.item():.6f}):")
    print(f"    {w_int8.tolist()}")
    print(f"    Dequantized: {[f'{v:.4f}' for v in w_deq8.tolist()]}")
    print(f"    Max error: {err8:.6f}")
    print(f"    Memory: {w_int8.nelement()} bytes + 4 bytes (scale) "
          f"= {w_int8.nelement() + 4} bytes")

    # INT4
    w_2d = w.unsqueeze(0)
    packed, scales4, shape = quantize_per_channel_int4(w_2d)
    w_deq4 = dequantize_int4(packed, scales4, shape)
    err4 = (w_2d - w_deq4).abs().max().item()
    print(f"\n  INT4 quantized (scale={scales4[0].item():.6f}):")
    print(f"    Packed: {packed[0].tolist()} ({packed.nelement()} bytes)")
    print(f"    Dequantized: "
          f"{[f'{v:.4f}' for v in w_deq4[0].tolist()]}")
    print(f"    Max error: {err4:.6f}")
    print(f"    Memory: {packed.nelement()} bytes + 4 bytes (scale) "
          f"= {packed.nelement() + 4} bytes")

    # ---- Part 2: Quantization formats ----
    print(f"\n--- Part 2: Number Format Comparison ---\n")
    print(f"  ┌────────┬──────┬───────────────┬──────────────────┐")
    print(f"  │ Format │ Bits │ Memory (70B)  │ Values per byte  │")
    print(f"  ├────────┼──────┼───────────────┼──────────────────┤")
    print(f"  │ FP32   │  32  │  280 GB       │ 0.25             │")
    print(f"  │ FP16   │  16  │  140 GB       │ 0.5              │")
    print(f"  │ BF16   │  16  │  140 GB       │ 0.5              │")
    print(f"  │ FP8    │   8  │   70 GB       │ 1                │")
    print(f"  │ INT8   │   8  │   70 GB       │ 1                │")
    print(f"  │ INT4   │   4  │   35 GB       │ 2                │")
    print(f"  │ FP4    │   4  │   35 GB       │ 2                │")
    print(f"  └────────┴──────┴───────────────┴──────────────────┘")
    print(f"")
    print(f"  70B params × 2 bytes (FP16) = 140 GB → needs 2× H100")
    print(f"  70B params × 0.5 bytes (INT4) = 35 GB → fits 1× H100!")

    # ---- Part 3: Quantize a real model ----
    print(f"\n--- Part 3: Quantizing a Real Model ---\n")

    print(f"  Loading {model_name} (FP32)...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_fp32 = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float32
    )
    model_fp32.eval()
    fp32_mb = model_memory_mb(model_fp32)
    print(f"  FP32 model memory: {fp32_mb:.1f} MB")

    # Count linear layers
    linear_count = sum(1 for m in model_fp32.modules()
                       if isinstance(m, nn.Linear))
    linear_params = sum(m.weight.nelement()
                        for m in model_fp32.modules()
                        if isinstance(m, nn.Linear))
    print(f"  Linear layers: {linear_count}")
    print(f"  Linear parameters: {linear_params:,} "
          f"({linear_params * 4 / 1e6:.1f} MB in FP32)")

    # Generate reference output
    prompt = "The capital of France is"
    input_ids = tokenizer.encode(prompt, return_tensors="pt")

    with torch.no_grad():
        ref_out = model_fp32(input_ids=input_ids)
        ref_logits = ref_out.logits[0, -1, :]
        ref_token = ref_logits.argmax().item()
        ref_probs = torch.softmax(ref_logits, dim=-1)
        ref_top5 = torch.topk(ref_probs, 5)

    print(f"\n  FP32 predictions for \"{prompt}\":")
    for i in range(5):
        tok = tokenizer.decode([ref_top5.indices[i].item()])
        prob = ref_top5.values[i].item()
        print(f"    {i+1}. \"{tok}\" ({prob:.4f})")

    # INT8
    import copy
    model_int8 = copy.deepcopy(model_fp32)
    quantize_model(model_int8, bits=8)
    int8_mb = model_memory_mb(model_int8)

    with torch.no_grad():
        int8_out = model_int8(input_ids=input_ids)
        int8_logits = int8_out.logits[0, -1, :]
        int8_probs = torch.softmax(int8_logits, dim=-1)
        int8_top5 = torch.topk(int8_probs, 5)
        int8_kl = F.kl_div(
            torch.log_softmax(int8_logits, dim=-1),
            ref_probs,
            reduction='sum',
        ).item()

    print(f"\n  INT8 model memory: {int8_mb:.1f} MB "
          f"({int8_mb/fp32_mb*100:.0f}% of FP32)")
    print(f"  INT8 predictions:")
    for i in range(5):
        tok = tokenizer.decode([int8_top5.indices[i].item()])
        prob = int8_top5.values[i].item()
        print(f"    {i+1}. \"{tok}\" ({prob:.4f})")
    print(f"  KL divergence from FP32: {int8_kl:.6f}")

    # INT4
    model_int4 = copy.deepcopy(model_fp32)
    quantize_model(model_int4, bits=4)
    int4_mb = model_memory_mb(model_int4)

    with torch.no_grad():
        int4_out = model_int4(input_ids=input_ids)
        int4_logits = int4_out.logits[0, -1, :]
        int4_probs = torch.softmax(int4_logits, dim=-1)
        int4_top5 = torch.topk(int4_probs, 5)
        int4_kl = F.kl_div(
            torch.log_softmax(int4_logits, dim=-1),
            ref_probs,
            reduction='sum',
        ).item()

    print(f"\n  INT4 model memory: {int4_mb:.1f} MB "
          f"({int4_mb/fp32_mb*100:.0f}% of FP32)")
    print(f"  INT4 predictions:")
    for i in range(5):
        tok = tokenizer.decode([int4_top5.indices[i].item()])
        prob = int4_top5.values[i].item()
        print(f"    {i+1}. \"{tok}\" ({prob:.4f})")
    print(f"  KL divergence from FP32: {int4_kl:.6f}")

    # ---- Part 4: Memory comparison ----
    print(f"\n--- Part 4: Memory Comparison ---\n")
    print(f"  ┌──────────┬────────────┬────────────┬───────────┐")
    print(f"  │ Precision│ Memory     │ % of FP32  │ KL Div    │")
    print(f"  ├──────────┼────────────┼────────────┼───────────┤")
    print(f"  │ FP32     │ {fp32_mb:>7.1f} MB │    100%    │   0.0     │")
    print(f"  │ INT8     │ {int8_mb:>7.1f} MB │   "
          f"{int8_mb/fp32_mb*100:>4.0f}%    │ {int8_kl:>9.6f}│")
    print(f"  │ INT4     │ {int4_mb:>7.1f} MB │   "
          f"{int4_mb/fp32_mb*100:>4.0f}%    │ {int4_kl:>9.6f}│")
    print(f"  └──────────┴────────────┴────────────┴───────────┘")

    # Free the copies
    del model_int8, model_int4

    # ---- Part 5: Generation comparison ----
    print(f"\n--- Part 5: Generation Quality ---\n")

    prompts = [
        "The capital of France is",
        "Machine learning is",
        "Water boils at",
    ]

    print(f"  Loading engines (FP32, INT8, INT4)...")
    eng_fp32 = QuantizedEngine(model_name, bits=None)
    eng_int8 = QuantizedEngine(model_name, bits=8)
    eng_int4 = QuantizedEngine(model_name, bits=4)

    for prompt in prompts:
        r32 = eng_fp32.generate(prompt, max_tokens=20, temperature=0.0)
        r8 = eng_int8.generate(prompt, max_tokens=20, temperature=0.0)
        r4 = eng_int4.generate(prompt, max_tokens=20, temperature=0.0)

        print(f"  Prompt: \"{prompt}\"")
        print(f"    FP32: \"{r32['response'][:50]}\"")
        print(f"    INT8: \"{r8['response'][:50]}\"")
        print(f"    INT4: \"{r4['response'][:50]}\"")
        print()

    # ---- Part 6: Per-tensor vs per-channel ----
    print(f"--- Part 6: Per-Tensor vs Per-Channel ---\n")

    layer = list(model_fp32.modules())
    test_linear = None
    for m in model_fp32.modules():
        if isinstance(m, nn.Linear) and m.weight.shape[0] > 100:
            test_linear = m
            break

    if test_linear is not None:
        w = test_linear.weight.data
        print(f"  Layer shape: {list(w.shape)}")

        w_pt_int8, s_pt = quantize_per_tensor_int8(w)
        w_pt_deq = dequantize_int8(w_pt_int8, s_pt)
        err_pt = (w - w_pt_deq).abs().mean().item()

        w_pc_int8, s_pc = quantize_per_channel_int8(w)
        w_pc_deq = dequantize_int8(w_pc_int8, s_pc)
        err_pc = (w - w_pc_deq).abs().mean().item()

        print(f"  Per-tensor INT8:")
        print(f"    Single scale: {s_pt.item():.8f}")
        print(f"    Mean abs error: {err_pt:.8f}")
        print(f"  Per-channel INT8:")
        print(f"    {w.shape[0]} scales (one per row)")
        print(f"    Mean abs error: {err_pc:.8f}")
        print(f"    Improvement: {err_pt/err_pc:.1f}x better")

    # ---- Part 7: Production quantization ----
    print(f"\n--- Part 7: Production Quantization Methods ---\n")
    print(f"  Our naive approach vs. production methods:")
    print(f"")
    print(f"  ┌──────────┬────────────────────────────────────────┐")
    print(f"  │ Method   │ Key Technique                         │")
    print(f"  ├──────────┼────────────────────────────────────────┤")
    print(f"  │ Naive    │ Round to nearest (what we did)        │")
    print(f"  │ GPTQ     │ Hessian-based: quantize columns that │")
    print(f"  │          │ matter less first, compensate error   │")
    print(f"  │ AWQ      │ Protect salient weights (large act.) │")
    print(f"  │ SmoothQ  │ Migrate quantization difficulty from │")
    print(f"  │          │ activations to weights                │")
    print(f"  │ FP8      │ Keep floating point (better dynamic  │")
    print(f"  │          │ range than INT8), HW tensor cores     │")
    print(f"  └──────────┴────────────────────────────────────────┘")
    print(f"")
    print(f"  GPTQ and AWQ achieve much lower error than naive")
    print(f"  quantization at the same bit width by using")
    print(f"  calibration data to guide the quantization process.")

    # ---- Summary ----
    print(f"\n--- Summary ---")
    print(f"  Quantization reduces weight precision (FP32→INT8→INT4).")
    print(f"  Per-channel scales capture different value ranges per row.")
    print(f"  INT8 is nearly lossless; INT4 has measurable quality loss.")
    print(f"  Dequantize-on-the-fly: store INT, compute in FP.")
    print(f"  Production methods (GPTQ, AWQ) minimize error via")
    print(f"  calibration — much better than naive rounding.")

    del eng_fp32, eng_int8, eng_int4
    del model_fp32


def main():
    global engine

    parser = argparse.ArgumentParser(
        description="Blog 14: Quantization"
    )
    parser.add_argument("--model",
                        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--bits", type=int, choices=[4, 8],
                        default=None,
                        help="Quantization bits (4 or 8, omit for FP32)")
    parser.add_argument("--demo", action="store_true", help="Run demo")
    args = parser.parse_args()

    if args.demo:
        run_demo(args.model)
    else:
        bits_str = f"INT{args.bits}" if args.bits else "FP32"
        print(f"Loading {bits_str} engine...")
        engine = QuantizedEngine(args.model, bits=args.bits)
        print(f"  Memory: {engine.quantized_memory:.1f} MB")
        print(f"\nServer: http://0.0.0.0:{args.port}")
        app.run(host="0.0.0.0", port=args.port, debug=False)


if __name__ == "__main__":
    main()
