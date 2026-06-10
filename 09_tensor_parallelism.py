"""
Blog 9: Tensor Parallelism — Split One Model Across Multiple GPUs
Part of "Building an LLM Inference Engine from Scratch"

When a model is too large for one GPU, tensor parallelism (TP) splits
individual weight matrices across GPUs. Each GPU holds a slice of every
layer and processes the same input. After each layer, an AllReduce
synchronizes the partial results so all GPUs agree on the output.

This file teaches:
  - Why models don't fit on one GPU
  - Column-parallel and row-parallel linear layers (Megatron-LM pattern)
  - AllReduce for combining partial results
  - Weight sharding and the TP communication pattern
  - How to run a distributed model with torchrun

Usage:
    # Demo with 2 GPUs:
    torchrun --nproc_per_node=2 09_tensor_parallelism.py --demo

    # Demo with 4 GPUs:
    torchrun --nproc_per_node=4 09_tensor_parallelism.py --demo

Prerequisites: 01_naive_inference.py
Requires: Multiple CUDA GPUs
"""

import argparse
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn


# ============================================================
# Section 1: Column-Parallel and Row-Parallel Linear Layers
# ============================================================

class ColumnParallelLinear(nn.Module):
    """Linear layer with weight split by columns across TP ranks.

    Standard linear:  Y = X @ W          W: [in, out]
    Column-parallel:  Y_i = X @ W_i      W_i: [in, out/tp]

    Each rank holds W_i = W[:, rank*chunk:(rank+1)*chunk].
    Each rank computes a slice of the output independently — no
    communication needed after the matmul. The outputs are
    concatenated (conceptually) across ranks.

    This is used for the first linear in a two-linear sequence
    (e.g., the gate/up projection in an FFN, or the QKV projection
    in attention).
    """

    def __init__(self, in_features: int, out_features: int,
                 world_size: int, rank: int, bias: bool = True):
        super().__init__()
        assert out_features % world_size == 0
        self.out_per_rank = out_features // world_size
        self.rank = rank
        self.linear = nn.Linear(in_features, self.out_per_rank, bias=bias)

    def load_weight_shard(self, full_weight: torch.Tensor,
                          full_bias: torch.Tensor = None):
        """Load this rank's column slice from the full weight matrix."""
        start = self.rank * self.out_per_rank
        end = start + self.out_per_rank
        self.linear.weight.data.copy_(full_weight[start:end, :])
        if full_bias is not None and self.linear.bias is not None:
            self.linear.bias.data.copy_(full_bias[start:end])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class RowParallelLinear(nn.Module):
    """Linear layer with weight split by rows across TP ranks.

    Standard linear:  Y = X @ W          W: [in, out]
    Row-parallel:     Y_i = X_i @ W_i    W_i: [in/tp, out]
                      Y = sum(Y_i)       ← AllReduce!

    Each rank holds W_i = W[rank*chunk:(rank+1)*chunk, :].
    Each rank multiplies its input slice by its weight slice,
    producing a partial output. An AllReduce sums the partial
    outputs across all ranks to get the final result.

    This is used for the second linear in a two-linear sequence
    (e.g., the down projection in an FFN, or the output projection
    in attention).
    """

    def __init__(self, in_features: int, out_features: int,
                 world_size: int, rank: int, bias: bool = True):
        super().__init__()
        assert in_features % world_size == 0
        self.in_per_rank = in_features // world_size
        self.rank = rank
        self.world_size = world_size
        self.linear = nn.Linear(self.in_per_rank, out_features, bias=bias)

    def load_weight_shard(self, full_weight: torch.Tensor,
                          full_bias: torch.Tensor = None):
        """Load this rank's row slice from the full weight matrix."""
        start = self.rank * self.in_per_rank
        end = start + self.in_per_rank
        self.linear.weight.data.copy_(full_weight[:, start:end])
        if full_bias is not None and self.linear.bias is not None:
            self.linear.bias.data.copy_(full_bias / self.world_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.linear(x)
        dist.all_reduce(y, op=dist.ReduceOp.SUM)
        return y


# ============================================================
# Section 2: Tensor-Parallel MLP (Megatron-LM Pattern)
# ============================================================

class TensorParallelMLP(nn.Module):
    """Two-linear MLP with the Megatron-LM TP pattern.

    The standard transformer FFN is:
        Y = dropout(GeLU(X @ W1 + b1) @ W2 + b2)

    With TP, W1 is column-parallel and W2 is row-parallel:
        1. X @ W1_col  → each rank gets a slice of hidden  (no comm)
        2. GeLU(...)   → applied locally                    (no comm)
        3. ... @ W2_row → each rank gets partial output     (no comm)
        4. AllReduce   → sum partials → full output         (AllReduce!)

    Only ONE AllReduce per MLP — at the end. The column-parallel
    layer "scatters" the work, and the row-parallel layer "gathers"
    it back.

    ┌──────────────────────────────────────────────────────────────┐
    │                     Tensor-Parallel MLP                      │
    │                                                              │
    │  Input X ──┬── [Col-Parallel W1] ──► GeLU ──► [Row-Parallel W2] ──► AllReduce ──► Output
    │            │    (split output)                 (partial sum)         (full Y)      │
    │            │                                                                      │
    │  GPU 0:    X @ W1_0 → GeLU → ... @ W2_0 → Y_partial_0 ─┐                       │
    │  GPU 1:    X @ W1_1 → GeLU → ... @ W2_1 → Y_partial_1 ─┤─► AllReduce → Y       │
    │  GPU 2:    X @ W1_2 → GeLU → ... @ W2_2 → Y_partial_2 ─┤                       │
    │  GPU 3:    X @ W1_3 → GeLU → ... @ W2_3 → Y_partial_3 ─┘                       │
    └──────────────────────────────────────────────────────────────┘
    """

    def __init__(self, hidden_size: int, intermediate_size: int,
                 world_size: int, rank: int):
        super().__init__()
        self.gate_proj = ColumnParallelLinear(
            hidden_size, intermediate_size, world_size, rank, bias=False
        )
        self.down_proj = RowParallelLinear(
            intermediate_size, hidden_size, world_size, rank, bias=False
        )
        self.act = nn.SiLU()

    def load_weights(self, gate_weight: torch.Tensor,
                     down_weight: torch.Tensor):
        self.gate_proj.load_weight_shard(gate_weight)
        self.down_proj.load_weight_shard(down_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gate_proj(x))
        return self.down_proj(h)


# ============================================================
# Section 3: Single-GPU MLP (Baseline for Comparison)
# ============================================================

class SingleGPUMLP(nn.Module):
    """Standard MLP on a single GPU for comparison."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act(self.gate_proj(x)))


# ============================================================
# Section 4: Demo — Correctness + Performance
# ============================================================

def run_demo():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    if rank == 0:
        print("\n" + "=" * 60)
        print("DEMO: Tensor Parallelism")
        print("=" * 60)
        print(f"\n  World size (TP degree): {world_size}")
        print(f"  GPUs: {world_size}x {torch.cuda.get_device_name(0)}")

    # ---- Part 1: Correctness test ----
    hidden_size = 1024
    intermediate_size = 4096
    batch_size = 4
    seq_len = 32

    if rank == 0:
        print(f"\n--- Part 1: Correctness Test ---")
        print(f"  Hidden: {hidden_size}, Intermediate: {intermediate_size}")
        print(f"  Input: [{batch_size}, {seq_len}, {hidden_size}]")

    torch.manual_seed(42)
    gate_weight = torch.randn(intermediate_size, hidden_size, device=device)
    down_weight = torch.randn(hidden_size, intermediate_size, device=device)
    x = torch.randn(batch_size, seq_len, hidden_size, device=device)

    # Single-GPU reference
    single_mlp = SingleGPUMLP(hidden_size, intermediate_size).to(device)
    single_mlp.gate_proj.weight.data.copy_(gate_weight)
    single_mlp.down_proj.weight.data.copy_(down_weight)
    with torch.no_grad():
        y_single = single_mlp(x)

    # Tensor-parallel version
    tp_mlp = TensorParallelMLP(
        hidden_size, intermediate_size, world_size, rank
    ).to(device)
    tp_mlp.load_weights(gate_weight, down_weight)
    with torch.no_grad():
        y_tp = tp_mlp(x)

    max_diff = (y_single - y_tp).abs().max().item()
    if rank == 0:
        print(f"  Single-GPU output shape: {list(y_single.shape)}")
        print(f"  TP output shape:         {list(y_tp.shape)}")
        print(f"  Max absolute difference: {max_diff:.2e}")
        print(f"  Match: {'YES' if max_diff < 1e-2 else 'NO'} "
              f"(fp32 rounding from different op order)")

    # ---- Part 2: Weight sharding visualization ----
    if rank == 0:
        print(f"\n--- Part 2: Weight Sharding ---")
        print(f"  Full gate_proj weight: [{intermediate_size}, {hidden_size}]")
        chunk = intermediate_size // world_size
        for r in range(world_size):
            print(f"    GPU {r}: gate_proj shard "
                  f"[{chunk}, {hidden_size}] "
                  f"(columns {r*chunk}:{(r+1)*chunk})")
        print(f"  Full down_proj weight: [{hidden_size}, {intermediate_size}]")
        for r in range(world_size):
            print(f"    GPU {r}: down_proj shard "
                  f"[{hidden_size}, {chunk}] "
                  f"(rows {r*chunk}:{(r+1)*chunk})")

    # ---- Part 3: Communication pattern ----
    if rank == 0:
        print(f"\n--- Part 3: Communication Pattern ---")
        print(f"  Forward pass through TP MLP:")
        print(f"    1. Input X broadcast to all {world_size} GPUs")
        print(f"    2. Column-parallel: X @ W1_shard → partial hidden")
        print(f"       (each GPU: [{batch_size}, {seq_len}, "
              f"{intermediate_size // world_size}])")
        print(f"       → No communication needed")
        print(f"    3. SiLU activation applied locally")
        print(f"    4. Row-parallel: hidden @ W2_shard → partial output")
        print(f"       (each GPU: [{batch_size}, {seq_len}, "
              f"{hidden_size}])")
        print(f"    5. AllReduce(SUM) → full output on all GPUs")
        print(f"       → This is the ONLY communication!")

    # ---- Part 4: Performance benchmark ----
    if rank == 0:
        print(f"\n--- Part 4: Performance ---")

    # Larger sizes for meaningful benchmarking
    large_hidden = 4096
    large_inter = 11008
    large_batch = 16
    large_seq = 128

    # Single-GPU timing
    single_mlp_large = SingleGPUMLP(large_hidden, large_inter).to(device)
    x_large = torch.randn(
        large_batch, large_seq, large_hidden, device=device
    )

    # Warmup
    for _ in range(5):
        with torch.no_grad():
            _ = single_mlp_large(x_large)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    iters = 50
    for _ in range(iters):
        with torch.no_grad():
            _ = single_mlp_large(x_large)
    torch.cuda.synchronize()
    single_ms = (time.perf_counter() - t0) / iters * 1000

    # TP timing
    torch.manual_seed(42)
    large_gate = torch.randn(large_inter, large_hidden, device=device)
    large_down = torch.randn(large_hidden, large_inter, device=device)

    tp_mlp_large = TensorParallelMLP(
        large_hidden, large_inter, world_size, rank
    ).to(device)
    tp_mlp_large.load_weights(large_gate, large_down)

    x_large_tp = torch.randn(
        large_batch, large_seq, large_hidden, device=device
    )

    # Warmup
    for _ in range(5):
        with torch.no_grad():
            _ = tp_mlp_large(x_large_tp)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.no_grad():
            _ = tp_mlp_large(x_large_tp)
    torch.cuda.synchronize()
    tp_ms = (time.perf_counter() - t0) / iters * 1000

    if rank == 0:
        print(f"  Config: hidden={large_hidden}, inter={large_inter}, "
              f"batch={large_batch}, seq={large_seq}")
        print(f"  Single GPU:  {single_ms:.2f} ms/forward")
        print(f"  TP={world_size}:       {tp_ms:.2f} ms/forward")
        print(f"  Speedup:     {single_ms / tp_ms:.2f}x")
        print()
        print(f"  Weight memory per GPU:")
        single_mem = (large_hidden * large_inter * 2 * 4) / 1e6
        tp_mem = single_mem / world_size
        print(f"    Single GPU: {single_mem:.1f} MB (full weights)")
        print(f"    TP={world_size}:      {tp_mem:.1f} MB "
              f"(1/{world_size} of weights)")

    # ---- Part 5: TP in a real transformer ----
    if rank == 0:
        print(f"\n--- Part 5: TP in a Real Transformer ---")
        print(f"  In a real transformer layer (e.g., Llama):")
        print(f"")
        print(f"  Attention:")
        print(f"    QKV projection → Column-parallel "
              f"(split heads across GPUs)")
        print(f"    Output projection → Row-parallel "
              f"(AllReduce after)")
        print(f"    → 1 AllReduce per attention sublayer")
        print(f"")
        print(f"  FFN (SwiGLU):")
        print(f"    Gate + Up projection → Column-parallel")
        print(f"    Down projection → Row-parallel "
              f"(AllReduce after)")
        print(f"    → 1 AllReduce per FFN sublayer")
        print(f"")
        print(f"  Total: 2 AllReduces per transformer layer")
        print(f"  For a 32-layer model: 64 AllReduces per forward pass")
        print(f"")
        print(f"  At TP={world_size}, each AllReduce transfers:")
        allreduce_bytes = large_batch * large_seq * large_hidden * 4
        print(f"    {allreduce_bytes / 1e6:.1f} MB "
              f"([{large_batch}, {large_seq}, {large_hidden}] × 4 bytes)")

    dist.barrier()
    if rank == 0:
        print(f"\n--- Summary ---")
        print(f"  Tensor parallelism splits weight matrices across GPUs.")
        print(f"  Column-parallel for the first linear (no comm).")
        print(f"  Row-parallel for the second linear (AllReduce).")
        print(f"  2 AllReduces per transformer layer — that's the cost.")
        print(f"  Benefit: {world_size}x less memory per GPU, "
              f"~{single_ms / tp_ms:.1f}x faster compute.")


def main():
    parser = argparse.ArgumentParser(
        description="Blog 9: Tensor Parallelism"
    )
    parser.add_argument("--demo", action="store_true", help="Run demo")
    parser.parse_args()

    dist.init_process_group(backend="nccl")
    run_demo()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
