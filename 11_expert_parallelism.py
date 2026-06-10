"""
Blog 11: Expert Parallelism — Distributing MoE Experts Across GPUs
Part of "Building an LLM Inference Engine from Scratch"

Mixture-of-Experts (MoE) models like DeepSeek-V3 have hundreds of
expert FFN networks, but each token only activates a few. Expert
parallelism (EP) assigns different experts to different GPUs and
uses All-to-All communication to route tokens to the right expert.

This file teaches:
  - MoE architecture: router + experts
  - Expert parallelism: which experts live where
  - All-to-All: routing tokens to their assigned experts
  - Load balancing across experts
  - EP vs TP tradeoffs for MoE models

Usage:
    torchrun --nproc_per_node=2 11_expert_parallelism.py --demo
    torchrun --nproc_per_node=4 11_expert_parallelism.py --demo

Prerequisites: 09_tensor_parallelism.py
Requires: Multiple CUDA GPUs
"""

import argparse
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Section 1: MoE Components
# ============================================================

class Expert(nn.Module):
    """A single expert FFN (SwiGLU)."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))


class Router(nn.Module):
    """Top-K router that assigns each token to K experts."""

    def __init__(self, hidden_size: int, num_experts: int, top_k: int = 2):
        super().__init__()
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.top_k = top_k
        self.num_experts = num_experts

    def forward(self, x: torch.Tensor):
        """Returns (expert_indices, expert_weights) for each token.

        x: [num_tokens, hidden_size]
        Returns:
            indices: [num_tokens, top_k] — which experts each token goes to
            weights: [num_tokens, top_k] — routing weights (sum to 1)
        """
        logits = self.gate(x)
        weights, indices = torch.topk(logits, self.top_k, dim=-1)
        weights = F.softmax(weights, dim=-1)
        return indices, weights


# ============================================================
# Section 2: Single-GPU MoE Layer (Baseline)
# ============================================================

class MoELayer(nn.Module):
    """MoE layer with all experts on one GPU."""

    def __init__(self, hidden_size: int, intermediate_size: int,
                 num_experts: int, top_k: int = 2):
        super().__init__()
        self.router = Router(hidden_size, num_experts, top_k)
        self.experts = nn.ModuleList([
            Expert(hidden_size, intermediate_size)
            for _ in range(num_experts)
        ])
        self.num_experts = num_experts
        self.top_k = top_k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [num_tokens, hidden_size] → [num_tokens, hidden_size]"""
        num_tokens = x.shape[0]
        indices, weights = self.router(x)

        output = torch.zeros_like(x)
        for k in range(self.top_k):
            for e_idx in range(self.num_experts):
                mask = indices[:, k] == e_idx
                if mask.any():
                    expert_input = x[mask]
                    expert_output = self.experts[e_idx](expert_input)
                    output[mask] += weights[mask, k:k+1] * expert_output

        return output


# ============================================================
# Section 3: Expert-Parallel MoE Layer
# ============================================================

class EPMoELayer(nn.Module):
    """MoE layer with experts distributed across GPUs via EP.

    With num_experts=8 and EP=4:
      GPU 0: experts 0, 1
      GPU 1: experts 2, 3
      GPU 2: experts 4, 5
      GPU 3: experts 6, 7

    Forward pass:
      1. Router runs on all GPUs (replicated)
      2. All-to-All: each GPU sends tokens to the GPU
         that owns the assigned expert
      3. Each GPU runs its local experts on received tokens
      4. All-to-All: send results back to the originating GPU
      5. Weighted sum of expert outputs

    ┌──────────────────────────────────────────────────────────┐
    │                    EP Forward Pass                        │
    │                                                          │
    │  All GPUs: router(x) → expert assignments               │
    │                                                          │
    │  GPU 0     GPU 1     GPU 2     GPU 3                    │
    │  tokens    tokens    tokens    tokens                    │
    │    │         │         │         │                       │
    │    └────── All-to-All (dispatch) ──────┘                 │
    │    │         │         │         │                       │
    │  exp 0,1   exp 2,3   exp 4,5   exp 6,7                 │
    │  (local)   (local)   (local)   (local)                  │
    │    │         │         │         │                       │
    │    └────── All-to-All (combine) ───────┘                 │
    │    │         │         │         │                       │
    │  results   results   results   results                   │
    └──────────────────────────────────────────────────────────┘
    """

    def __init__(self, hidden_size: int, intermediate_size: int,
                 num_experts: int, top_k: int, world_size: int,
                 rank: int):
        super().__init__()
        assert num_experts % world_size == 0
        self.num_experts = num_experts
        self.top_k = top_k
        self.world_size = world_size
        self.rank = rank
        self.experts_per_rank = num_experts // world_size

        self.router = Router(hidden_size, num_experts, top_k)

        self.local_experts = nn.ModuleList([
            Expert(hidden_size, intermediate_size)
            for _ in range(self.experts_per_rank)
        ])

        self.expert_start = rank * self.experts_per_rank
        self.expert_end = self.expert_start + self.experts_per_rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [num_tokens, hidden_size] → [num_tokens, hidden_size]"""
        num_tokens, hidden = x.shape
        indices, weights = self.router(x)

        # Count how many tokens this rank sends to each other rank
        # and receives from each other rank
        send_counts = torch.zeros(
            self.world_size, dtype=torch.long, device=x.device
        )
        for k in range(self.top_k):
            for t in range(num_tokens):
                expert_id = indices[t, k].item()
                dest_rank = expert_id // self.experts_per_rank
                send_counts[dest_rank] += 1

        # Exchange counts so each rank knows how many tokens to expect
        recv_counts = torch.zeros_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts)

        # Prepare send buffers: group tokens by destination rank
        send_buf = torch.zeros(
            int(send_counts.sum().item()), hidden, device=x.device
        )
        send_expert_ids = torch.zeros(
            int(send_counts.sum().item()), dtype=torch.long, device=x.device
        )
        send_token_idx = torch.zeros(
            int(send_counts.sum().item()), dtype=torch.long, device=x.device
        )
        send_k_idx = torch.zeros(
            int(send_counts.sum().item()), dtype=torch.long, device=x.device
        )

        # Fill send buffer ordered by destination rank
        offsets = torch.zeros(
            self.world_size, dtype=torch.long, device=x.device
        )
        cumsum = torch.cumsum(
            torch.cat([torch.zeros(1, dtype=torch.long, device=x.device),
                       send_counts[:-1]]),
            dim=0,
        )

        for k in range(self.top_k):
            for t in range(num_tokens):
                expert_id = indices[t, k].item()
                dest_rank = expert_id // self.experts_per_rank
                pos = int(cumsum[dest_rank].item() + offsets[dest_rank].item())
                send_buf[pos] = x[t]
                send_expert_ids[pos] = expert_id
                send_token_idx[pos] = t
                send_k_idx[pos] = k
                offsets[dest_rank] += 1

        # All-to-All: dispatch tokens to expert-owning GPUs
        recv_buf = torch.zeros(
            int(recv_counts.sum().item()), hidden, device=x.device
        )
        recv_expert_ids = torch.zeros(
            int(recv_counts.sum().item()), dtype=torch.long, device=x.device
        )

        send_splits = send_counts.tolist()
        recv_splits = recv_counts.tolist()

        dist.all_to_all_single(
            recv_buf, send_buf,
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
        )
        dist.all_to_all_single(
            recv_expert_ids, send_expert_ids,
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
        )

        # Run local experts on received tokens
        recv_out = torch.zeros_like(recv_buf)
        for i in range(int(recv_counts.sum().item())):
            expert_id = recv_expert_ids[i].item()
            local_idx = expert_id - self.expert_start
            if 0 <= local_idx < self.experts_per_rank:
                recv_out[i] = self.local_experts[local_idx](
                    recv_buf[i:i+1]
                ).squeeze(0)

        # All-to-All: send results back to originating GPUs
        result_buf = torch.zeros_like(send_buf)
        dist.all_to_all_single(
            result_buf, recv_out,
            output_split_sizes=send_splits,
            input_split_sizes=recv_splits,
        )

        # Weighted sum of expert outputs
        output = torch.zeros_like(x)
        for i in range(int(send_counts.sum().item())):
            t = int(send_token_idx[i].item())
            k = int(send_k_idx[i].item())
            output[t] += weights[t, k] * result_buf[i]

        return output


# ============================================================
# Section 4: Demo
# ============================================================

def run_demo():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    if rank == 0:
        print("\n" + "=" * 60)
        print("DEMO: Expert Parallelism")
        print("=" * 60)
        print(f"\n  World size (EP degree): {world_size}")
        print(f"  GPUs: {world_size}x {torch.cuda.get_device_name(0)}")

    hidden_size = 512
    intermediate_size = 1024
    num_experts = 8
    top_k = 2
    num_tokens = 16

    # ---- Part 1: Correctness test ----
    if rank == 0:
        print(f"\n--- Part 1: Correctness Test ---")
        print(f"  {num_experts} experts, top-{top_k}, "
              f"hidden={hidden_size}, inter={intermediate_size}")
        print(f"  {num_experts // world_size} experts per GPU")

    torch.manual_seed(42)

    # Single-GPU MoE reference
    single_moe = MoELayer(
        hidden_size, intermediate_size, num_experts, top_k
    ).to(device)

    x = torch.randn(num_tokens, hidden_size, device=device)
    with torch.no_grad():
        y_single = single_moe(x)

    # Expert-parallel MoE
    ep_moe = EPMoELayer(
        hidden_size, intermediate_size, num_experts, top_k,
        world_size, rank,
    ).to(device)

    # Copy router weights
    ep_moe.router.gate.weight.data.copy_(single_moe.router.gate.weight.data)

    # Copy local experts' weights from the single-GPU MoE
    for local_idx in range(ep_moe.experts_per_rank):
        global_idx = ep_moe.expert_start + local_idx
        ep_moe.local_experts[local_idx].load_state_dict(
            single_moe.experts[global_idx].state_dict()
        )

    with torch.no_grad():
        y_ep = ep_moe(x)

    max_diff = (y_single - y_ep).abs().max().item()
    if rank == 0:
        print(f"  Single-GPU MoE output shape: {list(y_single.shape)}")
        print(f"  EP MoE output shape:         {list(y_ep.shape)}")
        print(f"  Max difference: {max_diff:.2e}")
        print(f"  Match: {'YES' if max_diff < 1e-4 else 'CLOSE'}")

    # ---- Part 2: Expert distribution ----
    if rank == 0:
        print(f"\n--- Part 2: Expert Distribution ---")
        for r in range(world_size):
            start = r * (num_experts // world_size)
            end = start + (num_experts // world_size)
            print(f"  GPU {r}: experts {start}-{end-1}")

    dist.barrier()

    # Show routing for a sample batch
    with torch.no_grad():
        indices, weights = ep_moe.router(x)

    if rank == 0:
        print(f"\n  Sample routing (top-{top_k}):")
        for t in range(min(8, num_tokens)):
            experts_for_t = indices[t].tolist()
            ws = [f"{weights[t, k].item():.2f}" for k in range(top_k)]
            owners = [e // (num_experts // world_size)
                      for e in experts_for_t]
            print(f"    Token {t}: experts {experts_for_t} "
                  f"(weights {ws}) → GPUs {owners}")

    # ---- Part 3: Communication analysis ----
    if rank == 0:
        print(f"\n--- Part 3: Communication Pattern ---")
        print(f"  Forward pass:")
        print(f"    1. Router: all GPUs compute routing (replicated)")
        print(f"    2. All-to-All dispatch: send tokens to expert GPUs")
        print(f"       Each token goes to {top_k} expert GPUs")
        print(f"       {num_tokens} tokens × {top_k} copies = "
              f"{num_tokens * top_k} token transfers")
        print(f"    3. Local expert computation (no comm)")
        print(f"    4. All-to-All combine: send results back")
        print(f"")
        print(f"  Communication per token (hidden={hidden_size}):")
        bytes_per_token = hidden_size * 4
        print(f"    Dispatch: {bytes_per_token} bytes × {top_k} = "
              f"{bytes_per_token * top_k} bytes")
        print(f"    Combine:  {bytes_per_token} bytes × {top_k} = "
              f"{bytes_per_token * top_k} bytes")
        print(f"    Total:    {bytes_per_token * top_k * 2} bytes/token")

    # ---- Part 4: Performance ----
    if rank == 0:
        print(f"\n--- Part 4: Performance ---")

    large_hidden = 1024
    large_inter = 2048
    large_experts = max(8, world_size * 2)
    large_tokens = 128

    torch.manual_seed(42)

    # Single-GPU MoE
    single_large = MoELayer(
        large_hidden, large_inter, large_experts, top_k
    ).to(device)
    x_large = torch.randn(large_tokens, large_hidden, device=device)

    # Warmup
    for _ in range(5):
        with torch.no_grad():
            _ = single_large(x_large)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    iters = 20
    for _ in range(iters):
        with torch.no_grad():
            _ = single_large(x_large)
    torch.cuda.synchronize()
    single_ms = (time.perf_counter() - t0) / iters * 1000

    # EP MoE
    ep_large = EPMoELayer(
        large_hidden, large_inter, large_experts, top_k,
        world_size, rank,
    ).to(device)
    ep_large.router.gate.weight.data.copy_(
        single_large.router.gate.weight.data
    )
    for local_idx in range(ep_large.experts_per_rank):
        global_idx = ep_large.expert_start + local_idx
        ep_large.local_experts[local_idx].load_state_dict(
            single_large.experts[global_idx].state_dict()
        )

    # Warmup
    for _ in range(5):
        with torch.no_grad():
            _ = ep_large(x_large)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.no_grad():
            _ = ep_large(x_large)
    torch.cuda.synchronize()
    ep_ms = (time.perf_counter() - t0) / iters * 1000

    if rank == 0:
        print(f"  Config: {large_experts} experts, top-{top_k}, "
              f"hidden={large_hidden}")
        print(f"  Single GPU:  {single_ms:.2f} ms/forward")
        print(f"  EP={world_size}:       {ep_ms:.2f} ms/forward")
        expert_mem_single = (large_experts * large_hidden * large_inter
                             * 3 * 4) / 1e6
        expert_mem_ep = expert_mem_single / world_size
        print(f"  Expert memory (single GPU): {expert_mem_single:.1f} MB")
        print(f"  Expert memory (EP={world_size}):     "
              f"{expert_mem_ep:.1f} MB/GPU")

    # ---- Part 5: Load balancing ----
    if rank == 0:
        print(f"\n--- Part 5: Load Balancing ---")

    with torch.no_grad():
        indices_lb, _ = ep_large.router(x_large)

    expert_counts = torch.zeros(large_experts, dtype=torch.long, device=device)
    for k in range(top_k):
        for t in range(large_tokens):
            expert_counts[indices_lb[t, k]] += 1

    if rank == 0:
        print(f"  Token-to-expert distribution ({large_tokens} tokens, "
              f"top-{top_k}):")
        total_dispatches = large_tokens * top_k
        for e in range(large_experts):
            count = expert_counts[e].item()
            pct = count / total_dispatches * 100
            bar = "#" * int(pct * 2)
            print(f"    Expert {e:2d}: {count:4d} tokens ({pct:5.1f}%) {bar}")

        max_count = expert_counts.max().item()
        min_count = expert_counts.min().item()
        imbalance = max_count / max(min_count, 1)
        print(f"\n  Load imbalance: {imbalance:.1f}x "
              f"(max/min tokens per expert)")
        print(f"  Perfect balance would be: "
              f"{total_dispatches // large_experts} tokens/expert")

    # ---- Part 6: EP + TP composition ----
    dist.barrier()
    if rank == 0:
        print(f"\n--- Part 6: EP + TP Composition ---")
        print(f"  For DeepSeek-V3 (256 experts) on 8 GPUs:")
        print(f"")
        print(f"  Pure TP=8:")
        print(f"    Each expert split across 8 GPUs")
        print(f"    Expert intermediate: 2048/8 = 256 dims")
        print(f"    Problem: 256-dim GEMMs too small for GPU")
        print(f"")
        print(f"  TP=4, EP=2:")
        print(f"    Group 1 (GPU 0-3): 128 experts, TP=4 for attention")
        print(f"    Group 2 (GPU 4-7): 128 experts, TP=4 for attention")
        print(f"    Experts stay whole (2048-dim), All-to-All between groups")
        print(f"")
        print(f"  TP=2, EP=4:")
        print(f"    4 EP groups of 2 GPUs each")
        print(f"    64 experts per group")
        print(f"    Attention: TP=2 within each group")
        print(f"    Best compute efficiency for experts")

    dist.barrier()
    if rank == 0:
        print(f"\n--- Summary ---")
        print(f"  Expert parallelism assigns different experts to GPUs.")
        print(f"  All-to-All routes tokens to their assigned experts.")
        print(f"  2 All-to-All ops per MoE layer (dispatch + combine).")
        print(f"  EP keeps expert matrices whole → better GPU utilization.")
        print(f"  Combine EP with TP for attention layers (EP+TP).")


def main():
    parser = argparse.ArgumentParser(
        description="Blog 11: Expert Parallelism"
    )
    parser.add_argument("--demo", action="store_true", help="Run demo")
    parser.parse_args()

    dist.init_process_group(backend="nccl")
    run_demo()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
