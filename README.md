# Code: Building an LLM Inference Engine from Scratch

Companion code for the [blog series](../blog/README.md). Each file is a self-contained implementation of one inference serving technique.

## Setup

```bash
pip install -r requirements.txt
```

## Files

| File | Blog | Topic | GPU? |
|------|------|-------|------|
| `01_naive_inference.py` | [Blog 1](../blog/01_naive_inference.md) | Autoregressive generation + KV caching | CPU |
| `02_async_streaming.py` | [Blog 2](../blog/02_async_streaming.md) | FastAPI + SSE token streaming | CPU |
| `03_paged_attention.py` | [Blog 3](../blog/03_paged_attention.md) | Block-based KV cache (virtual memory) | CPU |
| `04_continuous_batching.py` | [Blog 4](../blog/04_continuous_batching.md) | Iteration-level scheduler | CPU |
| `05_async_scheduling.py` | [Blog 5](../blog/05_async_scheduling.md) | CPU-GPU overlapped scheduling | CPU |
| `06_chunked_prefill.py` | [Blog 6](../blog/06_chunked_prefill.md) | Split long prefills into chunks | CPU |
| `07_prefix_caching.py` | [Blog 7](../blog/07_prefix_caching.md) | Hash-based KV block reuse | CPU |
| `08_speculative_decoding.py` | [Blog 8](../blog/08_speculative_decoding.md) | Draft model + verification | CPU |
| `09_tensor_parallelism.py` | [Blog 9](../blog/09_tensor_parallelism.md) | Column/row parallel + AllReduce | GPU |
| `10_data_parallelism.py` | [Blog 10](../blog/10_data_parallelism.md) | Model replicas + load balancing | CPU |
| `11_expert_parallelism.py` | [Blog 11](../blog/11_expert_parallelism.md) | MoE routing + AllToAll | GPU |
| `12_kv_cpu_offloading.py` | [Blog 12](../blog/12_kv_cpu_offloading.md) | GPU-CPU KV cache swap | CPU |
| `13_disaggregated_serving.py` | [Blog 13](../blog/13_disaggregated_serving.md) | Separate prefill/decode workers | CPU |
| `14_quantization.py` | [Blog 14](../blog/14_quantization.md) | FP16 to INT8/INT4 quantization | GPU |

## Running

CPU-only files:
```bash
python 01_naive_inference.py --demo
```

GPU files (use reservation system):
```bash
chg run python 14_quantization.py --demo
chg run torchrun --nproc_per_node=2 09_tensor_parallelism.py --demo
```

## Model

All implementations use [TinyLlama-1.1B-Chat](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) by default. Pass `--model <name>` to use a different HuggingFace model.
