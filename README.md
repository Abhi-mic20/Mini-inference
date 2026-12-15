# Mini LLM Inference Engine

A small LLM inference engine written from scratch in Python and PyTorch, built to understand how serving systems such as vLLM work. It targets Qwen3-0.6B on a single 6 GB consumer GPU.

## Layout

```
engine/
  model.py        # Qwen3 loading and forward pass
  kv_cache.py     # contiguous, then paged
  scheduler.py    # static, then continuous batching
  sampler.py
  server.py       # FastAPI + SSE
bench/
  benchmark.py    # shared benchmark for every stage and for vLLM
docs/
  notes.md        # design notes per stage
```

## Benchmarks

Each stage is measured with the same script at 1, 8, 32 and 64 concurrent users: throughput (tokens/s), time to first token, p50/p99 latency and GPU memory. Results will be added here and compared against vLLM.

| Stage | Tok/s (1 / 8 / 32 / 64) | TTFT | p50 / p99 | VRAM |
|---|---|---|---|---|
| 1. Naive | | | | |
| 2. KV cache | | | | |
| 3. Static batching | | | | |
| 4. Continuous batching | | | | |
| 5. Paged KV cache | | | | |
| vLLM (reference) | | | | |

## Environment

- Python, PyTorch (CUDA), FastAPI
- NVIDIA RTX 3050 Laptop GPU, 6 GB VRAM
- Model: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)

