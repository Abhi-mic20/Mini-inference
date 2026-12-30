"""Single-request benchmark: same prompt, same length, warm-up, several runs, medians.

    python -m bench.benchmark --backend hf      # stage 1: HF model in my naive loop
    python -m bench.benchmark --backend mine    # stage 2a: my model in my naive loop
"""
import argparse
import statistics
import csv, datetime, os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.generate import generate
from engine.model import Qwen3, load_hf_weights

MODEL_NAME = "Qwen/Qwen3-0.6B"
DEVICE = "cuda"
PROMPT = "write a long story about a robot"


def build_forward(backend):
    """Returns a function forward(input_ids, positions) -> logits."""
    hf = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16)
    if backend == "hf":
        hf = hf.to(DEVICE).eval()
        return lambda ids, pos: hf(input_ids=ids, use_cache=False).logits  # HF works out positions itself
    # "mine": copy the weights while HF's model is still on the CPU, so it never takes GPU memory.
    model = Qwen3(hf.config)
    load_hf_weights(model, hf.state_dict())
    del hf
    return model.to(device=DEVICE, dtype=torch.bfloat16).eval()


def percentile(values, p):
    return statistics.quantiles(values, n=100)[p - 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["hf", "mine"], default="mine")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    forward = build_forward(args.backend)
    input_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}], add_generation_prompt=True,
        enable_thinking=False, return_dict=True, return_tensors="pt",
    )["input_ids"].to(DEVICE)

    generate(forward, input_ids, eos_id=None, max_new_tokens=5)  # warm-up
    torch.cuda.reset_peak_memory_stats()

    tok_per_s, ttft, all_steps = [], [], []
    for _ in range(args.runs):
        _, steps = generate(forward, input_ids, eos_id=None, max_new_tokens=args.tokens)
        tok_per_s.append(len(steps) / sum(steps))
        ttft.append(steps[0] * 1000)
        all_steps += [s * 1000 for s in steps]

    print(f"backend {args.backend} | {torch.cuda.get_device_name()} | torch {torch.__version__}")
    print(f"prompt {input_ids.shape[1]} tokens, {args.tokens} new tokens, {args.runs} runs (EOS ignored, greedy)")
    print(f"tokens/sec  median {statistics.median(tok_per_s):6.1f}   (min {min(tok_per_s):.1f}, max {max(tok_per_s):.1f})")
    print(f"TTFT        median {statistics.median(ttft):6.1f} ms (min {min(ttft):.1f}, max {max(ttft):.1f})")
    print(f"step time   p50 {percentile(all_steps, 50):6.1f} ms   p99 {percentile(all_steps, 99):6.1f} ms")
    print(f"first 50 steps median {statistics.median(all_steps[:50]):.1f} ms, "
          f"last 50 median {statistics.median(all_steps[args.tokens - 50:args.tokens]):.1f} ms (run 1)")
    print(f"peak GPU mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    row = {
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "backend": args.backend,
        "prompt_tokens": input_ids.shape[1],
        "new_tokens": args.tokens,
        "runs": args.runs,
        "tok_s_median": round(statistics.median(tok_per_s), 1),
        "tok_s_min": round(min(tok_per_s), 1),
        "tok_s_max": round(max(tok_per_s), 1),
        "ttft_ms_median": round(statistics.median(ttft), 1),
        "step_p50_ms": round(percentile(all_steps, 50), 1),
        "step_p99_ms": round(percentile(all_steps, 99), 1),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
    }
    path = "bench/results.csv"
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    print(f"saved to {path}")

if __name__ == "__main__":
    main()