"""Cached vs uncached, in float32. These must match (essentially) exactly, or there's a bug."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.generate import generate, generate_cached
from engine.model import Qwen3, load_hf_weights

MODEL_NAME = "Qwen/Qwen3-0.6B"
DEVICE = "cuda"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
hf = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)   # stays on the CPU
model = Qwen3(hf.config)
load_hf_weights(model, hf.state_dict())
del hf
model = model.to(device=DEVICE, dtype=torch.float32).eval()

input_ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": "write a long story about a robot"}],
    add_generation_prompt=True, enable_thinking=False, return_dict=True, return_tensors="pt",
)["input_ids"].to(DEVICE)
P = input_ids.shape[1]


@torch.inference_mode()
def test_prefill():
    """Prefill with a cache is the same computation as no cache: the same shapes, so identical."""
    cache = model.new_cache(max_tokens=4096)
    with_cache = model(input_ids, torch.arange(P, device=DEVICE), cache)
    without = model(input_ids, torch.arange(P, device=DEVICE))
    diff = (with_cache - without).abs().max().item()
    print(f"{'OK  ' if diff < 1e-5 else 'FAIL'} prefill      max diff {diff:.2e}   cache.length = {cache.length} (expect {P})")


@torch.inference_mode()
def test_one_decode_step():
    """Feed the prompt, then ONE token through the cache. Compare with running
    prompt + that token without a cache, at the last position."""
    cache = model.new_cache(max_tokens=4096)
    model(input_ids, torch.arange(P, device=DEVICE), cache)                    # prefill
    new_token = torch.tensor([[1000]], device=DEVICE)                            # any token id
    decode = model(new_token, torch.tensor([P], device=DEVICE), cache)[:, -1]    # position P

    full = torch.cat([input_ids, new_token], dim=1)
    reference = model(full, torch.arange(P + 1, device=DEVICE))[:, -1]
    diff = (decode - reference).abs().max().item()
    same = decode.argmax().item() == reference.argmax().item()
    # Different shapes (1 query vs the full square), so tiny float32 differences are OK.
    print(f"{'OK  ' if diff < 1e-3 and same else 'FAIL'} decode step  max diff {diff:.2e}   same argmax: {same}")


@torch.inference_mode()
def test_greedy_256():
    cache = model.new_cache(max_tokens=4096)
    uncached, _ = generate(model, input_ids, eos_id=None, max_new_tokens=256)
    cached, _ = generate_cached(model, cache, input_ids, eos_id=None, max_new_tokens=256)
    mismatch = (uncached != cached).nonzero()
    if len(mismatch) == 0:
        print("OK   greedy 256   identical for all 256 tokens")
    else:
        print(f"FAIL greedy 256   first mismatch at token {mismatch[0, 1].item()}")


if __name__ == "__main__":
    test_prefill()
    test_one_decode_step()
    test_greedy_256()