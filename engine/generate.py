import time

import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from engine.model import Qwen3,load_hf_weights
from engine.sampler import sample



MODEL_NAME = "Qwen/Qwen3-0.6B"
DEVICE = "cuda"

@torch.inference_mode()
def generate(forward,input_ids,eos_id,max_new_tokens=256,temperature=0.0,top_p=1.0):
    prompt_len=input_ids.shape[1]
    step_times=[]

    for _ in range(max_new_tokens):
        start=time.perf_counter()

        positions=torch.arange(input_ids.shape[1],device=input_ids.device)
        logits=forward(input_ids,positions)

        next_logits=logits[:,-1,:]

        next_id=sample(next_logits,temperature,top_p)

        input_ids=torch.cat([input_ids,next_id],dim=1)


        token=next_id.item()
        step_times.append(time.perf_counter()-start)

        if token==eos_id:
            break


    return input_ids[:,prompt_len:], step_times

torch.inference_mode()
def generate_cached(model,cache,input_ids,eos_id,max_new_tokens=256,temperature=0.0,
                    top_p=1.0):
    """its the generate func but with a kvcache:one pass during prefill
    then one token per decode step.
    """
    cache.reset()
    device=input_ids.device
    step_times=[]
    generated=[]

    #step 0 is prefill,the whole prompt
    
    next_input=input_ids
    positions=torch.arange(input_ids.shape[1],device=device)

    for _ in range(max_new_tokens):
        start=time.perf_counter()

        logits=model(next_input,positions,cache)
        next_id=sample(logits[:,-1,:],temperature,top_p)
        token=next_id.item()

        step_times.append(time.perf_counter()-start)
        generated.append(next_id)
        if token==eos_id:
            break

        #every later step is decode,so we feedonly new token,at the 
        #next position,the previous tokens kv is read from the cache

        next_input=next_id
        positions=torch.tensor([cache.length],device=device)
    return torch.cat(generated,dim=1),step_times










def main():
    """Correctness check: my model in my loop vs HF's model in HF's loop (greedy, bf16).
    Speed is measured separately by bench/benchmark.py."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    hf = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16).to(DEVICE).eval()

    # My model, with HF's weights copied in (load_state_dict copies, so `del hf` later is safe).
    model = Qwen3(hf.config)
    load_hf_weights(model, hf.state_dict())
    model = model.to(device=DEVICE, dtype=torch.bfloat16).eval()

    messages = [{"role": "user", "content": "write a long story about a robot"}]
    input_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )["input_ids"].to(DEVICE)
    prompt_len = input_ids.shape[1]

    # 1. Reference: HF's model and HF's own loop (which uses a KV cache).
    reference = hf.generate(input_ids, do_sample=False, max_new_tokens=256)[:, prompt_len:]
    del hf
    torch.cuda.empty_cache()

    # 2. Mine: my model in my naive loop, greedy.
    output_ids, _ = generate(model, input_ids, tokenizer.eos_token_id, max_new_tokens=256)

    print("--- my output ---")
    print(tokenizer.decode(output_ids[0], skip_special_tokens=True))

    # 3. Compare token by token.
    n = min(output_ids.shape[1], reference.shape[1])
    mismatch = (output_ids[0, :n] != reference[0, :n]).nonzero()
    print("--- correctness ---")
    print(f"lengths        : mine {output_ids.shape[1]}, HF {reference.shape[1]}")
    if len(mismatch) == 0:
        print(f"identical for all {n} tokens")
    else:
        i = mismatch[0].item()
        print(f"identical for the first {i} tokens, first mismatch at token {i}")
        print("mine           :", repr(tokenizer.decode(output_ids[0, i:i + 5])))
        print("HF             :", repr(tokenizer.decode(reference[0, i:i + 5])))
        verdict = "probably a bug: check dtypes" if i < 10 else "bf16 drift (expected)"
        print("verdict        :", verdict)


    cache = model.new_cache(max_tokens=4096)
    cached_ids, cached_steps = generate_cached(model, cache, input_ids, tokenizer.eos_token_id, max_new_tokens=256)
    print("cached == uncached:", torch.equal(cached_ids, output_ids))
    print(f"cached step times: first {cached_steps[0]*1000:.1f} ms, last {cached_steps[-1]*1000:.1f} ms")


if __name__ == "__main__":
    main()

