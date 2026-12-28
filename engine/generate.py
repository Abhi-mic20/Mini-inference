import time

import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from sampler import sample



MODEL_NAME = "Qwen/Qwen3-0.6B"
DEVICE = "cuda"

@torch.inference_mode()
def generate(model,input_ids,eos_id,max_new_tokens=256,temperature=0.0,top_p=1.0):
    prompt_len=input_ids.shape[1]
    step_times=[]

    for _ in range(max_new_tokens):
        start=time.perf_counter()

        logits=model(input_ids=input_ids,use_cache=False).logits

        next_logits=logits[:,-1,:]

        next_id=sample(next_logits,temperature,top_p)

        input_ids=torch.cat([input_ids,next_id],dim=1)


        token=next_id.item()
        step_times.append(time.perf_counter()-start)

        if token==eos_id:
            break


    return input_ids[:,prompt_len:], step_times


def main():
    tokenizer=AutoTokenizer.from_pretrained(MODEL_NAME)
    model=AutoModelForCausalLM.from_pretrained(MODEL_NAME,dtype=torch.bfloat16)
    model.to(DEVICE).eval()


    messages=[{'role':'user',"content":"write a long story about a robot"}]

    input_ids=tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt"

    )["input_ids"].to(DEVICE)

    print("--- what the model sees ---")
    print(tokenizer.decode(input_ids[0]))

    generate(model, input_ids, tokenizer.eos_token_id, max_new_tokens=3,temperature=0.7,top_p=0.8)


    torch.cuda.reset_peak_memory_stats()
    output_ids, step_times = generate(model, input_ids, tokenizer.eos_token_id,temperature=0.0,top_p=0.8)

    print("--- output ---")
    print(tokenizer.decode(output_ids[0], skip_special_tokens=True))

    print("--- metrics ---")
    print(f"prompt tokens : {input_ids.shape[1]}")
    print(f"new tokens    : {len(step_times)}")
    print(f"TTFT          : {step_times[0] * 1000:.1f} ms")
    print(f"tokens/sec    : {len(step_times) / sum(step_times):.1f}")
    print(f"first/last step: {step_times[0] * 1000:.1f} / {step_times[-1] * 1000:.1f} ms")
    print(f"peak GPU mem  : {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    reference = model.generate(input_ids, do_sample=False, max_new_tokens=256)
    reference = reference[:, input_ids.shape[1]:]
    print(f"matches HF    : {torch.equal(output_ids, reference)}")
    
    n = min(output_ids.shape[1], reference.shape[1])
    mismatch = (output_ids[0, :n] != reference[0, :n]).nonzero()
    print("lengths       :", output_ids.shape[1], reference.shape[1])
    if len(mismatch):
        i = mismatch[0].item()
        print("first mismatch:", i)
        print("mine          :", repr(tokenizer.decode(output_ids[0, i:i + 5])))
        print("HF            :", repr(tokenizer.decode(reference[0, i:i + 5])))

if __name__ == "__main__":
    main()
