import torch
from transformers import AutoModelForCausalLM


model=AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B",dtype=torch.bfloat16)

print("module tree")
print(model)

print('config')
print(model.config)

print("layer 0 weight")
for name,p in model.model.layers[0].named_parameters():
    
        print(f"{name:40s}{tuple(p.shape)}")

print("everything outside the layers")
for name, p in model.named_parameters():
    if ".layers." not in name:
        print(f"{name:40s} {tuple(p.shape)}")


print("is lm head shared with the embedding")
print(model.lm_head.weight.data_ptr()==model.model.embed_tokens.weight.data_ptr())

