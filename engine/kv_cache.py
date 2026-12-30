"""contiguous KV cache :a single preallocated k and v tensor for all layer"""
import torch

class KVCache:
    """store k and v(after rope and before GQA repeat) for every past
    token
    k,v=[layers,batch,kv_heads,max_tokens,head_dim]

    
    """

    def __init__(self,num_layers,num_kv_heads,head_dim,max_tokens,
                 batch=1,dtype=torch.bfloat16,device="cuda"):
        shape=(num_layers,batch,num_kv_heads,max_tokens,head_dim)
        self.k=torch.zeros(shape,dtype=dtype,device=device)
        self.v=torch.zeros(shape,dtype=dtype,device=device)
        self.max_tokens=max_tokens
        self.length=0 #tokens stored so far
        

    def reset(self):
        #no need to zero the tensors as nothing past 'length' is read
        self.length=0

    def update(self,layer,k_new,v_new):
        """write layers new kv into slots[length,length+n]
        and return all kv for this layer so far
        [batch,kvheads,length+n,head_dim]"""

        start=self.length
        end=start+ k_new.shape[2]
        if end>self.max_tokens:
            raise ValueError(f"KV cache full:need {end} slots,only have {self.max_tokens}")
        self.k[layer, :, :, start:end] = k_new
        self.v[layer, :, :, start:end] = v_new
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]



    def advance(self,n):
        """called once per forward pass,after all new n tokens have
        been written for all layers"""
        self.length+=n