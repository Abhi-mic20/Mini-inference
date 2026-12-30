import torch
import torch.nn as nn
import torch.nn.functional as F
from engine.kv_cache import KVCache


class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * weight, over the last dimension.

    Unlike LayerNorm, it doesn't subtract the mean and has no bias:
    it only rescales each vector to unit root-mean-square, then applies
    a learned per-channel scale.
    """


    def __init__(self,dim,eps):
        super().__init__()
        self.eps=eps
        self.weight=nn.Parameter(torch.ones(dim))

    def forward(self,x):
        input_dtype=x.dtype
        x=x.float()

        #sq and avg in float 32
        mean_sq=x.pow(2).mean(dim=-1,keepdim=True)
        x=x*torch.rsqrt(mean_sq+ self.eps) #rsqrt=1/sqrt
        #cast before scaling as in bf16 rounding changes
        return self.weight *x.to(input_dtype)


class MLP(nn.Module):
    """SwiGLU feed-forward: down(silu(gate(x)) * up(x)).

    gate and up both widen 1024 -> 3072. silu(gate) acts as a soft,
    learned on/off switch for each channel of up. down projects back to 1024.
    """

    def __init__(self,hidden_size,intermediate_size):
        super().__init__()
        self.gate_proj=nn.Linear(hidden_size,intermediate_size,bias=False)
        self.up_proj=nn.Linear(hidden_size,intermediate_size,bias=False)
        self.down_proj=nn.Linear(intermediate_size,hidden_size,bias=False)
    
    def forward(self,x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class RotaryEmbedding(nn.Module):
    "builds the cos/sin table for rope"

    def __init__(self,head_dim,theta):
        super().__init__()
        #one freq per pair:64 values for head dim 128

        inv__freq=1.0/(theta**(torch.arange(0,head_dim,2,dtype=torch.float32)/head_dim))

        self.register_buffer("inv_freq",inv__freq,persistent=False)

    def forward(self,positions,dtype):
         """positions: [seq] or [batch, seq] (ints). Returns cos, sin: [..., seq, head_dim]."""

         #angles must be float32 as bf16 cant represent integrs above 256"

         angles=positions.float()[...,None]*self.inv_freq
         angles=torch.cat([angles,angles],dim=-1)

         return angles.cos().to(dtype),angles.sin().to(dtype)

def rotate_half(x):
            """[x1, x2] -> [-x2, x1], where x1 and x2 are the first and second halves of the last dim."""
            half=x.shape[-1]//2
            x1,x2=x[...,:half],x[...,half:]
            return torch.cat([-x2,x1],dim=-1)


def apply_rope(x,cos,sin):
    """x: [batch, heads, seq, head_dim]. cos/sin: [seq, head_dim] or [batch, seq, head_dim]."""
    if cos.dim()==3:
                cos,sin=cos[:,None],sin[:,None]
    return x*cos + rotate_half(x) * sin
         


class Attention(nn.Module):
     "grouped query causal self attention with QK-norm and rope"

     def __init__(self,hidden_size,num_heads,num_kv_heads,head_dim,eps):
          super().__init__()
          self.num_heads=num_heads
          self.num_kv_heads=num_kv_heads
          self.head_dim=head_dim


          self.q_proj=nn.Linear(hidden_size,num_heads*head_dim,bias=False)
          self.k_proj=nn.Linear(hidden_size,num_kv_heads*head_dim,bias=False)
          self.v_proj=nn.Linear(hidden_size,num_kv_heads*head_dim,bias=False)
          self.o_proj=nn.Linear(num_heads*head_dim,hidden_size,bias=False)

          # QK-norm: one RMSNorm over each head's 128 dims (shared across heads).
          self.q_norm=RMSNorm(head_dim,eps)
          self.k_norm=RMSNorm(head_dim,eps)

     def forward(self,x,cos,sin,cache=None,layer_idx=None):
          batch,seq_len, _ =x.shape

          #project and split into heads  [batch,seq,heads,headdim]
          q=self.q_proj(x).view(batch,seq_len,self.num_heads,self.head_dim)
          k=self.k_proj(x).view(batch,seq_len,self.num_kv_heads,self.head_dim)
          v=self.v_proj(x).view(batch,seq_len,self.num_kv_heads,self.head_dim)


          #qk norm(normalises the last dim),then moves heads

          q=self.q_norm(q).transpose(1,2)
          k=self.k_norm(k).transpose(1,2)
          v=v.transpose(1,2)

          #rope on only q and k.v carries content,not position
          q=apply_rope(q,cos,sin)
          k=apply_rope(k,cos,sin)

          #kv cache :store the steps K/V(after rope,before gqa),and 
          #get back k/v for all tokens so far.Inprefill all tokens are prompt
          #in decode,its every cachedtoken pls new one
          if cache is not None:
               k,v=cache.update(layer_idx,k,v)

          #GQA:each kv head serves 2 q head
          n_rep=self.num_heads//self.num_kv_heads
          k=k.repeat_interleave(n_rep,dim=1)
          v=v.repeat_interleave(n_rep,dim=1)

          #scores:how much each query attendds to each key,scaled by 1/sqrt(headdim)
          #so that softmax doesnr saturate [batch,heads,q_len,k_len]
          
          scores=(q @ k.transpose(-2,-1))* self.head_dim**-0.5

          #causal mask-query may only see keys 0..i,mask=True above diag
          #the offset k_len-q_len makes this work when tjere are only a 
          #few new queries and many cached keys(new queries form last psoiton)
          

          q_len,k_len=scores.shape[-2:]
          mask=torch.ones(q_len,k_len,dtype=torch.bool,device=
                          x.device).triu(diagonal=k_len-q_len+1)
          scores=scores.masked_fill(mask,float("-inf"))


          #softmax in float32(sums of exps lose precision in bf16,then back)
          
          probs=torch.softmax(scores.float(),dim=-1).to(q.dtype)


          out=probs @ v
          out=out.transpose(1,2).reshape(batch,seq_len,self.num_heads*self.head_dim)

          return self.o_proj(out)


class DecoderLayer(nn.Module):
     "one transformer block:pre norm attn and prenorm mlp"

     def __init__(self,cfg):
          super().__init__()
          self.input_layernorm=RMSNorm(cfg.hidden_size,cfg.rms_norm_eps)
          self.self_attn=Attention(cfg.hidden_size,cfg.num_attention_heads,
                                   cfg.num_key_value_heads,cfg.head_dim,cfg.rms_norm_eps)
          self.post_attention_layernorm=RMSNorm(cfg.hidden_size,cfg.rms_norm_eps)

          self.mlp=MLP(cfg.hidden_size,cfg.intermediate_size)

     def forward(self,x,cos,sin,cache=None,layer_idx=None):
          x=x+ self.self_attn(self.input_layernorm(x),cos,sin,cache,layer_idx)
          x=x+self.mlp(self.post_attention_layernorm(x))
          return x
          
class Qwen3(nn.Module):
     "qwen causal lm embedding-28 decoder layer"

     def __init__(self, cfg):
          super().__init__()
          self.embed_tokens=nn.Embedding(cfg.vocab_size,cfg.hidden_size)
          self.layers=nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
          self.norm=RMSNorm(cfg.hidden_size,cfg.rms_norm_eps)
          self.rotary_emb=RotaryEmbedding(cfg.head_dim,cfg.rope_parameters['rope_theta'])
          self.cfg=cfg

     def forward(self,input_ids,positions,cache=None):
          """
          input ids:[batch,seq],positions:[seq].
          with a cache,input_id holds only new token(
          the whole prompt in prefill and one token in decode)
          """
          x=self.embed_tokens(input_ids)
          cos,sin=self.rotary_emb(positions,x.dtype)
          for i,layer in enumerate(self.layers):
               x=layer(x,cos,sin,cache,i)
          if cache is not None:
               cache.advance(input_ids.shape[1])
               #after all layers wrote same slot
          x=self.norm(x)
          #tied lmhead:score each vocab token by its dot product with the hidden state
          # reusing the embedding matrix
          return x @ self.embed_tokens.weight.T

     def new_cache(self,max_tokens,batch=1):
          """a kv cache sized for this model with models dtype and device"""
          p=next(self.parameters())
          return KVCache(self.cfg.num_hidden_layers,self.cfg
                         .num_key_value_heads,self.cfg.head_dim,max_tokens,batch
                         ,p.dtype,p.device)


def load_hf_weights(model,hf_state_dict):
     """copy hf weights into model.HF keys look exactly like mine except the model
     prefix.lm head is tied so its skipped"""

     state={
          k.removeprefix("model."):v
          for k,v in hf_state_dict.items()
          if k!= "lm_head.weight"
     } 
     model.load_state_dict(state)
     

