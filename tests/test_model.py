"""Compare my modules with HF's, one at a time, in float32."""
import torch
from transformers import AutoModelForCausalLM

from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
from engine.model import RMSNorm, MLP,DecoderLayer, RotaryEmbedding, apply_rope, Attention,Qwen3,load_hf_weights

torch.manual_seed(0)
hf = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32).eval()
cfg = hf.config


def check(name, mine, ref, atol=1e-5):
    diff = (mine - ref).abs().max().item()
    status = "OK  " if diff < atol else "FAIL"
    print(f"{status} {name:12s} max diff {diff:.2e}")


@torch.inference_mode()
def test_rmsnorm():
    x = torch.randn(1, 10, cfg.hidden_size)
    mine = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
    mine.load_state_dict(hf.model.norm.state_dict())
    check("rmsnorm", mine(x), hf.model.norm(x))


@torch.inference_mode()
def test_mlp():
    x = torch.randn(1, 10, cfg.hidden_size)
    hf_mlp = hf.model.layers[0].mlp
    mine = MLP(cfg.hidden_size, cfg.intermediate_size)
    mine.load_state_dict(hf_mlp.state_dict())
    check("mlp", mine(x), hf_mlp(x))

@torch.inference_mode()
def test_layer():
    seq_len = 12
    rope = RotaryEmbedding(cfg.head_dim, cfg.rope_parameters["rope_theta"])
    cos, sin = rope(torch.arange(seq_len), torch.float32)

    for idx in [0, cfg.num_hidden_layers - 1]:
        hf_layer = hf.model.layers[idx]
        captured = {}

        def hook(module, args, kwargs, output):
            captured["x"] = args[0]       # HF passes hidden_states positionally to a layer
            captured["out"] = output      # a layer returns a plain tensor (not a tuple)

        handle = hf_layer.register_forward_hook(hook, with_kwargs=True)
        hf(torch.randint(0, 1000, (1, seq_len)))
        handle.remove()

        mine = DecoderLayer(cfg)
        mine.load_state_dict(hf_layer.state_dict())
        check(f"layer{idx}", mine(captured["x"], cos, sin), captured["out"], atol=1e-4)

@torch.inference_mode()
def test_rope():
    head_dim = cfg.head_dim
    rope = RotaryEmbedding(head_dim, cfg.rope_parameters["rope_theta"])

    # Positions 0..9 (like prefill) and 300..309 (like decode later in a sequence).
    for start in [0, 300]:
        positions = torch.arange(start, start + 10)
        x = torch.randn(1, cfg.num_attention_heads, 10, head_dim)

        cos, sin = rope(positions, x.dtype)
        hf_cos, hf_sin = hf.model.rotary_emb(x, positions[None])   # HF wants [batch, seq]
        check(f"cos@{start}", cos, hf_cos[0])
        check(f"sin@{start}", sin, hf_sin[0])

        mine = apply_rope(x, cos, sin)
        ref, _ = apply_rotary_pos_emb(x, x, hf_cos, hf_sin)
        check(f"rope@{start}", mine, ref)


@torch.inference_mode()
def test_attention():
    hf_attn = hf.model.layers[0].self_attn
    captured = {}

    def hook(module, args, kwargs, output):
        captured["x"] = kwargs["hidden_states"]   # input to attention, after input_layernorm
        captured["out"] = output[0]               # HF returns (output, weights)

    handle = hf_attn.register_forward_hook(hook, with_kwargs=True)
    seq_len = 12
    hf(torch.randint(0, 1000, (1, seq_len)))      # a normal forward pass fills `captured`
    handle.remove()

    mine = Attention(cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads,
                     cfg.head_dim, cfg.rms_norm_eps)
    mine.load_state_dict(hf_attn.state_dict())
    rope = RotaryEmbedding(cfg.head_dim, cfg.rope_parameters["rope_theta"])
    cos, sin = rope(torch.arange(seq_len), torch.float32)

    # Looser tolerance: HF probably uses a fused attention kernel (SDPA),
    # which sums in a different order than my manual matmuls.
    check("attention", mine(captured["x"], cos, sin), captured["out"], atol=1e-4)

@torch.inference_mode()
def test_full_model():
    seq_len = 12
    ids = torch.randint(0, 1000, (1, seq_len))

    mine = Qwen3(cfg).eval()
    load_hf_weights(mine, hf.state_dict())

    my_logits = mine(ids, torch.arange(seq_len))
    hf_logits = hf(ids).logits

    # After 28 layers, small float32 differences add up, so the tolerance is looser.
    check("logits", my_logits, hf_logits, atol=1e-3)
    same = torch.equal(my_logits.argmax(-1), hf_logits.argmax(-1))
    print(f"{'OK  ' if same else 'FAIL'} argmax       same top token at every position: {same}")


if __name__ == "__main__":
    test_rmsnorm()
    test_mlp()
    test_rope()
    test_attention()
    test_layer()
    test_full_model()