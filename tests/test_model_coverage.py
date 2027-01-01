"""Offline architecture tests; random tiny configs, never pretrained downloads."""
import copy
import pytest
import torch
from torch import nn
import transformers as hf
from dream_subspace import (
    collect_layer_bos_bases, discover_decoder_projections, get_decoder_layers,
    load_dreamsplit_2bit, pack_model_dreamsplit_2bit, quantize_model_dream,
    save_dreamsplit_2bit, RealPacked2BitLinear,
)
from transformers.pytorch_utils import Conv1D

class Tok:
    bos_token_id = 1
    eos_token_id = 2

COMMON = dict(vocab_size=97, hidden_size=32, intermediate_size=64,
              num_hidden_layers=1, num_attention_heads=4,
              max_position_embeddings=64, bos_token_id=1, eos_token_id=2, pad_token_id=0)
FAMILIES = [
    ("Llama", {"num_key_value_heads": 2}),
    ("Mistral", {"num_key_value_heads": 2, "sliding_window": 32}),
    ("Qwen3", {"num_key_value_heads": 2, "head_dim": 8}),
    ("Gemma2", {"num_key_value_heads": 2, "head_dim": 8, "sliding_window": 32}),
    ("Phi3", {"num_key_value_heads": 2, "original_max_position_embeddings": 64}),
    ("Olmo2", {"num_key_value_heads": 2}),
    ("OPT", {"ffn_dim": 64, "word_embed_proj_dim": 32}),
    ("GPTNeoX", {"rotary_pct": 0.5}),
    ("Falcon", {"num_kv_heads": 1}),
    ("Bloom", {}),
]

@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(old)

def tiny(family, extra=None):
    torch.manual_seed(64)
    if family == "GPT2":
        cfg = hf.GPT2Config(vocab_size=97, n_embd=32, n_layer=1, n_head=4,
                            n_positions=64, bos_token_id=1, eos_token_id=2, pad_token_id=0)
        return hf.GPT2LMHeadModel(cfg).eval()
    cls = getattr(hf, family + "Config", None)
    model_cls = getattr(hf, family + "ForCausalLM", None)
    if cls is None or model_cls is None:
        pytest.skip(f"{family} not exposed by installed transformers")
    cfg = cls(**{**COMMON, **(extra or {})})
    return model_cls(cfg).eval()

@pytest.mark.parametrize("family,extra", FAMILIES)
def test_cross_family_discovery_basis_and_quantization(family, extra):
    model = tiny(family, extra)
    assert len(get_decoder_layers(model)) == 1
    targets = discover_decoder_projections(model, min_dim=16)
    assert targets and all(isinstance(m, nn.Linear) for m in targets.values())
    key = next(iter(targets))
    basis = collect_layer_bos_bases(model, [torch.tensor([1,3,4,5])],
                                    {key: targets[key]}, rank=4, max_tokens=4)
    assert basis[key].U.shape[0] == targets[key].in_features
    assert torch.isfinite(basis[key].U).all()
    before = targets[key].weight.detach().clone()
    quantize_model_dream(model, Tok(), bits=3, group_size=16, n_dreams=2,
                         seq_len=5, batch_size=2, min_dim=16)
    assert not torch.equal(before, targets[key].weight)
    assert torch.isfinite(model(torch.tensor([[1,3,4]])).logits).all()

@pytest.mark.parametrize("family,extra", [("GPT2", {}), *FAMILIES])
def test_cross_family_packed_roundtrip(family, extra, tmp_path):
    model = tiny(family, extra)
    skeleton = copy.deepcopy(model)
    pack_model_dreamsplit_2bit(model, Tok(), rank=4, group_size=16, n_dreams=2,
                             seq_len=5, batch_size=2, min_dim=16)
    assert any(isinstance(m, RealPacked2BitLinear) for m in model.modules())
    ids = torch.tensor([[1,3,4]])
    expected = model(ids).logits
    assert torch.isfinite(expected).all()
    path = tmp_path / "packed.pt"
    save_dreamsplit_2bit(model, path)
    loaded = load_dreamsplit_2bit(skeleton, path)
    torch.testing.assert_close(loaded(ids).logits, expected)

def test_gpt2_fake_quant_preserves_checkpoint_layout(tmp_path):
    model = tiny("GPT2")
    targets = discover_decoder_projections(model, min_dim=16, include_conv1d=True)
    assert targets and all(isinstance(m, Conv1D) for m in targets.values())
    before = {k: m.weight.detach().clone() for k,m in targets.items()}
    quantize_model_dream(model, Tok(), bits=3, group_size=16,n_dreams=2,
                        seq_len=5, batch_size=2,min_dim=16)
    assert any(not torch.equal(before[k], m.weight) for k,m in targets.items())
    assert all(m.weight.shape == before[k].shape for k,m in targets.items())
    torch.save(model.state_dict(), tmp_path / "state.pt")
    reloaded = tiny("GPT2")
    reloaded.load_state_dict(torch.load(tmp_path / "state.pt", weights_only=True), strict=True)
    ids=torch.tensor([[1,3,4]])
    torch.testing.assert_close(reloaded(ids).logits,model(ids).logits)

def test_custom_decoder_path_and_exclude_router():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp=nn.ModuleDict({"gate":nn.Linear(16,16),"dense":nn.Linear(16,16)})
    model=nn.Module()
    model.custom=nn.ModuleList([Block()])
    assert get_decoder_layers(model, "custom") is model.custom
    assert list(discover_decoder_projections(model, layer_path="custom",min_dim=1))==["custom.0.mlp.dense"]
    with pytest.raises(ValueError, match="layer_path"):
        get_decoder_layers(model)


def test_conv1d_nullspace_and_walk():
    from dream_subspace import (NullspaceOptimizerWrapper, attach_nullspace_gradient_hooks,
                       DreamWalkContext, BatchedDreamWalkContext, projection_weight)
    m=Conv1D(24,16)
    u=torch.linalg.qr(torch.randn(16,4)).Q
    original=projection_weight(m).detach().clone()
    hook=attach_nullspace_gradient_hooks({"c":m},{"c":u})
    x=torch.randn(2,3,16)
    m(x).sum().backward()
    assert (m.weight.grad.T @ u).abs().max() < 1e-5
    hook[0].remove()
    opt=NullspaceOptimizerWrapper(torch.optim.AdamW(m.parameters(),lr=.03),
                                  {"c":m},{"c":u})
    opt.step()
    assert ((projection_weight(m)-original) @ u).abs().max() < 1e-5
    w=m.weight.detach().clone()
    y=m(x).detach().clone()
    with DreamWalkContext({"c":m},{"c":u},seed=12):
        assert ((m.weight.T-w.T)@u).abs().max()<1e-5
        assert not torch.equal(m(x),y)
    assert torch.equal(m.weight,w)
    with BatchedDreamWalkContext({"c":m},{"c":u},rank=4,seed=12):
        assert not torch.equal(m(x),y)
    assert torch.equal(m.weight,w)
