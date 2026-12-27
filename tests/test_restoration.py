import pytest
import torch
from helpers import fake_quantize, tiny

from kvr import INT8_KV, ProjectionSwitch, Restoration, expand_int8, quantize_int8, round_weight
from kvr.checkpoint import apply_kvr, save_kvr
from kvr.projections import ATTENTION, PROJECTIONS, get_projection, layers_of, parse_restoration, scope_layers, targets

X = torch.randint(0, 128, (2, 24), generator=torch.Generator().manual_seed(1))


def weights(model):
    return [{p: get_projection(l, p).weight.detach().clone() for p in PROJECTIONS} for l in layers_of(model)]


def test_rounding_uses_one_symmetric_scale_per_output_channel():
    w = torch.randn(16, 40) * torch.logspace(-3, 1, 16)[:, None]
    r = round_weight(w)
    step = w.abs().amax(1) / 127
    assert ((r - w).abs().amax(1) <= step / 2 * (1 + 1e-4)).all()
    codes, scale = quantize_int8(w)
    assert codes.dtype == torch.int8 and codes.min() >= -127 and (codes.abs().amax(1) == 127).all() and (scale > 0).all()
    assert torch.equal(expand_int8(codes, scale, torch.float32), r)
    assert torch.equal(round_weight(torch.zeros(2, 3)), torch.zeros(2, 3))


@pytest.mark.parametrize('kind', ['qwen2', 'llama'])
def test_kvr_changes_only_keys_and_values(kind):
    parent = tiny(kind)
    model = fake_quantize(parent)
    before, fp = weights(model), weights(parent)
    logits = model(X).logits
    switch = ProjectionSwitch(model, parent)
    assert switch.install(INT8_KV) == 2 * len(before)
    for b, f, now in zip(before, fp, weights(model)):
        for p in PROJECTIONS:
            assert torch.equal(now[p], round_weight(f[p]) if p in (ATTENTION['k'], ATTENTION['v']) else b[p])
    assert not torch.equal(model(X).logits, logits)
    switch.reset()
    assert torch.equal(model(X).logits, logits)


def test_restoring_everything_at_fp16_recovers_attention():
    parent = tiny()
    model = fake_quantize(parent)
    ProjectionSwitch(model, parent).install(Restoration('qkvo', 16))
    h, pos = torch.randn(1, 8, 32), torch.arange(8)[None]
    a, b = (m.model.layers[0].self_attn(h, position_embeddings=m.model.rotary_emb(h, pos), attention_mask=None)[0] for m in (model, parent))
    assert torch.equal(a, b)


def test_interpolation_mixes_outputs():
    parent = tiny()
    model = fake_quantize(parent)
    q, p = model.model.layers[1].self_attn.v_proj, parent.model.layers[1].self_attn.v_proj
    x = torch.randn(3, 32)
    expected = 0.25 * q(x) + 0.75 * p(x)
    ProjectionSwitch(model, parent).install(parse_restoration('mix0.75:kv'))
    assert torch.allclose(model.model.layers[1].self_attn.v_proj(x), expected)


def test_names_scopes_and_budget_controls():
    assert parse_restoration('kvr') == INT8_KV and parse_restoration('kvr16') == Restoration(bits=16)
    assert parse_restoration('int5:kv') == Restoration('kv', 5) and parse_restoration('base') is None
    assert parse_restoration('mix0.25:k@early') == Restoration('k', 16, 'early', 0.25)
    for bad in ('int8:kx', 'fp16:kk', 'mix1.5:kv', 'int8:kv@first'):
        with pytest.raises(ValueError):
            parse_restoration(bad)
    assert [list(scope_layers(10, s)) for s in ('early', 'middle', 'late', 'last4')] == [[0, 1, 2], [3, 4, 5], [6, 7, 8, 9], [6, 7, 8, 9]]
    parent = tiny(layers=6)
    size = lambda items: sum(sum(t.numel() for t in get_projection(layers_of(parent)[i], p).parameters()) for i, p in items)
    budget = size(targets(parent, INT8_KV))
    for name in ('fp16:random0', 'fp16:random1', 'fp16:late_mlp'):
        chosen = targets(parent, parse_restoration(name))
        assert 0 < size(chosen) <= budget and not {p for _, p in chosen} & {ATTENTION['k'], ATTENTION['v']}
    assert targets(parent, parse_restoration('fp16:random0')) != targets(parent, parse_restoration('fp16:random1'))


@pytest.mark.parametrize('kind', ['qwen2', 'llama'])
def test_saved_file_reproduces_the_in_memory_update(kind, tmp_path):
    parent = tiny(kind).half()
    a, b = fake_quantize(parent), fake_quantize(parent)
    ProjectionSwitch(a, parent).install(INT8_KV)
    size = save_kvr(parent, tmp_path / 'x.safetensors', scale_dtype=torch.float32)
    assert apply_kvr(b, tmp_path / 'x.safetensors') == 6
    for x, y in zip(weights(a), weights(b)):
        assert all(torch.equal(x[p], y[p]) for p in PROJECTIONS)
    save_kvr(parent, tmp_path / 'y.safetensors')
    apply_kvr(b, tmp_path / 'y.safetensors')
    for x, y in zip(weights(a), weights(b)):
        for p in (ATTENTION['k'], ATTENTION['v']):
            assert (x[p].float() - y[p].float()).abs().max() <= 2e-3 * x[p].float().abs().max()
    stored = ProjectionSwitch(a, parent).storage(INT8_KV)['stored_bytes']
    assert stored <= (tmp_path / 'y.safetensors').stat().st_size <= stored + 4096 < size + 4096
    with pytest.raises(RuntimeError):
        apply_kvr(tiny(kind, layers=2), tmp_path / 'y.safetensors')
