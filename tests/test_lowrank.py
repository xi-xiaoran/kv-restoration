import pytest
import torch
from helpers import fake_quantize, tiny

from kvr import lorc, qera
from kvr.projections import PROJECTIONS, get_projection, layers_of


def setup(bits=4):
    parent = tiny()
    return parent, fake_quantize(parent, bits)


def error(model, parent):
    x = torch.randint(0, 128, (4, 32), generator=torch.Generator().manual_seed(3))
    return float((model(x).logits - parent(x).logits).norm())


@torch.no_grad()
def test_weights_are_read_from_the_forward_pass():
    _, model = setup()
    for p in PROJECTIONS:
        m = get_projection(layers_of(model)[0], p)
        w, b = lorc.dequant_weight(m, m.in_features, torch.float32, chunk=7)
        assert torch.allclose(w, m.weight, atol=1e-6) and (m.bias is None or torch.allclose(b, m.bias))


@torch.no_grad()
def test_lorc_correction_shrinks_the_weight_error():
    parent, model = setup()
    base = error(model, parent)
    s = lorc.LoRCSwitch(model, parent, 16, log=lambda *_: None)
    x, p = torch.randn(5, 32), ('self_attn', 'q_proj')
    fp = get_projection(layers_of(parent)[0], p)
    residual = []
    for r in (1, 8, 16):
        s.install(r)
        residual.append(float((get_projection(layers_of(model)[0], p)(x) - fp(x)).norm()))
    assert residual[0] > residual[1] > residual[2]
    assert error(model, parent) < base
    s.reset()
    assert error(model, parent) == base


@torch.no_grad()
@pytest.mark.parametrize('variant', ['exact', 'approx'])
def test_qera_full_rank_recovers_keys_and_values(variant):
    parent, model = setup()
    base = error(model, parent)
    ids = [torch.randint(0, 128, (1, 64), generator=torch.Generator().manual_seed(i)) for i in range(8)]
    s = qera.QERASwitch(model, parent, None, None, 64, 16, log=lambda *_: None, ids=ids)
    s.install(variant, 16)          # K and V are 16 x 32 matrices
    x = torch.randn(5, 32)
    for c in 'kv':
        a, b = (get_projection(l, ('self_attn', f'{c}_proj'))(x) for l in (layers_of(model)[1], layers_of(parent)[1]))
        assert torch.allclose(a, b, atol=2e-3)
    assert error(model, parent) < base


def test_matched_ranks_are_the_closest():
    parent, _ = setup()
    sizes = lorc.sums(parent)
    for budget in (5000, 20000, 50000):
        r = lorc.matched_rank(sizes, budget)
        gap = lambda k: abs(lorc.lorc_bytes(sizes, k) - budget)
        assert r == 1 or gap(r) <= min(gap(r - 1), gap(r + 1))
        r = qera.matched_rank(sizes['sum_in_out'], budget)
        gap = lambda k: abs(qera.qera_bytes(sizes['sum_in_out'], k) - budget)
        assert r == 1 or gap(r) <= min(gap(r - 1), gap(r + 1))
