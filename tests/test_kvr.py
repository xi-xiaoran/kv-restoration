import copy

import torch
import torch.nn as nn

from ucq_svd import install_kvr_hard, install_kvr_soft


class Attention(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.q_proj = nn.Linear(4, 4, bias=False)
        self.k_proj = nn.Linear(4, 4, bias=False)
        self.v_proj = nn.Linear(4, 4, bias=False)
        self.o_proj = nn.Linear(4, 4, bias=False)
        nn.init.constant_(self.k_proj.weight, value)
        nn.init.constant_(self.v_proj.weight, value)


class Layer(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.self_attn = Attention(value)


class Backbone(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.layers = nn.ModuleList([Layer(value), Layer(value)])


class Toy(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.model = Backbone(value)


def test_kvr_soft_matches_convex_mixture():
    quant = Toy(1.0)
    donor = Toy(3.0)
    x = torch.ones(1, 1, 4)
    expected_q = quant.model.layers[0].self_attn.k_proj(x)
    expected_f = donor.model.layers[0].self_attn.k_proj(x)
    install_kvr_soft(quant, donor, lam=0.25)
    actual = quant.model.layers[0].self_attn.k_proj(x)
    assert torch.allclose(actual, 0.75 * expected_q + 0.25 * expected_f)


def test_kvr_hard_replaces_only_kv():
    quant = Toy(1.0)
    donor = Toy(3.0)
    q_before = copy.deepcopy(quant.model.layers[0].self_attn.q_proj.state_dict())
    o_before = copy.deepcopy(quant.model.layers[0].self_attn.o_proj.state_dict())
    x = torch.ones(1, 1, 4)
    expected = donor.model.layers[0].self_attn.k_proj(x)
    install_kvr_hard(quant, donor)
    actual = quant.model.layers[0].self_attn.k_proj(x)
    assert torch.allclose(actual, expected)
    assert q_before.keys() == quant.model.layers[0].self_attn.q_proj.state_dict().keys()
    assert o_before.keys() == quant.model.layers[0].self_attn.o_proj.state_dict().keys()
    for key in q_before:
        assert torch.equal(q_before[key], quant.model.layers[0].self_attn.q_proj.state_dict()[key])
    for key in o_before:
        assert torch.equal(o_before[key], quant.model.layers[0].self_attn.o_proj.state_dict()[key])
