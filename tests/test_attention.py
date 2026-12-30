import importlib.util
from pathlib import Path

import numpy as np
import pytest

from helpers import fake_quantize, tiny
from kvr.projections import ProjectionSwitch, parse_restoration

spec = importlib.util.spec_from_file_location('attention_patterns', Path(__file__).parents[1] / 'scripts/attention_patterns.py')
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


class Tokenizer:
    def __call__(self, prompt, **kw):
        import torch
        from transformers import BatchEncoding
        return BatchEncoding(dict(input_ids=torch.tensor([[ord(c) % 128 for c in prompt]])))


def test_compare():
    same = A.compare([.2, .3, .5], [.2, .3, .5])
    assert same['js'] == pytest.approx(0, abs=1e-12) and same['l1'] == 0 and same['topk'] == 1 and same['cosine'] == pytest.approx(0, abs=1e-12)
    assert A.compare([1, 0], [0, 1])['js'] == pytest.approx(np.log(2), abs=1e-6)
    r = A.layer_ranges(32)
    assert [len(r[k]) for k in ('all', 'early', 'middle', 'late', 'last4')] == [32, 10, 10, 12, 4]


def test_statistics_on_a_model():
    parent = tiny(layers=6)
    for m in (parent,):
        m.set_attn_implementation('eager') if hasattr(m, 'set_attn_implementation') else setattr(m.config, '_attn_implementation', 'eager')
    model = fake_quantize(parent, 3)
    tok, prompt = Tokenizer(), 'a prompt with more than sixteen tokens'
    ref = A.patterns(parent, tok, prompt, 64)
    assert A.statistics(ref, ref)['all_mean_key_js'] == pytest.approx(0, abs=1e-12)
    base = A.statistics(ref, A.patterns(model, tok, prompt, 64))
    assert set(A.REPORTED) <= set(base) and base['late_mean_key_js'] > 0
    s = ProjectionSwitch(model, parent)
    s.install(parse_restoration('fp16:qkvo'))
    assert A.statistics(ref, A.patterns(model, tok, prompt, 64)) != base
