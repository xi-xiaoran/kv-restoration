import copy

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM


def tiny(kind='qwen2', seed=0, layers=3):
    torch.manual_seed(seed)
    kw = dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
              max_position_embeddings=256, tie_word_embeddings=False)
    cls, cfg = (Qwen2ForCausalLM, Qwen2Config) if kind == 'qwen2' else (LlamaForCausalLM, LlamaConfig)
    return cls(cfg(**kw)).eval()


def fake_quantize(model, bits=4):
    """A copy whose linear layers hold weights rounded to `bits`, standing in for a quantized backbone."""
    from kvr.projections import PROJECTIONS, get_projection, layers_of, round_weight
    q = copy.deepcopy(model)
    for l in layers_of(q):
        for p in PROJECTIONS:
            m = get_projection(l, p)
            m.weight.data = round_weight(m.weight.data, bits)
    return q
