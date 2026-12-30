"""Model list, tokenizers and loaders."""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import torch

MODELS = {
    'qwen25_05b': 'Qwen/Qwen2.5-0.5B-Instruct', 'qwen25_1p5b': 'Qwen/Qwen2.5-1.5B-Instruct',
    'qwen25_3b': 'Qwen/Qwen2.5-3B-Instruct', 'qwen25_7b': 'Qwen/Qwen2.5-7B-Instruct',
    'qwen25_14b': 'Qwen/Qwen2.5-14B-Instruct',
    'llama32_1b': 'meta-llama/Llama-3.2-1B-Instruct', 'llama32_3b': 'meta-llama/Llama-3.2-3B-Instruct',
    'llama31_8b': 'meta-llama/Llama-3.1-8B-Instruct',
    'mistral_7b': 'mistralai/Mistral-7B-Instruct-v0.3', 'mistral_nemo_12b': 'mistralai/Mistral-Nemo-Instruct-2407',
    'qwen15_7b': 'Qwen/Qwen1.5-7B-Chat',            # independent key and value heads
}
PRIMARY = tuple(m for m in MODELS if m != 'qwen15_7b')
LARGE = ('qwen25_7b', 'qwen25_14b', 'llama31_8b', 'mistral_7b', 'mistral_nemo_12b')
BACKBONES = ('gptq', 'awq', 'nf4', 'dense')         # dense: BoA / OWQ checkpoints holding dequantized 4-bit weights


def resolve(model: str) -> str:
    """Short name from MODELS, or a Hugging Face id / local path unchanged."""
    return MODELS.get(model, model)


def load_tokenizer(model: str, padding_side: str = 'right'):
    from transformers import AutoTokenizer
    source, kw = resolve(model), dict(use_fast=True)
    if 'nemo' in source.lower():
        try:
            tok = AutoTokenizer.from_pretrained(source, fix_mistral_regex=True, **kw)
        except TypeError:                            # transformers without this option
            tok = AutoTokenizer.from_pretrained(source, **kw)
    else:
        tok = AutoTokenizer.from_pretrained(source, **kw)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = padding_side
    return tok


def load_parent(model: str, device_map='auto', dtype=torch.float16, attention=None):
    """attention='eager' is needed to read attention weights."""
    from transformers import AutoModelForCausalLM
    kw = dict(attn_implementation=attention) if attention else {}
    return AutoModelForCausalLM.from_pretrained(resolve(model), torch_dtype=dtype, device_map=device_map,
                                                low_cpu_mem_usage=True, **kw).eval()


def set_gptq_kernel(checkpoint) -> None:
    """All reported GPTQ results use the Triton kernel. KVR_GPTQ_BACKEND selects another one, e.g. torch on a CPU."""
    path = Path(checkpoint) / 'config.json'
    cfg = json.loads(path.read_text(encoding='utf-8'))
    q = cfg.get('quantization_config')
    if isinstance(q, dict) and q.get('quant_method') == 'gptq':
        q.update(backend=os.environ.get('KVR_GPTQ_BACKEND', 'triton'), use_exllama=False)
        q.pop('exllama_config', None)
        path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf-8')


def load_backbone(kind: str, model: str, checkpoint=None, device_map='auto', dtype=torch.float16, attention=None):
    from transformers import AutoModelForCausalLM
    kw = dict(device_map=device_map, low_cpu_mem_usage=True, torch_dtype=dtype)
    if attention:
        kw['attn_implementation'] = attention
    if kind == 'nf4':                                # quantized while loading, no checkpoint
        from transformers import BitsAndBytesConfig
        cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16,
                                 bnb_4bit_use_double_quant=False)
        return AutoModelForCausalLM.from_pretrained(resolve(model), quantization_config=cfg, **kw).eval()
    if checkpoint is None:
        raise ValueError(f'backbone {kind!r} needs a checkpoint')
    if kind == 'awq':
        from awq import AutoAWQForCausalLM
        return AutoAWQForCausalLM.from_quantized(str(checkpoint), safetensors=True, fuse_layers=False,
                                                 device_map=device_map).model.eval()
    if kind == 'gptq':
        set_gptq_kernel(checkpoint)
    elif kind != 'dense':
        raise ValueError(kind)
    return AutoModelForCausalLM.from_pretrained(str(checkpoint), **kw).eval()


def input_device(model) -> torch.device:
    return next(p.device for p in model.parameters() if p.device.type != 'meta')


def cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
