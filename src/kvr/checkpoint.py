"""The stored form of KVR: INT8 codes, one scale per output channel, and the parent's biases.

`save_kvr` writes a single safetensors file that is applied to an unchanged 4-bit checkpoint. `merge_gptq` writes a
stand-alone directory in which the 4-bit K/V tensors of a GPTQ checkpoint are dropped and the 8-bit file is added;
its size on disk is the size of the distributed model. Scales are stored in FP16 by default, as in the storage
accounting. The rounding in `projections.round_weight` keeps FP32 scales until the final cast to FP16, so expanded
weights can differ from it in the last FP16 digits; `scale_dtype=torch.float32` reproduces it bit for bit.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import torch
import torch.nn as nn

from .projections import ATTENTION, expand_int8, get_projection, layers_of, module_device, quantize_int8, set_projection

KVR_FILE = 'kvr_int8.safetensors'
_KV_TENSOR = re.compile(r'(^|\.)layers\.\d+\.self_attn\.[kv]_proj\.')


def _name(layer: int, projection: str) -> str:
    return f'model.layers.{layer}.self_attn.{projection}_proj'


@torch.no_grad()
def kvr_tensors(parent, projections: str = 'kv', scale_dtype=torch.float16):
    out = {}
    for i, layer in enumerate(layers_of(parent)):
        for c in projections:
            m = get_projection(layer, ATTENTION[c])
            codes, scale = quantize_int8(m.weight.data)
            out[f'{_name(i, c)}.weight_int8'] = codes.cpu().contiguous()
            out[f'{_name(i, c)}.scale'] = scale.reshape(-1).to(scale_dtype).cpu()
            if m.bias is not None:
                out[f'{_name(i, c)}.bias'] = m.bias.data.to(torch.float16).cpu().clone()
    return out


def save_kvr(parent, path, projections: str = 'kv', scale_dtype=torch.float16) -> int:
    """Returns the size of the written file in bytes."""
    from safetensors.torch import save_file
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(kvr_tensors(parent, projections, scale_dtype), str(path),
              metadata=dict(format='kvr-int8', projections=projections, layers=str(len(layers_of(parent)))))
    return path.stat().st_size


@torch.no_grad()
def apply_kvr(model, path, dtype=None) -> int:
    """Expand the 8-bit weights to dense FP16 layers and install them. Returns the number of replaced projections."""
    from safetensors import safe_open
    dtype = dtype or next(model.get_input_embeddings().parameters()).dtype
    n = 0
    with safe_open(str(path), framework='pt') as f:
        meta, keys = f.metadata() or {}, set(f.keys())
        if meta.get('format') != 'kvr-int8' or int(meta['layers']) != len(layers_of(model)):
            raise RuntimeError(f'{path} does not match this model: {meta}')
        for i, layer in enumerate(layers_of(model)):
            device = module_device(layer.input_layernorm)
            for c in meta['projections']:
                name = _name(i, c)
                codes = f.get_tensor(f'{name}.weight_int8').to(device)
                bias = f.get_tensor(f'{name}.bias') if f'{name}.bias' in keys else None
                new = nn.Linear(codes.shape[1], codes.shape[0], bias=bias is not None, device='meta')
                new.weight = nn.Parameter(expand_int8(codes, f.get_tensor(f'{name}.scale').to(device), dtype), requires_grad=False)
                if bias is not None:
                    new.bias = nn.Parameter(bias.to(device, dtype), requires_grad=False)
                set_projection(layer, ATTENTION[c], new.eval())
                n += 1
    return n


def merge_gptq(gptq_checkpoint, kvr_file, out) -> dict:
    """GPTQ checkpoint without its 4-bit K/V tensors, plus the 8-bit file. Load the result with `load_merged`."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    src, out = Path(gptq_checkpoint), Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    with safe_open(str(kvr_file), framework='pt') as f:
        if (f.metadata() or {}).get('projections') != 'kv':
            raise ValueError('merge_gptq expects a file with key and value projections')
    weight_map, total = {}, 0
    for p in sorted(src.iterdir()):
        if p.suffix == '.safetensors':
            with safe_open(str(p), framework='pt') as f:
                kept = {k: f.get_tensor(k) for k in f.keys() if not _KV_TENSOR.search(k)}
                if kept:
                    save_file(kept, str(out / p.name), metadata=f.metadata() or {'format': 'pt'})
            weight_map.update({k: p.name for k in kept})
            total += sum(t.numel() * t.element_size() for t in kept.values())
        elif p.is_file() and not p.name.endswith('.index.json'):
            shutil.copy2(p, out / p.name)
    if len(set(weight_map.values())) > 1:
        (out / 'model.safetensors.index.json').write_text(json.dumps(dict(metadata=dict(total_size=total), weight_map=weight_map), indent=2))
    shutil.copy2(kvr_file, out / KVR_FILE)
    size = lambda d: sum(p.stat().st_size for p in Path(d).glob('*.safetensors'))
    return dict(gptq_bytes=size(src), merged_bytes=size(out), ratio=size(out) / size(src))


def load_merged(path, device_map='auto', dtype=torch.float16):
    """Load a directory written by `merge_gptq`. Transformers reports the dropped K/V tensors as missing; they are
    replaced here before the model is used."""
    from .models import load_backbone
    model = load_backbone('gptq', '', path, device_map=device_map, dtype=dtype)
    if apply_kvr(model, Path(path) / KVR_FILE) != 2 * len(layers_of(model)):
        raise RuntimeError('incomplete KVR file')
    return model
