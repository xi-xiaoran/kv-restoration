"""Restoring attention projections of a quantized model from its full-precision parent.

KVR replaces the 4-bit key and value projections of every decoder layer with 8-bit copies of the parent weights:
one signed code per weight and one positive scale per output channel, zero offset. The copies are expanded to FP16
when the model is loaded, so the forward pass runs ordinary dense layers. `Restoration` describes this update and
the controls around it (other projections, bit widths, layers, interpolation); `ProjectionSwitch` installs one on a
loaded model and can put the original modules back.
"""
from __future__ import annotations

import copy
import gc
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

Path = Tuple[str, str]
ATTENTION: Dict[str, Path] = {c: ('self_attn', f'{c}_proj') for c in 'qkvo'}
MLP: Dict[str, Path] = {c: ('mlp', f'{c}_proj') for c in ('gate', 'up', 'down')}
PROJECTIONS: Tuple[Path, ...] = tuple(ATTENTION.values()) + tuple(MLP.values())
SCOPES = ('all', 'early', 'middle', 'late', 'last4')


def layers_of(model):
    return model.model.layers


def get_projection(layer, path: Path):
    return getattr(getattr(layer, path[0]), path[1])


def set_projection(layer, path: Path, module):
    setattr(getattr(layer, path[0]), path[1], module)


def module_device(module) -> torch.device:
    for t in list(module.parameters()) + list(module.buffers()):
        if t.device.type != 'meta':
            return t.device
    raise RuntimeError('module has no materialized tensor')


def tensor_bytes(module) -> int:
    seen, total = set(), 0
    for t in list(module.parameters()) + list(module.buffers()):
        if id(t) not in seen:
            seen.add(id(t))
            total += t.numel() * t.element_size()
    return total


# ---------------------------------------------------------------- rounding
def channel_scale(weight: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Largest magnitude of each output channel divided by 2^(bits-1)-1, FP32, shape [out, 1]."""
    return (weight.float().abs().amax(dim=1, keepdim=True) / float(2 ** (bits - 1) - 1)).clamp_min(1e-12)


def round_weight(weight: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Symmetric per-output-channel quantize-dequantize, returned in the dtype of `weight`."""
    q = float(2 ** (bits - 1) - 1)
    w, scale = weight.float(), channel_scale(weight, bits)
    return (torch.round(w / scale).clamp(-q, q) * scale).to(weight.dtype)


def quantize_int8(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stored form: INT8 codes [out, in] and FP32 scales [out, 1]."""
    scale = channel_scale(weight, 8)
    return torch.round(weight.float() / scale).clamp(-127, 127).to(torch.int8), scale


def expand_int8(codes: torch.Tensor, scale: torch.Tensor, dtype=torch.float16) -> torch.Tensor:
    return (codes.float() * scale.float().reshape(-1, 1)).to(dtype)


# ---------------------------------------------------------------- what to restore
@dataclass(frozen=True)
class Restoration:
    """`projections`: letters of 'qkvo'. `bits`: 16 keeps the FP16 parent weight. `strength` < 1 adds the parent
    path to the quantized path, (1 - strength) * quantized(x) + strength * parent(x); 1 replaces the module.
    `control`: whole matrices chosen under the FP16 parameter budget of K+V instead of `projections`,
    'random<seed>' (over Q, O and the MLP) or 'late_mlp' (last layers first)."""
    projections: str = 'kv'
    bits: int = 8
    scope: str = 'all'
    strength: float = 1.0
    control: str = ''


INT8_KV = Restoration()
_SPEC = re.compile(r'(int(?P<bits>\d+)|fp16|mix(?P<strength>[\d.]+)):(?P<projections>[a-z0-9_]+)(@(?P<scope>\w+))?')


def parse_restoration(name: str) -> Optional[Restoration]:
    """'kvr', 'kvr16', or '<weights>:<projections>[@<scope>]' with weights int<N> | fp16 | mix<strength> and
    projections a subset of qkvo, random<seed> or late_mlp. Returns None for names that are not restorations."""
    if name == 'kvr':
        return INT8_KV
    if name == 'kvr16':
        return Restoration(bits=16)
    m = _SPEC.fullmatch(name)
    if not m:
        return None
    p, scope = m['projections'], m['scope'] or 'all'
    kw = dict(bits=int(m['bits'] or 16), strength=float(m['strength'] or 1.0), scope=scope)
    if not 2 <= kw['bits'] <= 16 or not 0 <= kw['strength'] <= 1 or scope not in SCOPES:
        raise ValueError(f'invalid restoration {name!r}')
    if re.fullmatch(r'random\d+|late_mlp', p):
        if scope != 'all':
            raise ValueError(f'{name!r}: budget controls choose their own layers')
        return Restoration(projections='', control=p, **kw)
    if set(p) - set('qkvo') or len(set(p)) != len(p):
        raise ValueError(f'invalid projections in {name!r}')
    return Restoration(projections=p, **kw)


def scope_layers(n: int, scope: str) -> range:
    third = max(1, n // 3)
    return {'all': range(n), 'early': range(third), 'middle': range(third, min(2 * third, n)),
            'late': range(min(2 * third, n), n), 'last4': range(max(0, n - 4), n)}[scope]


def _parameters(module) -> int:
    return sum(p.numel() for p in module.parameters())


def budget_control(parent, control: str) -> List[Tuple[int, Path]]:
    """Greedy selection of whole matrices whose parameter count stays within that of all K and V projections."""
    layers = layers_of(parent)
    size = lambda item: _parameters(get_projection(layers[item[0]], item[1]))
    budget = sum(size((i, ATTENTION[c])) for i in range(len(layers)) for c in 'kv')
    if control == 'late_mlp':
        pool = [(i, MLP[c]) for i in reversed(range(len(layers))) for c in ('down', 'up', 'gate')]
    else:
        pool = [(i, p) for i in range(len(layers)) for p in PROJECTIONS if p not in (ATTENTION['k'], ATTENTION['v'])]
        pool.sort(key=lambda t: f'model.layers.{t[0]}.{t[1][0]}.{t[1][1]}')
        random.Random(int(control[len('random'):])).shuffle(pool)
    chosen, used = [], 0
    for item in pool:
        n = size(item)
        if used + n <= budget:
            chosen.append(item)
            used += n
    return chosen


def targets(parent, r: Restoration) -> List[Tuple[int, Path]]:
    if r.control:
        return budget_control(parent, r.control)
    return [(i, ATTENTION[c]) for i in scope_layers(len(layers_of(parent)), r.scope) for c in 'qkvo' if c in r.projections]


# ---------------------------------------------------------------- installing
class InterpolatedProjection(nn.Module):
    """(1 - strength) * quantized(x) + strength * parent(x). Used for analysis; KVR itself replaces the module."""

    def __init__(self, quantized: nn.Module, parent: nn.Module, strength: float):
        super().__init__()
        self.quantized, self.parent, self.strength = quantized, parent, float(strength)

    def forward(self, x):
        yq, yp = self.quantized(x), self.parent(x)
        return (1.0 - self.strength) * yq + self.strength * yp.to(device=yq.device, dtype=yq.dtype)


def restored_module(parent: nn.Linear, bits: int, device, dtype) -> nn.Linear:
    new = copy.deepcopy(parent)
    if bits < 16:
        new.weight.data = round_weight(new.weight.data, bits)
    new = new.to(device=device, dtype=dtype).eval()
    for p in new.parameters():
        p.requires_grad_(False)
    return new


class ProjectionSwitch:
    """Installs restorations on `model` from `parent` (kept on CPU) and restores the original modules."""

    def __init__(self, model, parent):
        self.model, self.parent = model, parent
        if len(layers_of(model)) != len(layers_of(parent)):
            raise RuntimeError('quantized model and parent have different layer counts')
        self.dtype = next(model.get_input_embeddings().parameters()).dtype
        self.original = [{p: get_projection(l, p) for p in PROJECTIONS} for l in layers_of(model)]

    @torch.no_grad()
    def install(self, r: Restoration) -> int:
        self.reset()
        chosen = targets(self.parent, r)
        for i, path in chosen:
            old = self.original[i][path]
            new = restored_module(get_projection(layers_of(self.parent)[i], path), r.bits, module_device(old), self.dtype)
            if r.strength < 1:
                new = InterpolatedProjection(old, new, r.strength).eval()
            set_projection(layers_of(self.model)[i], path, new)
        gc.collect()
        return len(chosen)

    def reset(self):
        for layer, mods in zip(layers_of(self.model), self.original):
            for path, module in mods.items():
                set_projection(layer, path, module)

    def storage(self, r: Restoration) -> Dict[str, int]:
        """Exact tensor bytes of the update. A replacement drops the quantized matrices; an interpolation keeps them.
        Below 16 bits each weight takes `bits` bits plus one FP16 scale per output channel; biases stay FP16."""
        removed = stored = 0
        for i, path in targets(self.parent, r):
            m = get_projection(layers_of(self.parent)[i], path)
            bias = 0 if m.bias is None else 2 * m.bias.numel()
            stored += bias + (2 * m.weight.numel() if r.bits == 16 else
                              (m.weight.numel() * r.bits + 7) // 8 + 2 * m.weight.shape[0])
            if r.strength == 1:
                removed += tensor_bytes(self.original[i][path])
        return dict(removed_bytes=removed, stored_bytes=stored, added_bytes=stored - removed)
