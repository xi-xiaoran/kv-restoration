#!/usr/bin/env python3
"""Serving time, memory and construction time on one GPU.

Serving: random prompts, 512 input and 128 generated tokens. Prefill is the median of 10 forward passes after 3 warm-up
passes; decoding is (median of 3 generations - prefill) / 128. Peak memory is reported separately for prefill and for the
whole generation. Every method starts from a freshly loaded checkpoint, and projections that a method replaces are freed
before memory is measured, as in a merged checkpoint; LoRC and QERA keep the 4-bit projections they correct. LoRC and QERA ranks are given explicitly (see the
*_info.json files of evaluate.py); their speed does not depend on the values of the factors. Construction (--build): median of 3, parent loaded.
  host   rounding on the CPU, then copying the FP16 weights to the GPU
  device the same rounding on the GPU
  int8   on the GPU, producing the stored codes and scales"""
import argparse
import csv
import gc
import statistics
import time
from pathlib import Path

import torch

from kvr.lorc import LoRCProjection
from kvr.models import BACKBONES, load_backbone, load_parent, load_tokenizer
from kvr.projections import (ATTENTION, PROJECTIONS, ProjectionSwitch, get_projection, layers_of, module_device, parse_restoration,
                             quantize_int8, round_weight, set_projection)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--model', required=True)
ap.add_argument('--backbone', choices=BACKBONES, default='gptq')
ap.add_argument('--checkpoint', type=Path)
ap.add_argument('--methods', default='base,kvr', help='base, restoration names, or lowrank:<rank>')
ap.add_argument('--batch-sizes', default='1')
ap.add_argument('--prompt-length', type=int, default=512)
ap.add_argument('--new-tokens', type=int, default=128)
ap.add_argument('--build', action='store_true')
ap.add_argument('--out', required=True, type=Path)
a = ap.parse_args()
cuda = torch.cuda.is_available()
sync = torch.cuda.synchronize if cuda else (lambda: None)
reset_peak = torch.cuda.reset_peak_memory_stats if cuda else (lambda: None)
peak = torch.cuda.max_memory_allocated if cuda else (lambda: 0)


def timed(f, repeats):
    out = []
    for _ in range(repeats):
        sync()
        t = time.perf_counter()
        f()
        sync()
        out.append(time.perf_counter() - t)
    return statistics.median(out)


@torch.no_grad()
def serve(model, tok, batch):
    dev = module_device(model.get_input_embeddings())
    top = min(tok.vocab_size, 30000)
    ids = torch.randint(min(100, top // 2), top, (batch, a.prompt_length), generator=torch.Generator().manual_seed(0)).to(dev)
    loaded = torch.cuda.memory_allocated() if cuda else 0
    prefill = lambda: model(input_ids=ids, use_cache=False)
    generate = lambda: model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=a.new_tokens, min_new_tokens=a.new_tokens,
                                      do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
    timed(prefill, 3)
    reset_peak()
    p = timed(prefill, 10)
    peak_prefill = peak()
    generate()
    reset_peak()
    g = timed(generate, 3)
    peak_generate = peak()
    return dict(batch=batch, prefill_ms=1e3 * p, decode_ms_per_token=1e3 * max(g - p, 0) / a.new_tokens, loaded_gib=loaded / 2**30,
                peak_prefill_gib=peak_prefill / 2**30, peak_generate_gib=peak_generate / 2**30)


@torch.no_grad()
def build(parent):
    dev = torch.device('cuda' if cuda else 'cpu')
    w = [get_projection(l, ATTENTION[c]).weight.data for l in layers_of(parent) for c in 'kv']
    steps = dict(host=lambda: [round_weight(x).to(dev, torch.float16) for x in w], device=lambda: [round_weight(x.to(dev)) for x in w],
                 int8=lambda: [(c, s.half()) for c, s in (quantize_int8(x.to(dev)) for x in w)])
    out = {}
    for name, f in steps.items():
        f()
        out[f'build_{name}_s'] = timed(f, 3)
    return out


tok, parent = load_tokenizer(a.model), load_parent(a.model, device_map='cpu')
gpu = torch.cuda.get_device_name(0) if cuda else 'cpu'
rows = [dict(model=a.model, method='kvr-build', gpu=gpu, **build(parent))] if a.build else []


def install(model, method):
    """Applies one method. The switch goes out of scope on return, which frees the replaced projections."""
    switch = ProjectionSwitch(model, parent)
    if method.startswith('lowrank:'):
        rank = int(method.split(':')[1])
        for l, lp in zip(layers_of(model), layers_of(parent)):
            for p in PROJECTIONS:
                (o, i), q = get_projection(lp, p).weight.shape, get_projection(l, p)
                zeros = lambda *s: torch.zeros(*s, device=module_device(q), dtype=switch.dtype)
                set_projection(l, p, LoRCProjection(q, zeros(o, rank), zeros(rank, i)).eval())
    elif method != 'base':
        switch.install(parse_restoration(method))


methods = a.methods.split(',')
for m in methods:
    if m != 'base' and not m.startswith('lowrank:') and parse_restoration(m) is None:
        ap.error(f'unknown method {m}')
for m in methods:
    model = load_backbone(a.backbone, a.model, a.checkpoint)
    install(model, m)
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    for b in map(int, a.batch_sizes.split(',')):
        rows.append(dict(model=a.model, method=m, gpu=gpu, **serve(model, tok, b)))
        print(rows[-1], flush=True)
    del model
    gc.collect()
a.out.parent.mkdir(parents=True, exist_ok=True)
with open(a.out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader()
    w.writerows(rows)
