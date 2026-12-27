#!/usr/bin/env python3
"""Run OWQ (github.com/xvyaward/owq, unmodified) and save the result as a Hugging Face checkpoint.

The checkpoint holds dequantized 4-bit weights; the columns OWQ keeps in FP16 are listed in fp16_columns.json for storage
accounting. Differences from OWQ's main.py, all outside the algorithm: Llama, Qwen2.5 and Mistral share OWQ's 'llama' layer
names; the sequence length is fixed; the arguments passed to a decoder layer are detected from the installed transformers.
--match-kvr raises the target bit width by the storage that 8-bit KVR would add. Evaluate with `--backbone dense`."""
import argparse
import json
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--owq-dir', required=True)
ap.add_argument('--model', required=True, help='hub id or local path')
ap.add_argument('--out', required=True, type=Path)
ap.add_argument('--target-bits', type=float, default=4.01)
ap.add_argument('--match-kvr', action='store_true')
ap.add_argument('--sequences', type=int, default=128)
ap.add_argument('--sequence-length', type=int, default=2048)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
if not any(k in a.model.lower() for k in ('llama', 'qwen2', 'mistral')):
    raise SystemExit(f'unsupported model: {a.model}')
out = a.out.resolve()
repo = Path(a.owq_dir).resolve()
sys.path.insert(0, str(repo))
os.chdir(repo)
sys.argv = sys.argv[:1]

import torch
import torch.nn as nn
from transformers import AutoTokenizer

import main as OWQ
from owq.utils import datautils
from owq.utils.misc import find_layers, seed_all
from owq.utils.modelutils import get_hfmodel

WBITS, device = 4, torch.device('cuda:0')
meta = json.loads((repo / 'model_config.json').read_text())['llama']
seed_all(a.seed)
model = get_hfmodel(a.model, torch.float16).eval()
tok = AutoTokenizer.from_pretrained(a.model, use_fast=True)
layers, seen = model.model.layers, {}


class Probe(nn.Module):
    """Records the keyword arguments this transformers version passes to a decoder layer."""

    def __init__(self, module):
        super().__init__()
        self.module, self.attention_type = module, getattr(module, 'attention_type', None)

    def forward(self, x, **kw):
        seen.update(kw)
        raise ValueError


layers[0] = Probe(layers[0])
try:
    model(torch.zeros((1, 8), dtype=torch.long))
except ValueError:
    pass
layers[0] = layers[0].module
if getattr(model.model, 'rotary_emb', None) is not None:
    model.model.rotary_emb.to(device)                # computed once at model level in recent versions
meta['inp_kwargs'] = [k for k in ('attention_mask', 'position_ids', 'position_embeddings') if k in seen]
if set(find_layers(layers[0])) != set(meta['ratios']):
    raise SystemExit(f'layer names differ from the OWQ configuration: {sorted(find_layers(layers[0]))}')
meta['owq_layers'] = {l: True for l in meta['map_layer'].values()}
target = a.target_bits
if a.match_kvr:
    linear = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.startswith(meta['prefix'] + '.')]
    kv = [m for n, m in linear if n.endswith(('.k_proj', '.v_proj'))]
    extra = sum(m.weight.numel() for m in kv) * (8 - WBITS) + 16 * sum(m.weight.shape[0] for m in kv)
    target += extra / sum(m.weight.numel() for _, m in linear)
if int(target) != WBITS:
    raise SystemExit(f'target {target:.4f} must lie in [{WBITS}, {WBITS + 1})')
args = argparse.Namespace(model=a.model, dataset='c4', nsamples=a.sequences, wbits=WBITS, target_bit=target, target_rank=None, tuning='mse',
                          no_frob_norm=False, percdamp=.01, dtype=None, layers=None, seed=a.seed, sym=False, nearest=False, groupsize=-1,
                          act_order=False, true_sequential=False, meta=meta, seqlen=a.sequence_length, recon=True)
before = {n: m.weight.detach().float().cpu().clone() for n, m in find_layers(layers[0]).items()}
quantizers = OWQ.layerwise_quantize(model, datautils.get_c4(a.sequences, a.seed, a.sequence_length, tok, True), device, args)
columns = {n: [int(x) for x in q.out_ids.tolist()] if getattr(q, 'out_ids', None) is not None else [] for n, q in quantizers.items()}
for n, m in find_layers(layers[0]).items():
    w = m.weight.detach().float().cpu()
    dense = torch.ones(w.shape[1], dtype=torch.bool)
    dense[columns[f"{meta['prefix']}.0.{n}"]] = False
    if not torch.isfinite(w).all() or torch.equal(w[:, dense], before[n][:, dense]) or \
            max(torch.unique(r).numel() for r in w[:, dense][:64]) > 2 ** WBITS:
        raise RuntimeError(f'{n} was not quantized to {WBITS} bits')
model.config.use_cache = True
model.save_pretrained(out, safe_serialization=True)
tok.save_pretrained(out)
(out / 'fp16_columns.json').write_text(json.dumps(columns))
modules = dict(model.named_modules())
total = sum(modules[n].weight.numel() for n in columns)
kept = sum(len(c) * modules[n].weight.shape[0] for n, c in columns.items())
print(f'OWQ checkpoint -> {out}; average {(WBITS * (total - kept) + 16 * kept) / total:.4f} bits (target {target:.4f})')
