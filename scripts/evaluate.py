#!/usr/bin/env python3
"""Fidelity of a quantized model and of its updates to the full-precision parent on fixed-choice benchmarks.

--methods is a comma-separated list:
  base                      the quantized checkpoint
  kvr | kvr16               K and V restored at 8 bits (KVR) or at FP16 (KVR-16)
  int8:v  int8:vo  int5:kv  fp16:qo   other projections or bit widths, <weights>:<projections>
  mix0.75:kv@late           interpolation of quantized and parent projections (analysis only); optional layer range
                            all | early | middle | late | last4
  fp16:random0 | fp16:late_mlp        whole matrices outside K/V within the FP16 volume of K+V
  lorc:r8 | lorc:scaled     LoRC at rank 8, or at the rank whose bytes are closest to those KVR adds
  qera-exact | qera-approx  QERA at the matched budget; qera-exact:2x doubles it. Needs --qera-calibration, or
                            --qera-tokens (a torch file with a list of token tensors) for the backbone's own data
Writes <out>/<dataset>/{parent,<method>}.jsonl with one record per example, and <datasets>_{summary.csv,info.json}.
Existing parent predictions are reused, so one --out per model can hold several checkpoints through --tag."""
import argparse
import copy
import csv
import json
import re
from pathlib import Path

import torch

from kvr import fixed_choice as F
from kvr.checkpoint import apply_kvr
from kvr.metrics import fidelity
from kvr.models import BACKBONES, cleanup, load_backbone, load_parent, load_tokenizer
from kvr.projections import INT8_KV, ProjectionSwitch, layers_of, parse_restoration, tensor_bytes

LORC = re.compile(r'lorc:(?:r(\d+)|scaled)')
QERA = re.compile(r'qera-(exact|approx)(?::(\d+)x)?')


def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]


def write_jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    tmp.rename(p)


def kvr_added_bytes(kind, switch, checkpoint):
    """Bytes KVR adds. Packed checkpoints: exact tensor sizes. NF4 and dense (BoA / OWQ) weights: nominal 4 bits per
    K/V weight, with the columns OWQ keeps in FP16 counted at 16 bits."""
    s = switch.storage(INT8_KV)
    if kind in ('gptq', 'awq'):
        return s['added_bytes']
    weights = outputs = kept = 0
    columns = {}
    if kind == 'dense' and (Path(checkpoint) / 'fp16_columns.json').exists():
        columns = json.loads((Path(checkpoint) / 'fp16_columns.json').read_text())
    for i, l in enumerate(layers_of(switch.parent)):
        for c in 'kv':
            w = getattr(l.self_attn, f'{c}_proj').weight
            weights, outputs = weights + w.numel(), outputs + w.shape[0]
            kept += len(columns.get(f'model.layers.{i}.self_attn.{c}_proj', [])) * w.shape[0]
    return round(weights + 2 * outputs - ((weights - kept) / 2 + 2 * kept))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True)
    ap.add_argument('--backbone', choices=BACKBONES, default='gptq')
    ap.add_argument('--checkpoint', type=Path)
    ap.add_argument('--methods', default='base,kvr')
    ap.add_argument('--datasets', default=','.join(F.MAIN))
    ap.add_argument('--kvr-file', type=Path, help='evaluate a file written by build_kvr.py as method "kvr-file"')
    ap.add_argument('--qera-calibration', type=Path)
    ap.add_argument('--qera-tokens', type=Path)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--tag', default='', help='prefix of the method names in the output, e.g. gptq-c4')
    ap.add_argument('--out', required=True, type=Path)
    a = ap.parse_args()

    methods, datasets = [m for m in a.methods.split(',') if m], a.datasets.split(',')
    plan = {m: parse_restoration(m) for m in methods}
    lorc = {m: LORC.fullmatch(m) for m in methods if LORC.fullmatch(m)}
    qera = {m: QERA.fullmatch(m) for m in methods if QERA.fullmatch(m)}
    unknown = [m for m in methods if m != 'base' and plan[m] is None and m not in lorc and m not in qera]
    if unknown:
        ap.error(f'unknown methods: {unknown}')
    if a.backbone == 'awq' and any(r and (r.control or set(r.projections) - set('kv')) for r in plan.values()):
        ap.error('on AWQ only K and V are aligned with the rescaled inputs')
    if qera and (a.qera_calibration is None) == (a.qera_tokens is None):
        ap.error('QERA needs either --qera-calibration or --qera-tokens')

    tok = load_tokenizer(a.model)
    examples = {d: F.load_evaluation(d, a.limit) for d in datasets}
    parent_rows, missing = {}, []
    for d in datasets:
        p = a.out / d / 'parent.jsonl'
        if p.exists() and [r['example_id'] for r in read_jsonl(p)] == [e['id'] for e in examples[d]]:
            parent_rows[d] = read_jsonl(p)
        else:
            missing.append(d)
    if missing:
        fp = load_parent(a.model)
        for d in missing:
            parent_rows[d] = F.predict(fp, tok, examples[d], f'parent {d}')
            write_jsonl(a.out / d / 'parent.jsonl', parent_rows[d])
        del fp
        cleanup()

    model = load_backbone(a.backbone, a.model, a.checkpoint)
    parent = load_parent(a.model, device_map='cpu')
    info = dict(model=a.model, backbone=a.backbone, methods={}, model_tensor_bytes=tensor_bytes(model))
    if a.checkpoint:
        info['checkpoint_bytes'] = sum(p.stat().st_size for p in a.checkpoint.glob('*.safetensors'))
    aligned = None
    if a.backbone == 'awq':
        from kvr.awq import check_rescaling, parent_weights, rescale_parent
        raw = [(copy.deepcopy(l.self_attn.k_proj), copy.deepcopy(l.self_attn.v_proj)) for l in layers_of(parent)]
        rescale_parent(model, parent)
        check_rescaling(model, parent, raw)
        if lorc or qera:
            aligned, _ = parent_weights(model, parent, raw, a.checkpoint / 'awq_scales.pt')
    switch = ProjectionSwitch(model, parent)
    updates = {}
    if lorc or qera:
        budget = kvr_added_bytes(a.backbone, switch, a.checkpoint)
        info['kvr_added_bytes'] = budget
    if lorc:
        from kvr import lorc as L
        sizes = L.sums(parent)
        rank = {m: int(g[1]) if g[1] else L.matched_rank(sizes, budget) for m, g in lorc.items()}
        s = L.LoRCSwitch(model, parent, max(rank.values()), parent=aligned)
        for m, r in rank.items():
            updates[m] = (s, (r,))
            info['methods'][m] = dict(rank=r, added_bytes=L.lorc_bytes(sizes, r), build=s.stats)
    if qera:
        from kvr import lorc as L, qera as Q
        size = L.sums(parent)['sum_in_out']
        cfg = {m: (g[1], Q.matched_rank(size, budget * int(g[2] or 1))) for m, g in qera.items()}
        texts = [r['text'] for r in read_jsonl(a.qera_calibration)] if a.qera_calibration else None
        ids = torch.load(a.qera_tokens) if a.qera_tokens else None
        s = Q.QERASwitch(model, parent, tok, texts, 1024, max(r for _, r in cfg.values()), parent=aligned, ids=ids)
        for m, (variant, r) in cfg.items():
            updates[m] = (s, (variant, r))
            info['methods'][m] = dict(rank=r, added_bytes=Q.qera_bytes(size, r), build=s.stats)

    summary = []

    def evaluate(name):
        name = f'{a.tag}_{name}' if a.tag else name
        for d in datasets:
            rows = F.predict(model, tok, examples[d], f'{name} {d}')
            write_jsonl(a.out / d / f'{name.replace(":", "-")}.jsonl', rows)
            summary.append(dict(model=a.model, dataset=d, method=name, **fidelity(rows, parent_rows[d])))
            print({k: round(v, 5) if isinstance(v, float) else v for k, v in list(summary[-1].items())[:8]}, flush=True)

    for m in methods:
        switch.reset()
        if plan[m]:
            switch.install(plan[m])
            info['methods'][m] = switch.storage(plan[m])
        elif m in updates:
            updates[m][0].install(*updates[m][1])
        evaluate(m)
        switch.reset()
    if a.kvr_file:
        apply_kvr(model, a.kvr_file)
        evaluate('kvr-file')

    stem = '_'.join([a.tag] * bool(a.tag) + datasets)
    with open(a.out / f'{stem}_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    (a.out / f'{stem}_info.json').write_text(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
