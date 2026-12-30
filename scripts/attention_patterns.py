#!/usr/bin/env python3
"""Do the attention patterns of an updated model move toward its full-precision parent?

Attention is averaged over heads. "key" statistics also average over query positions; "last" statistics use only the last
query. Each prompt gives one value per statistic (mean or maximum over a range of layers) and values are averaged over
prompts. Writes <out>/<dataset>_attention.csv with every statistic, and prints the eight reported ones with the number that
move closer to the parent than --methods' first entry."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kvr import fixed_choice as F
from kvr.models import cleanup, input_device, load_backbone, load_parent, load_tokenizer
from kvr.projections import ProjectionSwitch, parse_restoration

TOP_K = 16
# statistic -> True when higher means closer to the parent
REPORTED = {'early_mean_key_topk': True, 'middle_mean_key_topk': True, 'last4_mean_last_topk': True, 'late_mean_key_js': False,
            'late_max_key_js': False, 'late_mean_key_l1': False, 'late_mean_key_cosine': False, 'all_mean_last_cosine': False}


def normalize(x):
    x = np.maximum(np.nan_to_num(np.asarray(x, np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    return x / x.sum() if x.sum() > 0 else np.full(x.shape, 1 / max(1, x.size))


def compare(p, q):
    p, q = normalize(p), normalize(q)
    a, b = (np.maximum(x, 1e-12) / np.maximum(x, 1e-12).sum() for x in (p, q))
    m = (a + b) / 2
    k = min(TOP_K, len(p))
    norm = np.linalg.norm(p) * np.linalg.norm(q)
    return dict(js=float((a * np.log(a / m)).sum() / 2 + (b * np.log(b / m)).sum() / 2), l1=float(np.abs(p - q).sum()),
                cosine=float(1 - p @ q / norm) if norm > 1e-12 else 0.0,
                topk=len(set(np.argsort(p)[-k:].tolist()) & set(np.argsort(q)[-k:].tolist())) / k)


def layer_ranges(n):
    t = max(1, n // 3)
    return dict(all=range(n), early=range(t), middle=range(t, min(2 * t, n)), late=range(min(2 * t, n), n), last4=range(max(0, n - 4), n))


@torch.inference_mode()
def patterns(model, tokenizer, prompt, limit):
    enc = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=limit).to(input_device(model))
    out = []
    for a in model(**enc, use_cache=False, output_attentions=True).attentions:
        a = torch.nan_to_num(a[0].float(), nan=0.0, posinf=0.0, neginf=0.0)
        out.append({k: normalize(v.cpu().numpy()).astype(np.float32) for k, v in (('key', a.mean((0, 1))), ('last', a[:, -1].mean(0)))})
    return out


def statistics(parent, updated):
    layers = [{f'{view}_{k}': v for view in ('key', 'last') for k, v in compare(p[view], q[view]).items()} for p, q in zip(parent, updated)]
    return {f'{r}_{f}_{k}': float(getattr(np, f)([layers[i][k] for i in idx]))
            for r, idx in layer_ranges(len(layers)).items() for f in ('mean', 'max') for k in layers[0]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True)
    ap.add_argument('--checkpoint', type=Path, required=True, help='4-bit GPTQ checkpoint')
    ap.add_argument('--methods', default='base,kvr16', help='base and any restoration of evaluate.py')
    ap.add_argument('--datasets', default=','.join(F.MAIN))
    ap.add_argument('--limit', type=int)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    methods = a.methods.split(',')
    plan = {m: parse_restoration(m) for m in methods}
    unknown = [m for m in methods if m != 'base' and plan[m] is None]
    if unknown:
        ap.error(f'unknown methods: {unknown}')
    tok = load_tokenizer(a.model)
    examples = {d: F.load_evaluation(d, a.limit) for d in a.datasets.split(',')}
    fp = load_parent(a.model, attention='eager')
    reference = {d: [patterns(fp, tok, e['prompt'], F.max_length(d)) for e in ex] for d, ex in examples.items()}
    del fp
    cleanup()
    model = load_backbone('gptq', a.model, a.checkpoint, attention='eager')
    switch = ProjectionSwitch(model, load_parent(a.model, device_map='cpu'))
    rows = {d: {} for d in examples}
    for m in methods:
        switch.reset()
        if plan[m]:
            switch.install(plan[m])
        for d, ex in examples.items():
            rows[d][m] = pd.DataFrame([statistics(p, patterns(model, tok, e['prompt'], F.max_length(d))) for p, e in zip(reference[d], ex)]).mean()
    a.out.mkdir(parents=True, exist_ok=True)
    for d, r in rows.items():
        t = pd.DataFrame(r)
        t.to_csv(a.out / f'{d}_attention.csv', index_label='statistic')
        t = t.loc[list(REPORTED)]
        print(f'\n{d}\n{t.round(6).to_string()}')
        for m in methods[1:]:
            print(f'{m}: {sum((t[m][s] > t[methods[0]][s]) if up else (t[m][s] < t[methods[0]][s]) for s, up in REPORTED.items())} of {len(REPORTED)} closer to the parent')


if __name__ == '__main__':
    main()
