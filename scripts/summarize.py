#!/usr/bin/env python3
"""Combine evaluate.py outputs of several models.

  summarize.py --runs out/* [--reference kvr] --out tables/
Each argument of --runs is an --out directory of evaluate.py (one per model). Writes per_cell.csv (fidelity, selective
prediction and calibration for every model, dataset and method), means.csv (all models and the 7B+ group) and paired.csv:
differences reference - other method, averaged over datasets within each model, with 95% intervals from resampling models."""
import argparse
import json
from pathlib import Path

import pandas as pd

from kvr.metrics import fidelity, paired_bootstrap, selective
from kvr.models import LARGE

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--runs', nargs='+', required=True, type=Path)
ap.add_argument('--reference', default='kvr')
ap.add_argument('--metrics', default='js,flip,accuracy')
ap.add_argument('--draws', type=int, default=20000)
ap.add_argument('--seed', type=int, default=1729)
ap.add_argument('--out', required=True, type=Path)
a = ap.parse_args()
read = lambda p: [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
rows = []
for run in a.runs:
    for d in sorted(p for p in run.iterdir() if (p / 'parent.jsonl').exists()):
        parent = read(d / 'parent.jsonl')
        for f in sorted(d.glob('*.jsonl')):
            if f.stem != 'parent':
                r = read(f)
                rows.append(dict(model=run.name, dataset=d.name, method=f.stem, **fidelity(r, parent), **selective(r, parent)))
if not rows:
    raise SystemExit('no predictions found')
t = pd.DataFrame(rows)
a.out.mkdir(parents=True, exist_ok=True)
t.to_csv(a.out / 'per_cell.csv', index=False)
numeric = [c for c in t.columns if c not in ('model', 'dataset', 'method')]
groups = {'all': t, '7B+': t[t.model.isin(LARGE)]}
means = pd.concat([g.groupby('method')[numeric].mean().assign(models=g.groupby('method').model.nunique(), group=k) for k, g in groups.items() if len(g)])
means.to_csv(a.out / 'means.csv')
paired = []
for k, g in groups.items():
    for metric in a.metrics.split(','):
        m = g.pivot_table(index=['model', 'dataset'], columns='method', values=metric)
        if a.reference not in m:
            continue
        for other in [c for c in m.columns if c != a.reference]:
            diff = (m[a.reference] - m[other]).dropna().groupby(level=0).mean()
            if len(diff):
                paired.append(dict(group=k, metric=metric, difference=f'{a.reference} - {other}', **paired_bootstrap(diff, a.draws, a.seed),
                                   models_reference_lower=int((diff < 0).sum())))
pd.DataFrame(paired).to_csv(a.out / 'paired.csv', index=False)
print(means[['js', 'flip', 'accuracy', 'jaccard_mean', 'abs_aurc_gap', 'abs_ece_gap', 'models', 'group']].round(4).to_string())
