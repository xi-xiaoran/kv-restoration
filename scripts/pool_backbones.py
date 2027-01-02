#!/usr/bin/env python3
"""Paired comparisons for each quantizer and pooled over quantizers.

  pool_backbones.py --tables GPTQ-Task=tables/gptq/per_cell.csv AWQ=tables/awq/per_cell.csv ... --out tables/pooled
Each table is the per_cell.csv that summarize.py writes for one quantizer. Differences are other method - reference, so
positive values favor the reference on JS and Flip. They are averaged over datasets within each model; the pooled rows then
average them over the quantizers that have the method. Intervals resample models. The paper's table uses unrounded values for
GPTQ-Task and per-model means rounded to four decimals for the other quantizers (--round GPTQ-C4 AWQ NF4 BoA OWQ). Writes
  paired.csv         one row per quantizer, and pooled over all of them
  leave_one_out.csv  the pooled rows again without each quantizer in turn
  relative.csv       reduction of each metric by the reference over `base` in percent: ratio of means with its interval, and the
                     mean of the per-model reductions; all models and the 7B+ group"""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

from kvr.models import LARGE

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--tables', nargs='+', required=True, metavar='NAME=CSV')
ap.add_argument('--reference', default='kvr')
ap.add_argument('--metrics', default='js,flip')
ap.add_argument('--round', nargs='*', default=[], metavar='NAME', help='quantizers whose per-model means are rounded to four decimals')
ap.add_argument('--draws', type=int, default=20000)
ap.add_argument('--seed', type=int, default=1729)
ap.add_argument('--out', required=True, type=Path)
a = ap.parse_args()
t = pd.concat([pd.read_csv(f).assign(backbone=name) for name, f in (x.split('=', 1) for x in a.tables)], ignore_index=True)
names, metrics = list(dict.fromkeys(t.backbone)), a.metrics.split(',')
if a.reference not in set(t.method):
    ap.error(f'no rows for reference {a.reference!r}')


def model_means(metric):
    """(backbone, model) x method: means over datasets. Every method must cover the same datasets as the reference."""
    m = t.pivot_table(index=['backbone', 'model', 'dataset'], columns='method', values=metric)
    for (b, k), g in m.groupby(level=[0, 1]):
        n = g.notna().sum()
        if ((n > 0) & (n != n[a.reference])).any():
            raise SystemExit(f'{b}, {k}: methods cover different datasets')
    m = m.groupby(level=[0, 1]).mean()
    rounded = m.index.get_level_values('backbone').isin(a.round)
    m[rounded] = m[rounded].round(4)
    return m


def resample(x):
    """Means of `draws` resamples of the rows of x."""
    r = random.Random(a.seed)
    return x[[r.choices(range(len(x)), k=len(x)) for _ in range(a.draws)]].mean(1)


def in_order(models):
    """Alphabetical with qwen25_1p5b read as 1.5B. The order fixes which models a seed draws."""
    return sorted(models, key=lambda x: x.replace('p5b', '.5b'))


def compare(metric, m, other, keep, label):
    d = (m[other] - m[a.reference]).dropna()
    d = d[d.index.get_level_values('backbone').isin(keep)]
    if d.empty:
        return []
    used = d.index.get_level_values('backbone').nunique()
    per_model = d.groupby(level='model').agg(['mean', 'size'])
    if (per_model['size'] != used).any():
        raise SystemExit(f'{label}, {other}: some models are missing for some quantizers')
    x = per_model['mean'].loc[in_order(per_model.index)].to_numpy()
    lo, hi = np.percentile(resample(x), [2.5, 97.5])
    return [dict(backbones=label, n_backbones=used, metric=metric, other=other, mean=x.mean(), ci_low=lo, ci_high=hi, models=len(x),
                 reference_lower=int((x.round(9) > 0).sum()))]


def relative(metric, m):
    out = []
    for b in names:
        for group in ('all', '7B+'):
            x = m.loc[b][['base', a.reference]].dropna()
            x = x if group == 'all' else x[x.index.isin(LARGE)]
            if x.empty:
                continue
            v = x.loc[in_order(x.index)].to_numpy()
            s = resample(v)
            lo, hi = np.percentile(100 * (1 - s[:, 1] / s[:, 0]), [2.5, 97.5])
            out.append(dict(backbone=b, group=group, metric=metric, models=len(v), reduction_of_means=100 * (1 - v[:, 1].mean() / v[:, 0].mean()),
                            ci_low=lo, ci_high=hi, mean_of_reductions=100 * (1 - v[:, 1] / v[:, 0]).mean(),
                            reference_lower=int((v[:, 1] < v[:, 0]).sum())))
    return out


paired, loo, rel = [], [], []
for metric in metrics:
    m = model_means(metric)
    others = [c for c in m.columns if c != a.reference]
    for other in others:
        for b in names:
            paired += compare(metric, m, other, [b], b)
        if len(names) > 1:
            paired += compare(metric, m, other, names, 'pooled')
            for b in names:
                loo += compare(metric, m, other, [n for n in names if n != b], f'without {b}')
    if 'base' in m:
        rel += relative(metric, m)
a.out.mkdir(parents=True, exist_ok=True)
for name, rows in (('paired', paired), ('leave_one_out', loo), ('relative', rel)):
    pd.DataFrame(rows).to_csv(a.out / f'{name}.csv', index=False)
    print(f'\n{name}\n' + pd.DataFrame(rows).round(5).to_string(index=False))
