"""Fidelity to the parent, selective prediction and calibration, computed from per-example records."""
from __future__ import annotations

import math
import random
from typing import Dict, Sequence

import numpy as np

COVERAGE = (0.70, 0.80, 0.90)


def js_divergence(p, q) -> float:
    """Jensen-Shannon divergence in nats; probabilities are floored at 1e-12 and renormalized."""
    p, q = np.maximum(np.asarray(p, np.float64), 1e-12), np.maximum(np.asarray(q, np.float64), 1e-12)
    if p.shape != q.shape:
        raise ValueError(f'different numbers of candidates: {p.shape} vs {q.shape}')
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def align(rows: Sequence[dict], parent: Sequence[dict]) -> None:
    if [(r['example_id'], r['gold_idx']) for r in rows] != [(r['example_id'], r['gold_idx']) for r in parent]:
        raise RuntimeError('predictions and parent predictions do not cover the same examples in the same order')


def ece(rows: Sequence[dict], bins: int = 15) -> float:
    conf, corr = np.array([r['confidence'] for r in rows], float), np.array([r['correct'] for r in rows], float)
    edges, total = np.linspace(0, 1, bins + 1), 0.0
    for i in range(bins):
        m = (conf >= edges[i]) & ((conf < edges[i + 1]) if i < bins - 1 else (conf <= edges[i + 1]))
        if m.any():
            total += m.mean() * abs(conf[m].mean() - corr[m].mean())
    return float(total)


def brier(rows: Sequence[dict]) -> float:
    return float(np.mean([sum((p - (i == r['gold_idx'])) ** 2 for i, p in enumerate(r['probs'])) for r in rows]))


def fidelity(rows: Sequence[dict], parent: Sequence[dict]) -> Dict[str, float]:
    align(rows, parent)
    mean = lambda f: float(np.mean([f(r, p) for r, p in zip(rows, parent)]))
    out = dict(n=len(rows), accuracy=mean(lambda r, p: r['correct']), parent_accuracy=mean(lambda r, p: p['correct']),
               js=mean(lambda r, p: js_divergence(r['probs'], p['probs'])),
               flip=mean(lambda r, p: r['pred_idx'] != p['pred_idx']),
               correctness_flip=mean(lambda r, p: r['correct'] != p['correct']),
               correct_to_incorrect=mean(lambda r, p: p['correct'] and not r['correct']),
               incorrect_to_correct=mean(lambda r, p: r['correct'] and not p['correct']))
    for k in ('confidence', 'margin', 'entropy', 'p_gold', 'nll'):
        out[f'abs_shift_{k}'] = mean(lambda r, p: abs(r[k] - p[k]))
    return out


def _selective(rows: Sequence[dict]):
    order = sorted(rows, key=lambda r: (-float(r['confidence']), str(r['example_id'])))
    n = len(order)
    risk = np.cumsum([1 - int(r['correct']) for r in order]) / np.arange(1, n + 1)
    accepted = {c: {r['example_id'] for r in order[:math.ceil(c * n)]} for c in COVERAGE}
    return float(risk.mean()), {c: float(risk[math.ceil(c * n) - 1]) for c in COVERAGE}, accepted


def selective(rows: Sequence[dict], parent: Sequence[dict]) -> Dict[str, float]:
    """Examples are accepted by decreasing confidence. AURC averages the risk over all coverages."""
    align(rows, parent)
    a, risk, acc = _selective(rows)
    pa, prisk, pacc = _selective(parent)
    out = dict(aurc=a, parent_aurc=pa, abs_aurc_gap=abs(a - pa), ece=ece(rows), parent_ece=ece(parent), brier=brier(rows),
               parent_brier=brier(parent))
    out.update(abs_ece_gap=abs(out['ece'] - out['parent_ece']), abs_brier_gap=abs(out['brier'] - out['parent_brier']))
    for c in COVERAGE:
        k = int(round(100 * c))
        out[f'jaccard_{k}'] = len(acc[c] & pacc[c]) / len(acc[c] | pacc[c])
        out[f'abs_risk_gap_{k}'] = abs(risk[c] - prisk[c])
    for k in ('jaccard', 'abs_risk_gap'):
        out[f'{k}_mean'] = float(np.mean([out[f'{k}_{int(round(100 * c))}'] for c in COVERAGE]))
    return out


def paired_bootstrap(differences: Sequence[float], draws: int = 20000, seed: int = 1729) -> Dict[str, float]:
    """Mean of per-model differences with a 95% percentile interval, resampling models with replacement."""
    x = np.asarray(differences, float)
    r = random.Random(seed)
    d = x[[[r.randrange(len(x)) for _ in x] for _ in range(draws)]].mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return dict(mean=float(x.mean()), ci_low=float(lo), ci_high=float(hi), models=len(x))
