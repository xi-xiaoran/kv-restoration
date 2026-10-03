#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

METHODS = [
    "fp_reference",
    "gptq4_taskrandom",
    "kvr_soft_lam0p75",
    "kvr_hard_lam1",
]
METRICS = [
    "accuracy",
    "answer_flip_rate",
    "correctness_flip_rate",
    "mean_token_edit_distance_to_fp",
    "mean_token_prefix_agreement_to_fp",
    "mean_fp_trajectory_gen_js",
    "mean_fp_trajectory_abs_nll_gap",
    "mean_fp_trajectory_abs_logprob_shift",
    "mean_fp_trajectory_argmax_flip_rate",
]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def finite_mean(values):
    values = [float(x) for x in values if x is not None and np.isfinite(float(x))]
    return float(np.mean(values)) if values else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generation-root", required=True)
    ap.add_argument("--models", required=True, help="Comma-separated model tags.")
    ap.add_argument("--large-models", default="", help="Comma-separated 7B+ model tags.")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    root = Path(args.generation_root)
    models = [x.strip() for x in args.models.split(",") if x.strip()]
    large = {x.strip() for x in args.large_models.split(",") if x.strip()}
    rows = []
    for model in models:
        for method in METHODS:
            path = root / "raw" / model / method / "SUMMARY.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            row = load_json(path)
            rows.append({
                "model_tag": model,
                "is_7bplus": model in large,
                "method": method,
                **{metric: row.get(metric, float("nan")) for metric in METRICS},
            })

    out = Path(args.output_dir)
    write_csv(out / "generation_per_model_method.csv", rows)
    scope_rows = []
    for scope, allowed in [("ALL", set(models)), ("7B+", large)]:
        for method in METHODS:
            selected = [
                row for row in rows
                if row["model_tag"] in allowed and row["method"] == method
            ]
            scope_rows.append({
                "scope": scope,
                "method": method,
                "n_models": len(selected),
                **{
                    metric: finite_mean(row[metric] for row in selected)
                    for metric in METRICS
                },
            })
    write_csv(out / "generation_scope_summary.csv", scope_rows)


if __name__ == "__main__":
    main()
