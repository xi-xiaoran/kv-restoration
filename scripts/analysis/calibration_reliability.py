#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def ece(records, bins=15):
    conf = np.asarray([float(r["confidence"]) for r in records])
    corr = np.asarray([float(r["correct"]) for r in records])
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = 0.0
    for index in range(bins):
        lo, hi = edges[index], edges[index + 1]
        mask = (conf >= lo) & (
            (conf < hi) if index < bins - 1 else (conf <= hi)
        )
        if mask.any():
            result += float(mask.mean()) * abs(
                float(conf[mask].mean()) - float(corr[mask].mean())
            )
    return float(result)


def brier(records):
    values = []
    for row in records:
        probs = np.asarray(row["probs"], dtype=np.float64)
        onehot = np.zeros_like(probs)
        onehot[int(row["gold_idx"])] = 1.0
        values.append(float(np.square(probs - onehot).sum()))
    return float(np.mean(values))


def write_csv(path: Path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(
        description="Compute ECE, Brier score, and FP-relative reliability gaps."
    )
    ap.add_argument(
        "--manifest",
        required=True,
        help="CSV with model_tag,dataset,method,predictions and fp_predictions columns.",
    )
    ap.add_argument("--output", required=True)
    ap.add_argument("--bins", type=int, default=15)
    args = ap.parse_args()

    rows = []
    with Path(args.manifest).open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    for item in manifest:
        records = read_jsonl(Path(item["predictions"]))
        fp_records = read_jsonl(Path(item["fp_predictions"]))
        if [r["example_id"] for r in records] != [r["example_id"] for r in fp_records]:
            raise RuntimeError(
                f"Prediction alignment mismatch for {item['model_tag']} {item['dataset']}"
            )
        method_ece = ece(records, args.bins)
        fp_ece = ece(fp_records, args.bins)
        method_brier = brier(records)
        fp_brier = brier(fp_records)
        rows.append({
            "model_tag": item["model_tag"],
            "dataset": item["dataset"],
            "method": item["method"],
            "n": len(records),
            "ece": method_ece,
            "brier": method_brier,
            "fp_ece": fp_ece,
            "fp_brier": fp_brier,
            "abs_ece_gap_to_fp": abs(method_ece - fp_ece),
            "abs_brier_gap_to_fp": abs(method_brier - fp_brier),
        })
    write_csv(Path(args.output), rows)


if __name__ == "__main__":
    main()
