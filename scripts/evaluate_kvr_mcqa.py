#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch

from ucq_svd.common import (
    install_kvr_hard,
    install_kvr_soft,
    load_fp_model,
    load_quant_model,
    write_json,
    write_jsonl,
)


def load_mcqa_module():
    path = Path(__file__).resolve().parent / "evaluate_mcqa.py"
    spec = importlib.util.spec_from_file_location("ucq_mcqa_eval", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cleanup(*objects):
    for obj in objects:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def js_divergence(p, q):
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = np.maximum(p, 1e-12)
    q = np.maximum(q, 1e-12)
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(
        0.5 * np.sum(p * np.log(p / m))
        + 0.5 * np.sum(q * np.log(q / m))
    )


def summarize(rows, fp_rows, compute_ece):
    n = len(rows)
    if n == 0 or len(fp_rows) != n:
        raise RuntimeError("Prediction rows are empty or misaligned.")
    for row, fp in zip(rows, fp_rows):
        if row["example_id"] != fp["example_id"]:
            raise RuntimeError("FP/method example alignment mismatch.")

    base = {
        "n": n,
        "accuracy": float(np.mean([r["correct"] for r in rows])),
        "mean_confidence": float(np.mean([r["confidence"] for r in rows])),
        "mean_margin": float(np.mean([r["margin"] for r in rows])),
        "mean_entropy": float(np.mean([r["entropy"] for r in rows])),
        "mean_nll": float(np.mean([r["nll"] for r in rows])),
        "mean_brier": float(np.mean([r["brier"] for r in rows])),
        "ece_15": float(compute_ece(rows, 15)),
    }
    base.update({
        "prediction_flip_rate": float(np.mean([
            int(r["pred_idx"] != fp["pred_idx"])
            for r, fp in zip(rows, fp_rows)
        ])),
        "correctness_flip_rate": float(np.mean([
            int(r["correct"] != fp["correct"])
            for r, fp in zip(rows, fp_rows)
        ])),
        "mean_prob_js": float(np.mean([
            js_divergence(r["probs"], fp["probs"])
            for r, fp in zip(rows, fp_rows)
        ])),
        "mean_abs_confidence_shift": float(np.mean([
            abs(r["confidence"] - fp["confidence"])
            for r, fp in zip(rows, fp_rows)
        ])),
        "mean_abs_margin_shift": float(np.mean([
            abs(r["margin"] - fp["margin"])
            for r, fp in zip(rows, fp_rows)
        ])),
        "mean_abs_entropy_shift": float(np.mean([
            abs(r["entropy"] - fp["entropy"])
            for r, fp in zip(rows, fp_rows)
        ])),
        "mean_abs_nll_shift": float(np.mean([
            abs(r["nll"] - fp["nll"])
            for r, fp in zip(rows, fp_rows)
        ])),
        "mean_abs_pgold_shift": float(np.mean([
            abs(r["p_gold"] - fp["p_gold"])
            for r, fp in zip(rows, fp_rows)
        ])),
    })
    base["behavior_drift_score"] = float(np.mean([
        base["prediction_flip_rate"],
        base["correctness_flip_rate"],
        base["mean_prob_js"],
        base["mean_abs_confidence_shift"],
        base["mean_abs_margin_shift"],
        base["mean_abs_entropy_shift"],
        min(base["mean_abs_nll_shift"], 5.0) / 5.0,
    ]))
    return base


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Evaluate GPTQ, KVR-Soft, or KVR-Hard on the three main fixed-choice tasks."
    )
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument(
        "--dataset",
        required=True,
        choices=["arc_challenge", "truthfulqa", "squad2_answerability"],
    )
    ap.add_argument("--quant-checkpoint", required=True)
    ap.add_argument(
        "--method",
        required=True,
        choices=["gptq4", "kvr_soft", "kvr_hard"],
    )
    ap.add_argument("--lambda-value", type=float, default=0.75)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()

    M = load_mcqa_module()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    samples = M.load_samples(
        args.dataset,
        args.split,
        args.max_samples,
        args.seed,
        args.balanced,
    )
    tokenizer = M.load_tokenizer(args.model_id, args.model_tag)

    fp_model = load_fp_model(args.model_id)
    fp_records = []
    for index, sample in enumerate(samples):
        fp_records.append(
            M.score_sample(fp_model, tokenizer, sample, args.max_length)
        )
        if args.log_every > 0 and (index + 1) % args.log_every == 0:
            print(f"FP {index + 1}/{len(samples)}", flush=True)
    cleanup(fp_model)

    quant_model = load_quant_model(Path(args.quant_checkpoint))
    patch_meta = {
        "method_family": "gptq4",
        "lambda": 0.0,
        "n_replaced_modules": 0,
    }
    if args.method == "kvr_soft":
        donor = load_fp_model(args.model_id)
        patch_meta = install_kvr_soft(
            quant_model, donor, lam=args.lambda_value
        )
        cleanup(donor)
    elif args.method == "kvr_hard":
        donor = load_fp_model(args.model_id)
        patch_meta = install_kvr_hard(quant_model, donor)
        cleanup(donor)

    method_records = []
    for index, sample in enumerate(samples):
        method_records.append(
            M.score_sample(quant_model, tokenizer, sample, args.max_length)
        )
        if args.log_every > 0 and (index + 1) % args.log_every == 0:
            print(f"{args.method} {index + 1}/{len(samples)}", flush=True)
    cleanup(quant_model)

    fp_summary = summarize(fp_records, fp_records, M.compute_ece)
    method_summary = summarize(method_records, fp_records, M.compute_ece)
    summary = {
        "model_id": args.model_id,
        "model_tag": args.model_tag,
        "dataset": args.dataset,
        "method": args.method,
        "lambda": patch_meta.get("lambda"),
        "patch_meta": patch_meta,
        "fp": fp_summary,
        "method_metrics": method_summary,
    }
    write_jsonl(output_dir / "fp_predictions.jsonl", fp_records)
    write_jsonl(output_dir / "method_predictions.jsonl", method_records)
    write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
