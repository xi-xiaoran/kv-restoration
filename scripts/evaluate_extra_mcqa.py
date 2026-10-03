#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ucq_svd import install_kvr_hard, install_kvr_soft
from ucq_svd import extra_mcqa as C


def main():
    ap = argparse.ArgumentParser(
        description="Evaluate FP, GPTQ4, KVR-Soft, or KVR-Hard on six additional multiple-choice datasets."
    )
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--dataset", required=True, choices=C.EXTRA_DATASETS)
    ap.add_argument("--method", required=True, choices=["fp", "gptq4", "kvr_soft", "kvr_hard"])
    ap.add_argument("--quant-checkpoint")
    ap.add_argument("--lambda-value", type=float, default=0.75)
    ap.add_argument("--eval-samples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--progress-every", type=int, default=100)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    if args.method != "fp" and not args.quant_checkpoint:
        raise SystemExit("--quant-checkpoint is required for GPTQ4 and KVR methods.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    examples = C.load_extra_examples(
        args.dataset, args.eval_samples, args.seed
    )
    tokenizer = C.load_tokenizer(args.model_id, args.model_tag)

    fp_model = C.load_fp_model(args.model_id)
    fp_records = C.collect_predictions(
        fp_model, tokenizer, examples, args.max_length,
        "fp", args.progress_every,
    )

    if args.method == "fp":
        method_records = fp_records
        patch_meta = {"method_family": "fp", "lambda": None}
    else:
        quant_model = C.load_gptq_model(args.quant_checkpoint)
        patch_meta = {
            "method_family": "gptq4",
            "lambda": 0.0,
            "n_replaced_modules": 0,
        }
        if args.method == "kvr_soft":
            patch_meta = install_kvr_soft(
                quant_model, fp_model, args.lambda_value
            )
        elif args.method == "kvr_hard":
            patch_meta = install_kvr_hard(quant_model, fp_model)
        method_records = C.collect_predictions(
            quant_model, tokenizer, examples, args.max_length,
            args.method, args.progress_every,
        )
        C.cleanup(quant_model)

    summary = {
        "model_id": args.model_id,
        "model_tag": args.model_tag,
        "dataset": args.dataset,
        "method": args.method,
        "patch_meta": patch_meta,
        "fp": C.summarize_behavior(fp_records),
        "method_metrics": C.summarize_behavior(method_records, fp_records),
    }
    C.write_jsonl(output_dir / "fp_predictions.jsonl", fp_records)
    C.write_jsonl(output_dir / "method_predictions.jsonl", method_records)
    C.write_json(output_dir / "summary.json", summary)
    C.cleanup(fp_model)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
