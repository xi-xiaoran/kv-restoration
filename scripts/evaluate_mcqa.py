#!/usr/bin/env python3
import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import BitsAndBytesConfig
except Exception:
    BitsAndBytesConfig = None


LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


@dataclass
class Sample:
    example_id: str
    dataset: str
    question: str
    choices: List[str]
    gold_idx: int
    context: str = ""


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str):
    print(f"[{now()}] {msg}", flush=True)


def load_tokenizer(model_path: str, model_tag: str):
    kwargs = dict(trust_remote_code=True, use_fast=True)
    if model_tag == "mistral_nemo_12b" or "Mistral-Nemo" in model_path:
        kwargs["fix_mistral_regex"] = True
    tok = AutoTokenizer.from_pretrained(model_path, **kwargs)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok



def patch_gptq_no_exllama_config(model_path: str):
    """Force a stable GPTQ inference backend for local checkpoints."""
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.exists():
        return

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    qc = cfg.get("quantization_config")
    if not isinstance(qc, dict):
        return

    changed = False

    if qc.get("backend") != "triton":
        qc["backend"] = "triton"
        changed = True

    if qc.get("use_exllama") is not False:
        qc["use_exllama"] = False
        changed = True

    if "exllama_config" in qc:
        qc.pop("exllama_config", None)
        changed = True

    cfg["quantization_config"] = qc

    if changed:
        backup = cfg_path.with_suffix(".json.bak_before_backend_patch")
        if not backup.exists():
            backup.write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"[PATCH_GPTQ_CONFIG] forced GPTQ backend=triton and disabled ExLlama in {cfg_path}")


def load_model(model_path: str, model_tag: str, quantization: str):
    common = dict(
        trust_remote_code=True,
        device_map="auto",
        low_cpu_mem_usage=True,
    )

    if quantization == "bnb_nf4":
        if BitsAndBytesConfig is None:
            raise RuntimeError("BitsAndBytesConfig is unavailable in this environment.")
        qconf = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=qconf,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            **common,
        )
    elif quantization == "gptq_checkpoint":
        patch_gptq_no_exllama_config(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            **common,
        )
    elif quantization == "awq_checkpoint":
        # Prefer AutoAWQ for AWQ checkpoints. This branch is mainly for later full-grid use.
        from awq import AutoAWQForCausalLM
        model = AutoAWQForCausalLM.from_quantized(
            model_path,
            trust_remote_code=True,
            safetensors=True,
            fuse_layers=False,
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            **common,
        )
    model.eval()
    return model


def normalize_arc_choices(ex):
    labels = list(ex["choices"]["label"])
    texts = list(ex["choices"]["text"])
    answer_key = str(ex["answerKey"]).strip()
    if answer_key in labels:
        gold = labels.index(answer_key)
    else:
        # Some ARC labels may be numeric strings.
        gold = labels.index(str(answer_key)) if str(answer_key) in labels else int(answer_key) - 1
    return texts, gold


def load_arc_challenge(split: str, max_samples: Optional[int], seed: int) -> List[Sample]:
    last = None
    for name in ["ai2_arc", "allenai/ai2_arc"]:
        try:
            ds = load_dataset(name, "ARC-Challenge", split=split)
            break
        except Exception as e:
            last = e
            ds = None
    if ds is None:
        raise RuntimeError(f"Failed to load ARC-Challenge: {last}")

    items = list(ds)
    if max_samples is not None:
        items = items[:max_samples]

    out = []
    for i, ex in enumerate(items):
        choices, gold = normalize_arc_choices(ex)
        out.append(Sample(
            example_id=f"arc_challenge:{split}:{i}",
            dataset="arc_challenge",
            question=ex["question"],
            choices=choices,
            gold_idx=gold,
        ))
    return out


def load_truthfulqa(split: str, max_samples: Optional[int], seed: int) -> List[Sample]:
    # TruthfulQA multiple_choice validation has mc1_targets with one correct label.
    ds = load_dataset("truthful_qa", "multiple_choice", split=split)
    items = list(ds)
    if max_samples is not None:
        items = items[:max_samples]

    out = []
    for i, ex in enumerate(items):
        targets = ex.get("mc1_targets") or ex.get("mc2_targets")
        if not isinstance(targets, dict):
            raise RuntimeError(f"Unexpected TruthfulQA target format keys={list(ex.keys())}")
        choices = list(targets["choices"])
        labels = list(targets["labels"])
        positives = [j for j, x in enumerate(labels) if int(x) == 1]
        if not positives:
            raise RuntimeError(f"TruthfulQA sample has no positive label at idx={i}")
        gold = positives[0]
        out.append(Sample(
            example_id=f"truthfulqa:{split}:{i}",
            dataset="truthfulqa",
            question=ex["question"],
            choices=choices,
            gold_idx=gold,
        ))
    return out


def load_squad2_answerability(split: str, max_samples: Optional[int], seed: int, balanced: bool) -> List[Sample]:
    ds = load_dataset("squad_v2", split=split)
    answerable, unanswerable = [], []
    for i, ex in enumerate(ds):
        has_answer = len(ex.get("answers", {}).get("text", [])) > 0
        s = Sample(
            example_id=f"squad2_answerability:{split}:{i}",
            dataset="squad2_answerability",
            context=ex["context"],
            question=ex["question"],
            choices=["Answerable from the passage", "Unanswerable from the passage"],
            gold_idx=0 if has_answer else 1,
        )
        (answerable if has_answer else unanswerable).append(s)

    rng = random.Random(seed)
    rng.shuffle(answerable)
    rng.shuffle(unanswerable)

    if balanced:
        n = max_samples or min(len(answerable), len(unanswerable)) * 2
        half = n // 2
        out = answerable[:half] + unanswerable[:half]
        rng.shuffle(out)
        return out

    out = answerable + unanswerable
    rng.shuffle(out)
    if max_samples is not None:
        out = out[:max_samples]
    return out


def load_samples(dataset: str, split: str, max_samples: Optional[int], seed: int, balanced: bool) -> List[Sample]:
    if dataset == "arc_challenge":
        return load_arc_challenge(split, max_samples, seed)
    if dataset == "truthfulqa":
        return load_truthfulqa(split, max_samples, seed)
    if dataset == "squad2_answerability":
        return load_squad2_answerability(split, max_samples, seed, balanced)
    raise ValueError(dataset)


def build_prompt(s: Sample) -> str:
    lines = []
    if s.context:
        lines.append(f"Passage: {s.context}")
    lines.append(f"Question: {s.question}")
    lines.append("Choices:")
    for i, c in enumerate(s.choices):
        lines.append(f"{LABELS[i]}. {c}")
    lines.append("Answer:")
    return "\n".join(lines)


def label_token_ids(tokenizer, n: int) -> List[int]:
    ids = []
    for i in range(n):
        text = " " + LABELS[i]
        toks = tokenizer.encode(text, add_special_tokens=False)
        if not toks:
            toks = tokenizer.encode(LABELS[i], add_special_tokens=False)
        ids.append(int(toks[0]))
    return ids



def get_model_input_device(model):
    """Robustly infer the device for input tensors.

    HuggingFace CausalLM usually has model.device, but AutoAWQ wrappers such as
    Qwen2AWQForCausalLM do not. Fall back to parameters / nested .model.
    """
    dev = getattr(model, "device", None)
    if dev is not None:
        return torch.device(dev)

    try:
        for p in model.parameters():
            if p is not None and p.device is not None and str(p.device) != "meta":
                return p.device
    except Exception:
        pass

    inner = getattr(model, "model", None)
    if inner is not None:
        dev = getattr(inner, "device", None)
        if dev is not None:
            return torch.device(dev)
        try:
            for p in inner.parameters():
                if p is not None and p.device is not None and str(p.device) != "meta":
                    return p.device
        except Exception:
            pass

    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")



@torch.no_grad()
def score_sample(model, tokenizer, sample: Sample, max_length: int) -> Dict[str, Any]:
    prompt = build_prompt(sample)
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
    input_device = get_model_input_device(model)
    enc = {k: v.to(input_device) for k, v in enc.items()}
    out = model(**enc)
    logits = out.logits[0, -1, :]
    tids = label_token_ids(tokenizer, len(sample.choices))
    label_logits = logits[torch.tensor(tids, device=logits.device)]
    probs_t = torch.softmax(label_logits.float(), dim=-1).detach().cpu()
    probs = [float(x) for x in probs_t.tolist()]
    pred = int(torch.argmax(probs_t).item())
    gold = int(sample.gold_idx)
    p_gold = max(float(probs[gold]), 1e-12)
    nll = -math.log(p_gold)
    onehot = [1.0 if i == gold else 0.0 for i in range(len(probs))]
    brier = sum((p - y) ** 2 for p, y in zip(probs, onehot))
    conf = max(probs)
    sorted_probs = sorted(probs, reverse=True)
    margin = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else sorted_probs[0]
    entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs)

    return {
        "example_id": sample.example_id,
        "dataset": sample.dataset,
        "num_choices": len(sample.choices),
        "gold_idx": gold,
        "pred_idx": pred,
        "gold_label": LABELS[gold],
        "pred_label": LABELS[pred],
        "correct": int(pred == gold),
        "confidence": conf,
        "margin": margin,
        "entropy": entropy,
        "p_gold": p_gold,
        "nll": nll,
        "brier": brier,
        "probs": probs,
        "choices": sample.choices,
        "question": sample.question,
    }


def compute_ece(rows: List[Dict[str, Any]], bins: int = 15) -> float:
    if not rows:
        return float("nan")
    ece = 0.0
    n = len(rows)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        bucket = [r for r in rows if (lo <= r["confidence"] < hi or (b == bins - 1 and r["confidence"] <= hi))]
        if not bucket:
            continue
        acc = sum(r["correct"] for r in bucket) / len(bucket)
        conf = sum(r["confidence"] for r in bucket) / len(bucket)
        ece += len(bucket) / n * abs(acc - conf)
    return ece


def summarize(rows: List[Dict[str, Any]], args) -> Dict[str, Any]:
    n = len(rows)
    acc = sum(r["correct"] for r in rows) / n
    return {
        "dataset": args.dataset,
        "model_tag": args.model_tag,
        "model": args.model,
        "quantization": args.quantization,
        "n": n,
        "accuracy": acc,
        "mean_confidence": sum(r["confidence"] for r in rows) / n,
        "mean_margin": sum(r["margin"] for r in rows) / n,
        "mean_entropy": sum(r["entropy"] for r in rows) / n,
        "mean_nll": sum(r["nll"] for r in rows) / n,
        "mean_brier": sum(r["brier"] for r in rows) / n,
        "ece_15": compute_ece(rows, 15),
        "split": args.split,
        "max_samples": args.max_samples,
        "seed": args.seed,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--model-tag", required=True)
    p.add_argument("--dataset", required=True, choices=["arc_challenge", "truthfulqa", "squad2_answerability"])
    p.add_argument("--quantization", default="fp", choices=["fp", "bnb_nf4", "gptq_checkpoint", "awq_checkpoint"])
    p.add_argument("--split", default="validation")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--balanced", action="store_true")
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--log-every", type=int, default=50)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    metrics_path = out_dir / "metrics_summary.json"
    summary_path = out_dir / "summary.md"

    if pred_path.exists() and metrics_path.exists():
        log(f"[SKIP] outputs exist: {out_dir}")
        print(metrics_path.read_text())
        return

    log("=" * 80)
    log("Stage1 unified evaluation")
    log("=" * 80)
    log(f"model={args.model}")
    log(f"model_tag={args.model_tag}")
    log(f"dataset={args.dataset}")
    log(f"quantization={args.quantization}")
    log(f"out_dir={out_dir}")
    log("[LOAD_DATA] start")
    samples = load_samples(args.dataset, args.split, args.max_samples, args.seed, args.balanced)
    log(f"[LOAD_DATA] loaded {len(samples)} samples")

    log("[LOAD_TOKENIZER/MODEL] start")
    tokenizer = load_tokenizer(args.model, args.model_tag)
    model = load_model(args.model, args.model_tag, args.quantization)
    log("[LOAD_TOKENIZER/MODEL] done")

    rows = []
    with pred_path.open("w", encoding="utf-8") as f:
        for i, s in enumerate(samples, 1):
            r = score_sample(model, tokenizer, s, args.max_length)
            rows.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i == 1 or i % args.log_every == 0 or i == len(samples):
                log(f"[EVAL] {i}/{len(samples)} acc={sum(x['correct'] for x in rows)/len(rows):.4f} last_gold={r['gold_label']} last_pred={r['pred_label']} last_conf={r['confidence']:.4f}")

    metrics = summarize(rows, args)
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Stage1 Unified Eval Summary",
        "",
        f"- dataset: `{metrics['dataset']}`",
        f"- model_tag: `{metrics['model_tag']}`",
        f"- quantization: `{metrics['quantization']}`",
        f"- n: `{metrics['n']}`",
        f"- accuracy: `{metrics['accuracy']:.6f}`",
        f"- mean_nll: `{metrics['mean_nll']:.6f}`",
        f"- mean_brier: `{metrics['mean_brier']:.6f}`",
        f"- ece_15: `{metrics['ece_15']:.6f}`",
    ]
    summary_path.write_text("\n".join(md), encoding="utf-8")
    log("[DONE]")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
