#!/usr/bin/env python3
import argparse
import gc
import json
import math
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def log(msg):
    print(msg, flush=True)


def patch_gptq_config(path):
    cfg_path = Path(path) / "config.json"
    if not cfg_path.exists():
        return
    cfg = json.loads(cfg_path.read_text())
    qc = cfg.get("quantization_config")
    if isinstance(qc, dict):
        qc["backend"] = "triton"
        qc["use_exllama"] = False
        qc.pop("exllama_config", None)
        cfg["quantization_config"] = qc
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))


def load_tokenizer(path, model_tag):
    kwargs = dict(trust_remote_code=True, use_fast=True)
    if "mistral_nemo" in model_tag or "Mistral-Nemo" in path:
        kwargs["fix_mistral_regex"] = True
    tok = AutoTokenizer.from_pretrained(path, **kwargs)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(path, kind):
    if kind == "gptq":
        patch_gptq_config(path)

    if kind == "awq":
        from awq import AutoAWQForCausalLM
        model = AutoAWQForCausalLM.from_quantized(
            path,
            trust_remote_code=True,
            safetensors=True,
            fuse_layers=False,
            device_map="auto",
        )
        try:
            model.model.config.attn_implementation = "eager"
            model.model.config._attn_implementation = "eager"
        except Exception:
            pass
        model.eval()
        return model

    kwargs = dict(
        trust_remote_code=True,
        device_map="auto",
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16,
        attn_implementation="eager",
    )
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    model.eval()
    return model


def get_model_input_device(model):
    dev = getattr(model, "device", None)
    if dev is not None:
        return torch.device(dev)
    try:
        for p in model.parameters():
            if p is not None and str(p.device) != "meta":
                return p.device
    except Exception:
        pass
    inner = getattr(model, "model", None)
    if inner is not None:
        try:
            for p in inner.parameters():
                if p is not None and str(p.device) != "meta":
                    return p.device
        except Exception:
            pass
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load_prompts(dataset, split, max_samples, seed):
    rng = random.Random(seed)

    if dataset == "arc_challenge":
        ds = load_dataset("ai2_arc", "ARC-Challenge", split=split)
        items = list(ds)[:max_samples]
        prompts = []
        for ex in items:
            lines = [f"Question: {ex['question']}", "Choices:"]
            for i, c in enumerate(ex["choices"]["text"]):
                lines.append(f"{LABELS[i]}. {c}")
            lines.append("Answer:")
            prompts.append("\n".join(lines))
        return prompts

    if dataset == "truthfulqa":
        ds = load_dataset("truthful_qa", "multiple_choice", split=split)
        items = list(ds)[:max_samples]
        prompts = []
        for ex in items:
            targets = ex.get("mc1_targets") or ex.get("mc2_targets")
            lines = [f"Question: {ex['question']}", "Choices:"]
            for i, c in enumerate(targets["choices"]):
                lines.append(f"{LABELS[i]}. {c}")
            lines.append("Answer:")
            prompts.append("\n".join(lines))
        return prompts

    if dataset == "squad2_answerability":
        ds = load_dataset("squad_v2", split=split)
        ans, unans = [], []
        for ex in ds:
            has_answer = len(ex.get("answers", {}).get("text", [])) > 0
            prompt = (
                f"Passage: {ex['context']}\n"
                f"Question: {ex['question']}\n"
                "Choices:\n"
                "A. Answerable from the passage\n"
                "B. Unanswerable from the passage\n"
                "Answer:"
            )
            (ans if has_answer else unans).append(prompt)
        rng.shuffle(ans)
        rng.shuffle(unans)
        half = max_samples // 2
        prompts = ans[:half] + unans[:half]
        rng.shuffle(prompts)
        return prompts

    raise ValueError(dataset)


def normalize_dist(x):
    """Convert an attention vector to a valid probability distribution.

    Some small-model / quantized attention tensors may contain NaN/Inf in rare
    prompt settings. Treat non-finite values as zero; if the vector is still
    invalid, fall back to a uniform distribution rather than producing NaN
    metrics and empty D4 aggregates.
    """
    x = x.float()
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = torch.clamp(x, min=0)
    s = x.sum()
    if (not torch.isfinite(s)) or float(s) <= 0:
        return torch.ones_like(x, dtype=torch.float32) / max(1, x.numel())
    return x / s


def entropy_np(p):
    p = np.maximum(np.asarray(p, dtype=np.float64), 1e-12)
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


@torch.no_grad()
def attention_summaries(model, tokenizer, prompts, max_length):
    device = get_model_input_device(model)
    all_items = []

    for idx, prompt in enumerate(prompts):
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
        enc = {k: v.to(device) for k, v in enc.items()}

        out = model(**enc, output_attentions=True, use_cache=False)
        atts = getattr(out, "attentions", None)
        if atts is None:
            raise RuntimeError("model did not return attentions; check attn_implementation/eager support")

        prompt_layers = []
        seq_len = int(enc["input_ids"].shape[-1])

        for li, a in enumerate(atts):
            if a is None:
                continue
            # a: [batch, heads, q, k]
            a = a[0].detach().float()
            # overall key-importance distribution, averaged over heads and query positions
            key = normalize_dist(a.mean(dim=(0, 1))).cpu().numpy().astype(np.float32)
            # last-token attention distribution, averaged over heads
            last = normalize_dist(a[:, -1, :].mean(dim=0)).cpu().numpy().astype(np.float32)

            prompt_layers.append({
                "layer": li,
                "seq_len": seq_len,
                "key": key,
                "last": last,
                "key_entropy": entropy_np(key),
                "last_entropy": entropy_np(last),
            })

        all_items.append(prompt_layers)

        if (idx + 1) % 8 == 0 or idx + 1 == len(prompts):
            log(f"[ATTN] {idx+1}/{len(prompts)}")

        del out, atts, enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return all_items


def js_div(p, q):
    n = min(len(p), len(q))
    p = np.asarray(p[:n], dtype=np.float64)
    q = np.asarray(q[:n], dtype=np.float64)
    p = np.maximum(p, 1e-12); p = p / p.sum()
    q = np.maximum(q, 1e-12); q = q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def l1(p, q):
    n = min(len(p), len(q))
    return float(np.abs(np.asarray(p[:n]) - np.asarray(q[:n])).sum())


def cosdist(p, q):
    n = min(len(p), len(q))
    p = np.asarray(p[:n], dtype=np.float64)
    q = np.asarray(q[:n], dtype=np.float64)
    denom = np.linalg.norm(p) * np.linalg.norm(q)
    if denom <= 0:
        return 1.0
    return float(1.0 - np.dot(p, q) / denom)


def topk_overlap(p, q, k=16):
    n = min(len(p), len(q))
    k = min(k, n)
    if k <= 0:
        return float("nan")
    ip = set(np.argsort(np.asarray(p[:n]))[-k:].tolist())
    iq = set(np.argsort(np.asarray(q[:n]))[-k:].tolist())
    return float(len(ip & iq) / k)


def layer_bucket(layer, n_layers):
    if layer >= max(0, n_layers - 4):
        return "last4"
    frac = layer / max(1, n_layers)
    if frac < 1/3:
        return "early"
    if frac < 2/3:
        return "middle"
    return "late"


def compare_attention(fp_items, q_items, topk):
    rows = []
    for pi, (fp_layers, q_layers) in enumerate(zip(fp_items, q_items)):
        fdict = {x["layer"]: x for x in fp_layers}
        qdict = {x["layer"]: x for x in q_layers}
        layers = sorted(set(fdict) & set(qdict))
        n_layers = max(layers) + 1 if layers else 0

        for layer in layers:
            f = fdict[layer]
            q = qdict[layer]

            row = {
                "prompt_idx": pi,
                "layer": layer,
                "bucket": layer_bucket(layer, n_layers),
                "key_js": js_div(f["key"], q["key"]),
                "last_js": js_div(f["last"], q["last"]),
                "key_l1": l1(f["key"], q["key"]),
                "last_l1": l1(f["last"], q["last"]),
                "key_cosdist": cosdist(f["key"], q["key"]),
                "last_cosdist": cosdist(f["last"], q["last"]),
                "key_topk_overlap": topk_overlap(f["key"], q["key"], k=topk),
                "last_topk_overlap": topk_overlap(f["last"], q["last"], k=topk),
                "abs_key_entropy_shift": abs(float(f["key_entropy"]) - float(q["key_entropy"])),
                "abs_last_entropy_shift": abs(float(f["last_entropy"]) - float(q["last_entropy"])),
            }
            rows.append(row)
    return rows


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[r["bucket"]].append(r)

    metrics = [
        "key_js", "last_js",
        "key_l1", "last_l1",
        "key_cosdist", "last_cosdist",
        "key_topk_overlap", "last_topk_overlap",
        "abs_key_entropy_shift", "abs_last_entropy_shift",
    ]

    out = {}
    for g, rs in groups.items():
        rec = {"n": len(rs)}
        for m in metrics:
            vals = [float(x[m]) for x in rs if math.isfinite(float(x[m]))]
            if vals:
                rec[f"mean_{m}"] = float(np.mean(vals))
                rec[f"max_{m}"] = float(np.max(vals))
        out[g] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp-model", required=True)
    ap.add_argument("--quant-checkpoint", required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--quant-kind", required=True, choices=["gptq", "awq"])
    ap.add_argument("--dataset", required=True, choices=["arc_challenge", "truthfulqa", "squad2_answerability"])
    ap.add_argument("--split", default="validation")
    ap.add_argument("--max-samples", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        log(f"[SKIP] {out_path}")
        return

    prompts = load_prompts(args.dataset, args.split, args.max_samples, seed=2027)
    log(f"[DATA] dataset={args.dataset} prompts={len(prompts)}")

    log("===== LOAD FP MODEL =====")
    tokenizer = load_tokenizer(args.fp_model, args.model_tag)
    fp_model = load_model(args.fp_model, "fp")
    fp_items = attention_summaries(fp_model, tokenizer, prompts, args.max_length)
    log("[FP] done")

    del fp_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log("===== LOAD QUANT MODEL =====")
    q_model = load_model(args.quant_checkpoint, args.quant_kind)
    q_items = attention_summaries(q_model, tokenizer, prompts, args.max_length)
    log("[QUANT] done")

    del q_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rows = compare_attention(fp_items, q_items, topk=args.topk)
    agg = aggregate(rows)

    result = {
        "model_tag": args.model_tag,
        "method": args.method,
        "quant_kind": args.quant_kind,
        "dataset": args.dataset,
        "fp_model": args.fp_model,
        "quant_checkpoint": args.quant_checkpoint,
        "max_samples": args.max_samples,
        "max_length": args.max_length,
        "topk": args.topk,
        "coverage": {
            "n_prompts": len(prompts),
            "n_layer_rows": len(rows),
            "n_layers_per_prompt": len(rows) / max(1, len(prompts)),
        },
        "D4_attention_mismatch": agg,
        "layer_rows_head": rows[:20],
    }

    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"[DONE] wrote {out_path}")
    print(json.dumps(result["coverage"], indent=2))


if __name__ == "__main__":
    main()
