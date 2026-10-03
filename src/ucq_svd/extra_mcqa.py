#!/usr/bin/env python3
from __future__ import annotations

import copy
import gc
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, GPTQConfig

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

EXTRA_DATASETS = [
    "commonsenseqa",
    "boolq",
    "hellaswag",
    "piqa",
    "openbookqa",
    "arc_easy",
]

DEFAULT_EVAL_SAMPLES = {
    "commonsenseqa": 1000,
    "boolq": 1000,
    "hellaswag": 1000,
    "piqa": 1000,
    "openbookqa": 500,
    "arc_easy": 570,
}

SEVEN_B_PLUS_MODELS = {
    "qwen25_7b",
    "qwen25_14b",
    "llama31_8b_instruct",
    "mistral7b_v03",
    "mistral_nemo_12b",
}

@dataclass
class MCQExample:
    example_id: str
    dataset: str
    question: str
    choices: List[str]
    gold_idx: int
    context: str = ""


def log(msg: str) -> None:
    import time
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def cleanup(*objs) -> None:
    for obj in objs:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def tokenizer_kwargs(model_id: str, model_tag: str = "") -> Dict[str, Any]:
    kw = {"trust_remote_code": True, "use_fast": True}
    if "mistral_nemo" in model_tag or "Mistral-Nemo" in model_id:
        kw["fix_mistral_regex"] = True
    return kw


def load_tokenizer(model_id_or_path: str, model_tag: str = ""):
    tok = AutoTokenizer.from_pretrained(model_id_or_path, **tokenizer_kwargs(model_id_or_path, model_tag))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def patch_gptq_config(path: str | Path) -> None:
    cfg_path = Path(path) / "config.json"
    if not cfg_path.exists():
        return
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    qc = cfg.get("quantization_config")
    if isinstance(qc, dict):
        qc["backend"] = "triton"
        qc["use_exllama"] = False
        qc.pop("exllama_config", None)
        cfg["quantization_config"] = qc
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def model_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def load_fp_model(model_id: str, attn_impl: Optional[str] = None):
    kw = dict(
        trust_remote_code=True,
        device_map="auto",
        low_cpu_mem_usage=True,
        torch_dtype=model_dtype(),
    )
    if attn_impl:
        kw["attn_implementation"] = attn_impl
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    model.eval()
    return model


def load_gptq_model(path: str | Path, attn_impl: Optional[str] = None):
    patch_gptq_config(path)
    kw = dict(
        trust_remote_code=True,
        device_map="auto",
        low_cpu_mem_usage=True,
        torch_dtype=model_dtype(),
    )
    if attn_impl:
        kw["attn_implementation"] = attn_impl
    model = AutoModelForCausalLM.from_pretrained(str(path), **kw)
    model.eval()
    return model


def input_device(model) -> torch.device:
    dev = getattr(model, "device", None)
    if dev is not None and str(dev) != "meta":
        return torch.device(dev)
    try:
        for p in model.parameters():
            if p is not None and str(p.device) != "meta":
                return p.device
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def maybe_limit(items: List[Any], max_samples: Optional[int], seed: int, shuffle: bool = False) -> List[Any]:
    if shuffle:
        rng = random.Random(seed)
        items = list(items)
        rng.shuffle(items)
    if max_samples is None or int(max_samples) < 0:
        return list(items)
    return list(items)[: int(max_samples)]


def _arc_make(ex: Dict[str, Any], idx: int, dataset: str, split: str) -> Optional[MCQExample]:
    choices = list(ex["choices"]["text"])
    labels = list(ex["choices"].get("label", LETTERS[: len(choices)]))
    ans = str(ex["answerKey"]).strip()
    try:
        if ans in labels:
            gold = labels.index(ans)
        elif ans.isdigit() and 0 <= int(ans) - 1 < len(choices):
            gold = int(ans) - 1
        else:
            return None
    except Exception:
        return None
    return MCQExample(
        example_id=f"{dataset}:{split}:{idx}",
        dataset=dataset,
        question=str(ex["question"]),
        choices=choices,
        gold_idx=gold,
    )


def _commonsenseqa_make(ex: Dict[str, Any], idx: int, split: str) -> Optional[MCQExample]:
    choices = list(ex["choices"]["text"])
    labels = list(ex["choices"].get("label", LETTERS[: len(choices)]))
    ans = str(ex.get("answerKey", "")).strip()
    if not ans:
        return None
    gold = labels.index(ans) if ans in labels else LETTERS.index(ans)
    return MCQExample(f"commonsenseqa:{split}:{idx}", "commonsenseqa", str(ex["question"]), choices, gold)


def _boolq_make(ex: Dict[str, Any], idx: int, split: str) -> MCQExample:
    ans = bool(ex["answer"])
    return MCQExample(
        example_id=f"boolq:{split}:{idx}",
        dataset="boolq",
        context=str(ex["passage"]),
        question=str(ex["question"]),
        choices=["False", "True"],
        gold_idx=1 if ans else 0,
    )


def _hellaswag_make(ex: Dict[str, Any], idx: int, split: str) -> Optional[MCQExample]:
    label = ex.get("label")
    if label is None or str(label) == "":
        return None
    try:
        gold = int(label)
    except Exception:
        return None
    choices = [str(x) for x in ex["endings"]]
    ctx = str(ex.get("ctx", ""))
    activity = str(ex.get("activity_label", ""))
    question = "Choose the most plausible continuation."
    context = (f"Activity: {activity}\nContext: {ctx}" if activity else f"Context: {ctx}").strip()
    return MCQExample(f"hellaswag:{split}:{idx}", "hellaswag", question, choices, gold, context=context)


def _piqa_make(ex: Dict[str, Any], idx: int, split: str) -> MCQExample:
    gold = int(ex["label"])
    return MCQExample(
        example_id=f"piqa:{split}:{idx}",
        dataset="piqa",
        question=str(ex["goal"]),
        choices=[str(ex["sol1"]), str(ex["sol2"])],
        gold_idx=gold,
    )


def _openbookqa_make(ex: Dict[str, Any], idx: int, split: str) -> Optional[MCQExample]:
    choices = list(ex["choices"]["text"])
    labels = list(ex["choices"].get("label", LETTERS[: len(choices)]))
    ans = str(ex["answerKey"]).strip()
    try:
        gold = labels.index(ans) if ans in labels else LETTERS.index(ans)
    except Exception:
        return None
    return MCQExample(f"openbookqa:{split}:{idx}", "openbookqa", str(ex["question_stem"]), choices, gold)


def load_extra_examples(dataset: str, split: str, max_samples: Optional[int], seed: int) -> List[MCQExample]:
    dataset = str(dataset)
    if dataset == "arc_easy":
        ds = load_dataset("ai2_arc", "ARC-Easy", split=split)
        out = [r for i, ex in enumerate(ds) if (r := _arc_make(ex, i, dataset, split)) is not None]
        return maybe_limit(out, max_samples, seed, shuffle=False)
    if dataset == "commonsenseqa":
        ds = load_dataset("commonsense_qa", split=split)
        out = [r for i, ex in enumerate(ds) if (r := _commonsenseqa_make(ex, i, split)) is not None]
        return maybe_limit(out, max_samples, seed, shuffle=False)
    if dataset == "boolq":
        ds = load_dataset("boolq", split=split)
        out = [_boolq_make(ex, i, split) for i, ex in enumerate(ds)]
        return maybe_limit(out, max_samples, seed, shuffle=True)
    if dataset == "hellaswag":
        ds = load_dataset("hellaswag", split=split)
        out = [r for i, ex in enumerate(ds) if (r := _hellaswag_make(ex, i, split)) is not None]
        return maybe_limit(out, max_samples, seed, shuffle=True)
    if dataset == "piqa":
        ds = load_dataset("piqa", split=split, trust_remote_code=True)
        out = [_piqa_make(ex, i, split) for i, ex in enumerate(ds)]
        return maybe_limit(out, max_samples, seed, shuffle=True)
    if dataset == "openbookqa":
        ds = load_dataset("openbookqa", "main", split=split)
        out = [r for i, ex in enumerate(ds) if (r := _openbookqa_make(ex, i, split)) is not None]
        return maybe_limit(out, max_samples, seed, shuffle=False)
    raise ValueError(f"Unsupported extra dataset: {dataset}")


def build_prompt(ex: MCQExample) -> str:
    lines = []
    if ex.context:
        lines.append(f"Passage: {ex.context}")
    lines.append(f"Question: {ex.question}")
    lines.append("Choices:")
    for i, c in enumerate(ex.choices):
        lines.append(f"{LETTERS[i]}. {c}")
    lines.append("Answer:")
    return "\n".join(lines)


def label_token_ids(tokenizer, n: int) -> List[int]:
    ids = []
    for i in range(n):
        toks = tokenizer.encode(" " + LETTERS[i], add_special_tokens=False)
        if not toks:
            toks = tokenizer.encode(LETTERS[i], add_special_tokens=False)
        ids.append(int(toks[0]))
    return ids


@torch.no_grad()
def forward_logits(model, tokenizer, prompt: str, max_length: int):
    dev = input_device(model)
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
    enc = {k: v.to(dev) for k, v in enc.items()}
    out = model(**enc, use_cache=False)
    return out.logits[0, -1, :].detach().float().cpu()


def pred_record(logits_last, tokenizer, ex: MCQExample) -> Dict[str, Any]:
    ids = label_token_ids(tokenizer, len(ex.choices))
    lp = F.log_softmax(logits_last.float(), dim=-1)
    label_logps = torch.tensor([float(lp[i].item()) for i in ids], dtype=torch.float64)
    probs = torch.softmax(label_logps, dim=0).numpy().astype(float)
    pred = int(np.argmax(probs))
    gold = int(ex.gold_idx)
    sorted_probs = np.sort(probs)[::-1]
    margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else float(sorted_probs[0])
    conf = float(sorted_probs[0])
    entropy = float(-(np.maximum(probs, 1e-12) * np.log(np.maximum(probs, 1e-12))).sum())
    nll = float(-math.log(max(float(probs[gold]), 1e-12)))
    onehot = np.zeros_like(probs)
    onehot[gold] = 1.0
    brier = float(((probs - onehot) ** 2).sum())
    return {
        "example_id": ex.example_id,
        "dataset": ex.dataset,
        "gold_idx": gold,
        "pred_idx": pred,
        "gold_label": LETTERS[gold],
        "pred_label": LETTERS[pred],
        "correct": int(pred == gold),
        "confidence": conf,
        "margin": margin,
        "entropy": entropy,
        "p_gold": float(probs[gold]),
        "nll": nll,
        "brier": brier,
        "probs": probs.tolist(),
        "num_choices": len(ex.choices),
    }


@torch.no_grad()
def collect_predictions(model, tokenizer, examples: List[MCQExample], max_length: int, label: str, progress_every: int = 100) -> List[Dict[str, Any]]:
    rows = []
    for i, ex in enumerate(examples):
        logits = forward_logits(model, tokenizer, build_prompt(ex), max_length)
        rows.append(pred_record(logits, tokenizer, ex))
        if (i + 1) % progress_every == 0 or i + 1 == len(examples):
            acc = float(np.mean([r["correct"] for r in rows]))
            log(f"[{label}] {i+1}/{len(examples)} acc={acc:.4f}")
    return rows


def js_div(p, q) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    n = min(len(p), len(q))
    p, q = p[:n], q[:n]
    p = np.maximum(p, 1e-12); p = p / p.sum()
    q = np.maximum(q, 1e-12); q = q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def compute_ece(records: List[Dict[str, Any]], bins: int = 15) -> float:
    if not records:
        return float("nan")
    confs = np.asarray([r["confidence"] for r in records], dtype=float)
    corr = np.asarray([r["correct"] for r in records], dtype=float)
    ece = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & ((confs < hi) if i < bins - 1 else (confs <= hi))
        if mask.any():
            ece += float(mask.mean() * abs(confs[mask].mean() - corr[mask].mean()))
    return float(ece)


def summarize_behavior(records: List[Dict[str, Any]], fp_records: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    n = len(records)
    out = {
        "n": n,
        "accuracy": float(np.mean([r["correct"] for r in records])) if n else float("nan"),
        "mean_confidence": float(np.mean([r["confidence"] for r in records])) if n else float("nan"),
        "mean_margin": float(np.mean([r["margin"] for r in records])) if n else float("nan"),
        "mean_entropy": float(np.mean([r["entropy"] for r in records])) if n else float("nan"),
        "mean_nll": float(np.mean([r["nll"] for r in records])) if n else float("nan"),
        "mean_brier": float(np.mean([r["brier"] for r in records])) if n else float("nan"),
        "ece_15": compute_ece(records, 15),
    }
    if fp_records is None:
        return out
    m = min(len(records), len(fp_records))
    records = records[:m]
    fp_records = fp_records[:m]
    pred_flip, corr_flip, prob_js = [], [], []
    abs_conf, abs_margin, abs_entropy, abs_nll, abs_pgold, abs_brier = [], [], [], [], [], []
    for r, f in zip(records, fp_records):
        pred_flip.append(int(r["pred_idx"] != f["pred_idx"]))
        corr_flip.append(int(r["correct"] != f["correct"]))
        prob_js.append(js_div(r["probs"], f["probs"]))
        abs_conf.append(abs(float(r["confidence"]) - float(f["confidence"])))
        abs_margin.append(abs(float(r["margin"]) - float(f["margin"])))
        abs_entropy.append(abs(float(r["entropy"]) - float(f["entropy"])))
        abs_nll.append(abs(float(r["nll"]) - float(f["nll"])))
        abs_pgold.append(abs(float(r["p_gold"]) - float(f["p_gold"])))
        abs_brier.append(abs(float(r["brier"]) - float(f["brier"])))
    drift = {
        "prediction_flip_rate": float(np.mean(pred_flip)),
        "correctness_flip_rate": float(np.mean(corr_flip)),
        "mean_prob_js": float(np.mean(prob_js)),
        "mean_abs_confidence_shift": float(np.mean(abs_conf)),
        "mean_abs_margin_shift": float(np.mean(abs_margin)),
        "mean_abs_entropy_shift": float(np.mean(abs_entropy)),
        "mean_abs_nll_shift": float(np.mean(abs_nll)),
        "mean_abs_pgold_shift": float(np.mean(abs_pgold)),
        "mean_abs_brier_shift": float(np.mean(abs_brier)),
    }
    drift["behavior_drift_score"] = float(np.mean([
        drift["prediction_flip_rate"],
        drift["correctness_flip_rate"],
        drift["mean_prob_js"],
        drift["mean_abs_confidence_shift"],
        drift["mean_abs_margin_shift"],
        drift["mean_abs_entropy_shift"],
        min(drift["mean_abs_nll_shift"], 5.0) / 5.0,
    ]))
    out.update(drift)
    return out


def zscore(xs: List[float]) -> np.ndarray:
    arr = np.asarray(xs, dtype=np.float64)
    sd = arr.std()
    if sd < 1e-12:
        return np.zeros_like(arr)
    return (arr - arr.mean()) / sd


@torch.no_grad()
def score_candidates_for_calibration(model, tokenizer, examples: List[MCQExample], max_length: int, need_hidden: bool, progress_every: int = 64) -> List[Dict[str, Any]]:
    dev = input_device(model)
    rows = []
    for i, ex in enumerate(examples):
        prompt = build_prompt(ex)
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
        enc = {k: v.to(dev) for k, v in enc.items()}
        out = model(**enc, use_cache=False, output_hidden_states=need_hidden)
        logits = out.logits[0, -1, :].detach().float().cpu()
        ids = label_token_ids(tokenizer, len(ex.choices))
        lp = F.log_softmax(logits, dim=-1)
        label_logps = torch.tensor([float(lp[j].item()) for j in ids], dtype=torch.float64)
        probs = torch.softmax(label_logps, dim=0).numpy()
        sorted_probs = np.sort(probs)[::-1]
        margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else 1.0
        entropy = float(-(np.maximum(probs, 1e-12) * np.log(np.maximum(probs, 1e-12))).sum())
        act_score = 0.0
        if need_hidden and out.hidden_states is not None:
            h = out.hidden_states[-1][0].detach().float()
            act_score = float(torch.norm(h, dim=-1).max().item())
        rows.append({
            "id": ex.example_id,
            "prompt": prompt,
            "boundary_score": float(entropy - margin),
            "act_score": act_score,
        })
        if (i + 1) % progress_every == 0 or i + 1 == len(examples):
            log(f"[CALIB_SCORE] {i+1}/{len(examples)}")
        del out, enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows


def select_calibration(method: str, scored: List[Dict[str, Any]], calib_size: int, seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rows = list(scored)
    if method == "gptq_taskrandom":
        rng.shuffle(rows)
        return rows[:calib_size]
    if method == "gptq_boundary":
        return sorted(rows, key=lambda x: float(x.get("boundary_score", 0.0)), reverse=True)[:calib_size]
    if method == "gptq_actoutlier":
        return sorted(rows, key=lambda x: float(x.get("act_score", 0.0)), reverse=True)[:calib_size]
    raise ValueError(f"Unsupported task method: {method}")


def write_calib_jsonl(selected: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps({
                "id": r["id"],
                "text": r["prompt"],
                "boundary_score": r.get("boundary_score"),
                "act_score": r.get("act_score"),
            }, ensure_ascii=False) + "\n")


def read_calib_texts(path: Path) -> List[str]:
    texts = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                texts.append(json.loads(line)["text"])
    return texts


def quantize_gptq_from_calib(model_id: str, model_tag: str, calib_jsonl: Path, out_ckpt: Path, group_size: int = 128, model_seqlen: int = 1024, bits: int = 4, overwrite: bool = False) -> None:
    if out_ckpt.exists() and (out_ckpt / "config.json").exists() and not overwrite:
        log(f"[SKIP] GPTQ checkpoint exists: {out_ckpt}")
        patch_gptq_config(out_ckpt)
        return
    texts = read_calib_texts(calib_jsonl)
    log(f"[GPTQ] quantize {model_tag}; calib_texts={len(texts)} -> {out_ckpt}")
    tokenizer = load_tokenizer(model_id, model_tag)
    qcfg = GPTQConfig(bits=bits, group_size=group_size, desc_act=False, dataset=texts, tokenizer=tokenizer, model_seqlen=model_seqlen)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        device_map="auto",
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16,
        quantization_config=qcfg,
    )
    model.eval()
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_ckpt)
    tokenizer.save_pretrained(out_ckpt)
    cleanup(model)
    patch_gptq_config(out_ckpt)


def build_calibration_if_needed(method: str, dataset: str, model_id: str, model_tag: str, calib_out: Path, calib_size: int, candidate_size: int, seed: int, max_length: int, force: bool = False) -> None:
    if calib_out.exists() and not force:
        log(f"[SKIP] calibration exists: {calib_out}")
        return
    examples = load_extra_examples(dataset, "train", candidate_size, seed)
    log(f"[CALIB] {method} {dataset} {model_tag}: candidates={len(examples)}")
    if method == "gptq_taskrandom":
        scored = [{"id": x.example_id, "prompt": build_prompt(x), "boundary_score": 0.0, "act_score": 0.0} for x in examples]
    else:
        tokenizer = load_tokenizer(model_id, model_tag)
        fp = load_fp_model(model_id)
        scored = score_candidates_for_calibration(fp, tokenizer, examples, max_length, need_hidden=(method == "gptq_actoutlier"))
        cleanup(fp)
    selected = select_calibration(method, scored, calib_size, seed)
    write_calib_jsonl(selected, calib_out)
    log(f"[CALIB] wrote {calib_out}")
