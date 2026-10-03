#!/usr/bin/env python3
import argparse
import gc
import json
import math
import re
from pathlib import Path
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM


COMPONENTS = {
    "q_proj": "attn_q",
    "k_proj": "attn_k",
    "v_proj": "attn_v",
    "o_proj": "attn_o",
    "gate_proj": "mlp_gate",
    "up_proj": "mlp_up",
    "down_proj": "mlp_down",
}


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
        model.eval()
        return model

    kwargs = dict(
        trust_remote_code=True,
        device_map="auto",
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    model.eval()
    return model


def classify_module(name):
    m = re.search(r"layers\.(\d+)\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)", name)
    if not m:
        return None
    layer = int(m.group(1))
    block = m.group(2)
    comp = m.group(3)
    role = COMPONENTS[comp]
    coarse = "attn" if block == "self_attn" else "mlp"
    return {
        "layer": layer,
        "block": block,
        "component": comp,
        "role": role,
        "coarse": coarse,
        "key": f"layer{layer:03d}.{role}",
    }



def try_unpack_awq_weight(module):
    """Recover an approximate effective dense weight from AutoAWQ WQLinear modules.

    AutoAWQ GEMM modules usually store:
      - qweight: packed int weight, shape [in_features, out_features / pack]
      - qzeros: packed zero points, shape [n_groups, out_features / pack]
      - scales: fp scales, shape [n_groups, out_features]

    The returned matrix is transposed to [out_features, in_features], matching nn.Linear.weight.
    SVD statistics are invariant to transpose for singular values, but keeping Linear layout is clearer.
    """
    if not (hasattr(module, "qweight") and hasattr(module, "qzeros") and hasattr(module, "scales")):
        return None

    qweight = getattr(module, "qweight")
    qzeros = getattr(module, "qzeros")
    scales = getattr(module, "scales")

    if qweight is None or qzeros is None or scales is None:
        return None
    if not isinstance(qweight, torch.Tensor) or not isinstance(qzeros, torch.Tensor) or not isinstance(scales, torch.Tensor):
        return None

    bits = int(getattr(module, "w_bit", getattr(module, "bits", 4)))
    group_size = int(getattr(module, "group_size", getattr(module, "q_group_size", 128)))
    maxq = (1 << bits) - 1

    # Work on the same device as scales. For full runs this avoids CPU/GPU ping-pong.
    device = scales.device
    qweight = qweight.to(device)
    qzeros = qzeros.to(device)
    scales = scales.to(device).float()

    shifts = torch.arange(0, 32, bits, device=device, dtype=torch.int32)

    # [in_features, packed_out] -> [in_features, out_features]
    iw = torch.bitwise_right_shift(qweight.to(torch.int32).unsqueeze(-1), shifts)
    iw = torch.bitwise_and(iw, maxq).reshape(qweight.shape[0], -1).float()

    # [groups, packed_out] -> [groups, out_features]
    iz = torch.bitwise_right_shift(qzeros.to(torch.int32).unsqueeze(-1), shifts)
    iz = torch.bitwise_and(iz, maxq).reshape(qzeros.shape[0], -1).float()

    # AutoAWQ zero convention is usually zero + 1.
    iz = iz + 1.0

    out_features = min(iw.shape[1], scales.shape[1], iz.shape[1])
    iw = iw[:, :out_features]
    scales = scales[:, :out_features]
    iz = iz[:, :out_features]

    in_features = iw.shape[0]
    n_groups = scales.shape[0]

    # Repeat group scales/zeros along input dimension.
    rep_scales = scales.repeat_interleave(group_size, dim=0)[:in_features, :]
    rep_zeros = iz.repeat_interleave(group_size, dim=0)[:in_features, :]

    W_in_out = (iw - rep_zeros) * rep_scales

    # Convert to Linear layout [out_features, in_features].
    return W_in_out.t().contiguous().detach()


def try_extract_weight(module):
    # Standard FP Linear.
    w = getattr(module, "weight", None)
    if isinstance(w, torch.Tensor) and w.ndim == 2:
        return w.detach()

    # GPTQ or other quantized modules may expose a dequantizer.
    for meth in ["dequantize_weight", "get_weight", "recover_weight"]:
        fn = getattr(module, meth, None)
        if callable(fn):
            try:
                out = fn()
                if isinstance(out, torch.Tensor) and out.ndim == 2:
                    return out.detach()
            except Exception:
                pass

    # AutoAWQ packed weight fallback.
    try:
        out = try_unpack_awq_weight(module)
        if isinstance(out, torch.Tensor) and out.ndim == 2:
            return out
    except Exception:
        pass

    return None


@torch.no_grad()
def spectrum_stats(W, topk=32, niter=2):
    W = W.float()
    rows, cols = int(W.shape[0]), int(W.shape[1])
    numel = rows * cols

    fro = torch.linalg.norm(W, ord="fro").item()
    if fro == 0 or not math.isfinite(fro):
        return {
            "rows": rows, "cols": cols, "numel": numel,
            "fro_norm": fro, "spectral_norm": 0.0,
            "stable_rank": 0.0, "topk_energy": 0.0,
            "svals_top": [],
        }

    q = min(topk + 8, min(rows, cols))
    try:
        # Approximate top singular values; much cheaper than full SVD for 7B/14B.
        U, S, V = torch.svd_lowrank(W, q=q, niter=niter)
        s = S.detach().float()
    except Exception:
        s = torch.linalg.svdvals(W).detach().float()

    s = s[: min(topk, len(s))]
    s1 = float(s[0].item()) if len(s) else 0.0
    top_energy = float(torch.sum(s ** 2).item() / (fro ** 2 + 1e-12))
    stable_rank = float((fro ** 2) / (s1 ** 2 + 1e-12)) if s1 > 0 else 0.0

    return {
        "rows": rows,
        "cols": cols,
        "numel": numel,
        "fro_norm": float(fro),
        "log_fro_norm": float(math.log(fro + 1e-12)),
        "spectral_norm": float(s1),
        "log_spectral_norm": float(math.log(s1 + 1e-12)),
        "stable_rank": stable_rank,
        "topk_energy": top_energy,
        "svals_top": [float(x) for x in s[: min(8, len(s))].cpu().tolist()],
    }


def collect_model_spectrum(model, label, topk=32):
    rows = []
    skipped = []

    for name, module in model.named_modules():
        info = classify_module(name)
        if info is None:
            continue

        W = try_extract_weight(module)
        if W is None:
            skipped.append({
                "name": name,
                "module_class": module.__class__.__name__,
                **info,
                "reason": "no_effective_weight",
            })
            continue

        try:
            stats = spectrum_stats(W, topk=topk)
        except Exception as e:
            skipped.append({
                "name": name,
                "module_class": module.__class__.__name__,
                **info,
                "reason": repr(e),
            })
            continue

        rows.append({
            "source": label,
            "name": name,
            "module_class": module.__class__.__name__,
            **info,
            **stats,
        })

        del W
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return rows, skipped


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[r["coarse"]].append(r)
        groups[r["role"]].append(r)

    out = {}
    metric_names = [
        "log_fro_norm",
        "log_spectral_norm",
        "stable_rank",
        "topk_energy",
        "fro_norm",
        "spectral_norm",
    ]
    for g, rs in groups.items():
        rec = {"n_modules": len(rs)}
        for m in metric_names:
            vals = [float(x[m]) for x in rs if m in x and math.isfinite(float(x[m]))]
            rec[f"mean_{m}"] = sum(vals) / len(vals) if vals else None
            rec[f"max_{m}"] = max(vals) if vals else None
        out[g] = rec
    return out


def join_delta(fp_rows, q_rows):
    fp = {r["key"]: r for r in fp_rows}
    qq = {r["key"]: r for r in q_rows}
    keys = sorted(set(fp) & set(qq))

    metrics = ["log_fro_norm", "log_spectral_norm", "stable_rank", "topk_energy"]
    delta_rows = []

    for k in keys:
        a = fp[k]
        b = qq[k]
        rec = {
            "key": k,
            "layer": a["layer"],
            "role": a["role"],
            "coarse": a["coarse"],
            "component": a["component"],
        }
        for m in metrics:
            rec[f"fp_{m}"] = a.get(m)
            rec[f"quant_{m}"] = b.get(m)
            if a.get(m) is not None and b.get(m) is not None:
                rec[f"delta_{m}"] = b[m] - a[m]
                rec[f"abs_delta_{m}"] = abs(b[m] - a[m])
        delta_rows.append(rec)

    return delta_rows


def aggregate_delta(delta_rows):
    groups = defaultdict(list)
    for r in delta_rows:
        groups["all"].append(r)
        groups[r["coarse"]].append(r)
        groups[r["role"]].append(r)

    metric_names = [
        "abs_delta_log_fro_norm",
        "abs_delta_log_spectral_norm",
        "abs_delta_stable_rank",
        "abs_delta_topk_energy",
    ]
    out = {}
    for g, rs in groups.items():
        rec = {"n_modules": len(rs)}
        for m in metric_names:
            vals = [float(x[m]) for x in rs if m in x and math.isfinite(float(x[m]))]
            rec[f"mean_{m}"] = sum(vals) / len(vals) if vals else None
            rec[f"max_{m}"] = max(vals) if vals else None
        out[g] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp-model", required=True)
    ap.add_argument("--quant-checkpoint", required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--quant-kind", required=True, choices=["gptq", "awq"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--topk", type=int, default=32)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        log(f"[SKIP] {out_path}")
        return

    log("===== LOAD FP MODEL =====")
    fp_model = load_model(args.fp_model, "fp")
    fp_rows, fp_skipped = collect_model_spectrum(fp_model, "fp", topk=args.topk)
    log(f"[FP] extracted={len(fp_rows)} skipped={len(fp_skipped)}")

    del fp_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log("===== LOAD QUANT MODEL =====")
    q_model = load_model(args.quant_checkpoint, args.quant_kind)
    q_rows, q_skipped = collect_model_spectrum(q_model, "quant", topk=args.topk)
    log(f"[QUANT] extracted={len(q_rows)} skipped={len(q_skipped)}")

    del q_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    delta_rows = join_delta(fp_rows, q_rows)
    log(f"[DELTA] matched={len(delta_rows)}")

    result = {
        "model_tag": args.model_tag,
        "method": args.method,
        "quant_kind": args.quant_kind,
        "fp_model": args.fp_model,
        "quant_checkpoint": args.quant_checkpoint,
        "topk": args.topk,

        "coverage": {
            "fp_extracted": len(fp_rows),
            "fp_skipped": len(fp_skipped),
            "quant_extracted": len(q_rows),
            "quant_skipped": len(q_skipped),
            "matched_modules": len(delta_rows),
        },

        "D1_fp_spectrum": aggregate(fp_rows),
        "D2_quant_spectrum": aggregate(q_rows),
        "D3_quantization_spectral_change": aggregate_delta(delta_rows),

        "module_rows": {
            "fp": fp_rows,
            "quant": q_rows,
            "delta": delta_rows,
            "fp_skipped_head": fp_skipped[:20],
            "quant_skipped_head": q_skipped[:20],
        },
    }

    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"[DONE] wrote {out_path}")


if __name__ == "__main__":
    main()
