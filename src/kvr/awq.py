"""Aligning full-precision weights with an AWQ checkpoint."""
from __future__ import annotations

import copy

import numpy as np
import torch

from .projections import layers_of, module_device


@torch.no_grad()
def rescale_parent(qmodel, parent_model):
    """Rescale the parent's K and V to the inputs of an AWQ checkpoint, in place.

    AWQ divides the input normalization by a per-channel scale s and multiplies the q/k/v weights by it, so the
    quantized K/V see x / s and the matching parent weight is W diag(s). s is recovered from the two normalization
    weights. AutoAWQ also rescales V rows when V and O have the same shape; that case is refused."""
    stats = []
    for i, (lq, ld) in enumerate(zip(layers_of(qmodel), layers_of(parent_model))):
        ad = ld.self_attn
        if ad.v_proj.weight.shape == ad.o_proj.weight.shape:
            raise NotImplementedError('MHA: AutoAWQ also scales v_proj rows (v->o); not supported here')
        ln_q = lq.input_layernorm.weight.detach().float().cpu()
        ln_f = ld.input_layernorm.weight.detach().float().cpu()
        sc = ln_f / ln_q
        # Channels with a normalization weight near zero carry almost no signal and s cannot be recovered there: use 1.
        bad = ~torch.isfinite(sc) | (sc <= 0) | (ln_q.abs() < 1e-5) | (ln_f.abs() < 1e-5)
        if bad.float().mean() > 0.05:
            raise RuntimeError(f'layer {i}: {int(bad.sum())}/{bad.numel()} unrecoverable AWQ scale channels')
        sc = torch.where(bad, torch.ones_like(sc), sc)
        for name in ('k_proj', 'v_proj'):
            lin = getattr(ad, name)
            lin.weight.data = (lin.weight.data.float() * sc[None, :]).to(lin.weight.dtype)
        stats.append(dict(layer=i, s_min=float(sc.min()), s_median=float(sc.median()), s_max=float(sc.max()), n_fallback=int(bad.sum()),
                          fallback_ln_absmax=float(ln_f[bad].abs().max()) if bad.any() else 0.0))
    return stats


@torch.no_grad()
def check_rescaling(qmodel, rescaled, raw_kv, n=16):
    """Relative error of the rescaled and the raw parent K/V against the AWQ modules on the same random inputs."""
    res = []
    g = torch.Generator().manual_seed(0)
    dt = next(p.dtype for p in qmodel.get_input_embeddings().parameters())
    for i, (lq, lc, (rk, rv)) in enumerate(zip(layers_of(qmodel), layers_of(rescaled), raw_kv)):
        dev = module_device(lq.self_attn.k_proj)
        x = torch.randn(n, lq.self_attn.k_proj.in_features, generator=g).to(device=dev, dtype=dt)
        row = dict(layer=i)
        for name, raw in (('k', rk), ('v', rv)):
            yq = getattr(lq.self_attn, f'{name}_proj')(x).float()
            yc = copy.deepcopy(getattr(lc.self_attn, f'{name}_proj')).to(dev, dt)(x).float()
            yr = copy.deepcopy(raw).to(dev, dt)(x).float()
            nq = yq.norm().clamp_min(1e-6)
            row[f'{name}_relerr_comp'] = float((yq - yc).norm() / nq)
            row[f'{name}_relerr_raw'] = float((yq - yr).norm() / nq)
        res.append(row)
    comp = np.array([[r['k_relerr_comp'], r['v_relerr_comp']] for r in res])
    raw = np.array([[r['k_relerr_raw'], r['v_relerr_raw']] for r in res])
    summary = dict(median_relerr_comp=float(np.median(comp)), max_relerr_comp=float(comp.max()),
                   median_relerr_raw=float(np.median(raw)), frac_comp_better=float((comp < raw).mean()))
    print(f'AWQ parent check: {summary}', flush=True)
    if summary['median_relerr_comp'] > 0.3 or summary['frac_comp_better'] < 0.9:
        raise RuntimeError(f'AWQ rescaling check failed: {summary}')
    return summary, res


AWQ_GROUPS = (('input_layernorm', ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj')),
              ('post_attention_layernorm', ('mlp.gate_proj', 'mlp.up_proj')), ('mlp.up_proj', ('mlp.down_proj',)))


@torch.no_grad()
def parent_weights(qmodel, parent_model, raw_kv, scales_file, n=16):
    """Parent weights of all seven projections in the coordinates of the AWQ modules, for the low-rank baselines.

    Uses the scales recorded during quantization (scripts/quantize.py writes awq_scales.pt): q/k/v see x/s1, gate/up see
    x/s3, up rows are divided by s4 and down sees (.)/s4. K/V come from raw_kv, the unscaled parent weights. Every
    parent weight is checked against its quantized module on random inputs."""
    rec = torch.load(scales_file, map_location='cpu')
    dl, ql = layers_of(parent_model), layers_of(qmodel)
    if len(rec) != len(dl):
        raise RuntimeError(f'{scales_file}: {len(rec)} layers recorded, model has {len(dl)}')
    S = []
    for i, entries in enumerate(rec):
        d = {(p, tuple(nm)): s.float() for p, nm, s in entries}
        if set(d) != set(AWQ_GROUPS):
            raise RuntimeError(f'layer {i}: unexpected AWQ scaling groups {sorted(d)}')
        S.append(tuple(d[g] for g in AWQ_GROUPS))

    def parent(li, p):
        s1, s3, s4 = S[li]; l = dl[li]
        if p == ('self_attn', 'q_proj'):
            return l.self_attn.q_proj.weight.float() * s1[None, :]
        if p == ('self_attn', 'k_proj'):
            return raw_kv[li][0].weight.float() * s1[None, :]
        if p == ('self_attn', 'v_proj'):
            return raw_kv[li][1].weight.float() * s1[None, :]
        if p == ('self_attn', 'o_proj'):
            return l.self_attn.o_proj.weight.float()
        if p == ('mlp', 'gate_proj'):
            return l.mlp.gate_proj.weight.float() * s3[None, :]
        if p == ('mlp', 'up_proj'):
            return l.mlp.up_proj.weight.float() * s3[None, :] / s4[:, None]
        if p == ('mlp', 'down_proj'):
            return l.mlp.down_proj.weight.float() * s4[None, :]
        raise KeyError(p)

    dt = next(q.dtype for q in qmodel.get_input_embeddings().parameters())
    g = torch.Generator().manual_seed(0); comp, raw, ln = [], [], []
    names = (('self_attn', 'q_proj'), ('self_attn', 'k_proj'), ('self_attn', 'v_proj'), ('self_attn', 'o_proj'),
             ('mlp', 'gate_proj'), ('mlp', 'up_proj'), ('mlp', 'down_proj'))
    for li in range(len(dl)):
        lq, lf = ql[li].input_layernorm.weight.detach().float().cpu(), dl[li].input_layernorm.weight.detach().float().cpu()
        ok = (lq.abs() > 1e-5) & (lf.abs() > 1e-5)
        if ok.any():
            ln.append(float(((lf[ok] / lq[ok]) / S[li][0][ok] - 1).abs().median()))
        for p in names:
            qm = getattr(getattr(ql[li], p[0]), p[1]); dev = module_device(qm)
            W = parent(li, p); bias = getattr(getattr(dl[li], p[0]), p[1]).bias
            x = torch.randn(n, W.shape[1], generator=g)
            yq = qm(x.to(dev, dt)).float().cpu().reshape(n, -1)
            fmw = (raw_kv[li][0 if p[1] == 'k_proj' else 1] if p[1] in ('k_proj', 'v_proj') else getattr(getattr(dl[li], p[0]), p[1])).weight.float()
            if p == ('mlp', 'up_proj'):   # the up bias would be divided by s4; these architectures have no MLP biases
                if bias is not None:
                    raise NotImplementedError('AWQ parents: up_proj with a bias')
            b = 0 if bias is None else bias.float()
            nq = yq.norm().clamp_min(1e-6)
            comp.append(float((yq - (x @ W.t() + b)).norm() / nq)); raw.append(float((yq - (x @ fmw.t() + b)).norm() / nq))
    comp, raw = np.array(comp).reshape(-1, 7), np.array(raw).reshape(-1, 7)
    chk = dict(median_relerr_parent=float(np.median(comp)), max_relerr_parent=float(comp.max()), median_relerr_unscaled=float(np.median(raw)),
               per_projection_median_parent=[float(v) for v in np.median(comp, 0)], per_projection_median_unscaled=[float(v) for v in np.median(raw, 0)],
               median_s1_vs_layernorm_ratio=float(np.median(ln)) if ln else None)
    print(f'AWQ parent weights: {chk}', flush=True)
    if chk['median_relerr_parent'] > 0.3 or max(chk['per_projection_median_parent']) > 0.5 or (ln and chk['median_s1_vs_layernorm_ratio'] > 0.02):
        raise RuntimeError(f'AWQ parent-weight check failed: {chk}')
    return parent, chk
