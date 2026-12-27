"""QERA (Zhang et al., ICLR 2025) on an already quantized model.

Row-vector convention of the paper: y = x W', W' = W^T [in, out], E' = (W_parent - W_quantized)^T, R = E[x^T x] over the
calibration tokens, with x the input each projection receives in the quantized model.
  exact : U S V^T = SVD(R^{1/2} E'),  C' = R^{-1/2} U_k S_k V_k^T
  approx: U S V^T = SVD(D E'),        C' = D^{-1} U_k S_k V_k^T,  D = diag(sqrt(E[x_i^2]))
Factors A = (.)^{-1} U_k S_k^{1/2} [in, k] and B = S_k^{1/2} V_k^T [k, out] are stored in FP16. R is accumulated in FP64
from FP32 outer products and its square root is taken in FP64 with a small diagonal perturbation.
"""
from __future__ import annotations
import time
import torch
from .lorc import LoRCProjection, dequant_weight
from .projections import PROJECTIONS as PROJ, get_projection as _get, layers_of, module_device as _dev, set_projection as _set

# projections that share an input: (hooked projection, members)
GROUPS = ((('self_attn', 'q_proj'), (('self_attn', 'q_proj'), ('self_attn', 'k_proj'), ('self_attn', 'v_proj'))),
          (('self_attn', 'o_proj'), (('self_attn', 'o_proj'),)),
          (('mlp', 'gate_proj'), (('mlp', 'gate_proj'), ('mlp', 'up_proj'))),
          (('mlp', 'down_proj'), (('mlp', 'down_proj'),)))


def qera_bytes(sum_in_out, r):
    """FP16 A [in,r] and B [r,out]."""
    return 2 * r * sum_in_out


def matched_rank(sum_in_out, budget_bytes):
    return max(1, int(round(budget_bytes / (2 * sum_in_out))))


@torch.no_grad()
def sqrt_and_inv(R, rel_eps=1e-6):
    """Symmetric PSD square root of R + eps*mean(diag)*I and its inverse, FP64."""
    m = R.shape[0]
    R = R + rel_eps * R.diagonal().mean() * torch.eye(m, dtype=R.dtype, device=R.device)
    lam, Q = torch.linalg.eigh(R)
    lam = lam.clamp_min(lam.max() * 1e-12)
    s = lam.sqrt()
    return (Q * s) @ Q.t(), (Q / s) @ Q.t()


@torch.no_grad()
def factors(E, Rh, Rhi, k):
    """E [out,in] fp32; Rh, Rhi [in,in] fp64 or 1-D diagonals. Returns V [k,in] (= A^T), U [out,k] (= B^T), fp32."""
    Et = E.t().double()
    M = (Rh[:, None] * Et) if Rh.dim() == 1 else (Rh @ Et)
    U, S, Vh = torch.linalg.svd(M.float(), full_matrices=False)
    k = min(k, S.numel()); rs = S[:k].sqrt().double()
    A = U[:, :k].double() * rs
    A = (Rhi[:, None] * A) if Rhi.dim() == 1 else (Rhi @ A)
    B = rs[:, None] * Vh[:k].double()
    return A.t().float().contiguous(), B.t().float().contiguous()


class QERASwitch:
    def __init__(self, qmodel, donor, tok, texts, seqlen, rmax, mem_gib=40.0, log=print, parent=None, ids=None):
        # ids: pre-tokenized calibration sequences (list of LongTensor [1, L]), used as given (no truncation); texts / seqlen ignored then
        self.q, self.layers = qmodel, layers_of(qmodel)
        self.dtype = next(p.dtype for p in qmodel.get_input_embeddings().parameters())
        dl = layers_of(donor)
        self.orig = [[_get(l, p) for p in PROJ] for l in self.layers]
        self.fac = {'exact': [dict() for _ in self.layers], 'approx': [dict() for _ in self.layers]}
        self.stats = dict(calib_s=0.0, sqrt_s=0.0, svd_exact_s=0.0, svd_approx_s=0.0, dequant_s=0.0, tokens=0, passes=0, fp16_overflow=0)
        t_all = time.time()
        emb_dev = _dev(qmodel.get_input_embeddings())
        if ids is None:
            ids = [tok(t, return_tensors='pt', truncation=True, max_length=seqlen).input_ids for t in texts]
        ids = [x.reshape(1, -1).long() for x in ids]
        ids = [x for x in ids if x.shape[1] > 0]
        self.stats['max_seq_len'] = int(max(x.shape[1] for x in ids))
        self.stats['tokens'] = int(sum(x.shape[1] for x in ids)); self.stats['sequences'] = len(ids)
        dims = [_get(dl[0], g[0]).weight.shape[1] for g in GROUPS]
        per_layer = 8 * sum(d * d for d in dims)
        step = max(1, int(mem_gib * 2**30 // per_layer))
        for lo in range(0, len(self.layers), step):
            idx = list(range(lo, min(lo + step, len(self.layers))))
            t0 = time.time()
            R = {(li, gi): None for li in idx for gi in range(len(GROUPS))}
            hooks = []
            for li in idx:
                for gi, (hp, _) in enumerate(GROUPS):
                    def pre(mod, args, li=li, gi=gi):
                        x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
                        g = (x.t() @ x).double()
                        R[(li, gi)] = g if R[(li, gi)] is None else R[(li, gi)] + g.to(R[(li, gi)].device)
                    hooks.append(_get(self.layers[li], hp).register_forward_pre_hook(pre))
            try:
                for x in ids:
                    qmodel(input_ids=x.to(emb_dev))
            finally:
                for h in hooks:
                    h.remove()
            self.stats['passes'] += 1
            if emb_dev.type == 'cuda':
                torch.cuda.synchronize()
            self.stats['calib_s'] += time.time() - t0
            for li in idx:
                for gi, (hp, members) in enumerate(GROUPS):
                    Rg = R.pop((li, gi)) / self.stats['tokens']
                    t0 = time.time()
                    Rh, Rhi = sqrt_and_inv(Rg)
                    d = Rg.diagonal().clamp_min(Rg.diagonal().max() * 1e-12).sqrt()
                    del Rg
                    if Rh.device.type == 'cuda':
                        torch.cuda.synchronize()
                    self.stats['sqrt_s'] += time.time() - t0
                    for p in members:
                        qm, fm = _get(self.layers[li], p), _get(dl[li], p)
                        t0 = time.time()
                        What, _ = dequant_weight(qm, fm.weight.shape[1], self.dtype)
                        E = (fm.weight if parent is None else parent(li, p)).detach().to(What.device, torch.float32) - What
                        del What
                        self.stats['dequant_s'] += time.time() - t0
                        for name, a, b in (('exact', Rh.to(E.device), Rhi.to(E.device)), ('approx', d.to(E.device), (1.0 / d).to(E.device))):
                            t0 = time.time()
                            V, U = factors(E, a, b, rmax)
                            if E.device.type == 'cuda':
                                torch.cuda.synchronize()
                            self.stats[f'svd_{name}_s'] += time.time() - t0
                            if not (torch.isfinite(V.half()).all() and torch.isfinite(U.half()).all()):
                                self.stats['fp16_overflow'] += 1
                            self.fac[name][li][p] = (U.cpu(), V.cpu())
                        del E
                    del Rh, Rhi, d
            if emb_dev.type == 'cuda':
                torch.cuda.empty_cache()
        self.stats['build_s'] = time.time() - t_all
        log(f"[QERA] factors built: layers={len(self.layers)} rmax={rmax} step={step} {self.stats}")

    @torch.no_grad()
    def install(self, variant, r):
        for l, fac, orig in zip(self.layers, self.fac[variant], self.orig):
            for p, qm in zip(PROJ, orig):
                U, V = fac[p]
                if r > U.shape[1]:
                    raise ValueError(f'rank {r} > built rmax {U.shape[1]}')
                dev = _dev(qm)
                Uq = U[:, :r].half().float().clamp(-6.5e4, 6.5e4).to(dev, self.dtype)
                Vq = V[:r].half().float().clamp(-6.5e4, 6.5e4).to(dev, self.dtype)
                _set(l, p, LoRCProjection(qm, Uq, Vq).eval())

    def reset(self):
        for l, orig in zip(self.layers, self.orig):
            for p, qm in zip(PROJ, orig):
                _set(l, p, qm)
