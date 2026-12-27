"""LoRC (ZeroQuant-V2, Yao et al., 2023) on an already quantized model.

E = W_parent - W_quantized for all seven projections of every layer, truncated SVD U = U_r S_r^{1/2}, V = S_r^{1/2} V_r,
both factors rounded to INT8 (symmetric, one scale per row); the layer returns quantized(x) + (x V^T) U^T. No data.
"scaled" chooses one rank for the whole model whose bytes are closest to those that KVR adds. W_quantized is read by
running identity inputs through the quantized module, so it is the weight the kernel executes for any packing.
"""
from __future__ import annotations
import time
import torch
import torch.nn as nn

from .projections import PROJECTIONS as PROJ, get_projection as _get, layers_of, module_device as _dev, set_projection as _set


@torch.no_grad()
def dequant_weight(qm, in_features, dtype, chunk=4096):
    """Return (W_hat [out,in] fp32, bias [out] fp32) by running identity rows through the module."""
    dev = _dev(qm)
    b = qm(torch.zeros(1, 1, in_features, device=dev, dtype=dtype)).float().reshape(-1)
    cols = []
    for s in range(0, in_features, chunk):
        e = min(s + chunk, in_features)
        eye = torch.zeros(1, e - s, in_features, device=dev, dtype=dtype)
        eye[0, torch.arange(e - s), torch.arange(s, e)] = 1
        cols.append((qm(eye).float()[0] - b).t())          # [out, e-s]
    return torch.cat(cols, 1), b


def int8_rows(t):
    """Symmetric per-row INT8 quantize-dequantize (fp32 in, fp32 out)."""
    s = (t.abs().amax(1, keepdim=True) / 127.0).clamp_min(1e-12)
    return torch.round(t / s).clamp(-127, 127) * s


def sums(model):
    ls = layers_of(model)
    shp = [tuple(_get(ls[0], p).weight.shape) for p in PROJ]
    return dict(sum_in_out=sum(o + i for o, i in shp) * len(ls), sum_out=sum(o for o, _ in shp) * len(ls), n_mat=len(PROJ) * len(ls))


def lorc_bytes(S, r):
    """INT8 U [out,r] and V [r,in] + one fp16 scale per row of each."""
    return r * S['sum_in_out'] + 2 * (S['sum_out'] + r * S['n_mat'])


def matched_rank(S, budget_bytes):
    return max(1, int(round((budget_bytes - 2 * S['sum_out']) / (S['sum_in_out'] + 2 * S['n_mat']))))


class LoRCProjection(nn.Module):
    def __init__(self, quant_mod, U, V):
        super().__init__()
        self.quant_mod = quant_mod
        self.register_buffer('U', U, persistent=False)   # [out, r]
        self.register_buffer('V', V, persistent=False)   # [r, in]

    def forward(self, x):
        y = self.quant_mod(x)
        return y + ((x.to(self.V.dtype) @ self.V.t()) @ self.U.t()).to(y.dtype)


class LoRCSwitch:
    """Builds rank-rmax factors once (kept on CPU), installs rank r <= rmax, restores the original modules."""

    def __init__(self, qmodel, donor, rmax, check_n=8, log=print, parent=None):
        # parent(layer_index, projection) -> parent weight [out,in] in the coordinates of the quantized module (AWQ rescales channels);
        # None: the donor's own weight.
        self.q, self.layers = qmodel, layers_of(qmodel)
        self.dtype = next(p.dtype for p in qmodel.get_input_embeddings().parameters())
        dl = layers_of(donor)
        if len(dl) != len(self.layers):
            raise RuntimeError('layer count mismatch')
        self.orig = [[_get(l, p) for p in PROJ] for l in self.layers]
        self.fac, self.stats = [], dict(dequant_s=0.0, svd_s=0.0, max_dequant_relerr=0.0)
        t_all = time.time()
        for li, (ql, fl) in enumerate(zip(self.layers, dl)):
            row = []
            for p in PROJ:
                qm, fm = _get(ql, p), _get(fl, p)
                out_f, in_f = fm.weight.shape
                dev = _dev(qm)
                t0 = time.time()
                What, bias = dequant_weight(qm, in_f, self.dtype)
                if What.shape != (out_f, in_f):
                    raise RuntimeError(f'layer {li} {p}: dequantized shape {tuple(What.shape)} != {(out_f, in_f)}')
                x = torch.randn(check_n, in_f, device=dev, generator=torch.Generator(device=dev).manual_seed(li)).to(self.dtype)
                ref = qm(x[None]).float()[0]
                rec = x.float() @ What.t() + bias
                rel = float((ref - rec).norm() / ref.norm().clamp_min(1e-12))
                self.stats['max_dequant_relerr'] = max(self.stats['max_dequant_relerr'], rel)
                if rel > 2e-2:
                    raise RuntimeError(f'layer {li} {p}: dequantization check failed (rel err {rel:.3g})')
                self.stats['dequant_s'] += time.time() - t0
                t0 = time.time()
                E = (fm.weight if parent is None else parent(li, p)).detach().to(dev, torch.float32) - What
                del What
                Uf, S, Vh = torch.linalg.svd(E, full_matrices=False)
                k = min(rmax, S.numel()); rs = S[:k].sqrt()
                row.append(((Uf[:, :k] * rs).cpu(), (rs[:, None] * Vh[:k]).cpu()))
                del E, Uf, S, Vh
                if dev.type == 'cuda':
                    torch.cuda.synchronize()
                self.stats['svd_s'] += time.time() - t0
            self.fac.append(row)
        self.stats['build_s'] = time.time() - t_all
        log(f"[LORC] factors built: layers={len(self.layers)} rmax={rmax} {self.stats}")

    @torch.no_grad()
    def install(self, r):
        for l, row, orig in zip(self.layers, self.fac, self.orig):
            for p, (U, V), qm in zip(PROJ, row, orig):
                if r > U.shape[1]:
                    raise ValueError(f'rank {r} > built rmax {U.shape[1]}')
                dev = _dev(qm)
                Uq = int8_rows(U[:, :r]).to(dev, self.dtype)
                Vq = int8_rows(V[:r]).to(dev, self.dtype)
                _set(l, p, LoRCProjection(qm, Uq, Vq).eval())

    def reset(self):
        for l, orig in zip(self.layers, self.orig):
            for p, qm in zip(PROJ, orig):
                _set(l, p, qm)
