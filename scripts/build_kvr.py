#!/usr/bin/env python3
"""Build the 8-bit key/value file from the parent weights. No data, no training.

  build_kvr.py --model qwen25_7b --out kvr_int8.safetensors
  build_kvr.py --model qwen25_7b --backbone awq --checkpoint awq/ --out ...    (parent rescaled to the AWQ inputs)
  build_kvr.py --model qwen25_7b --checkpoint gptq/ --merge gptq_kvr/ --out ...  (stand-alone GPTQ + KVR directory)
"""
import argparse
import copy
import time
from pathlib import Path

import torch

from kvr.checkpoint import merge_gptq, save_kvr
from kvr.models import load_backbone, load_parent
from kvr.projections import layers_of

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--model', required=True)
ap.add_argument('--backbone', choices=['gptq', 'awq', 'nf4', 'dense'], default='gptq')
ap.add_argument('--checkpoint', type=Path)
ap.add_argument('--scale-dtype', choices=['fp16', 'fp32'], default='fp16')
ap.add_argument('--merge', type=Path, help='also write a GPTQ checkpoint whose 4-bit K/V tensors are replaced by the 8-bit file')
ap.add_argument('--out', required=True, type=Path)
a = ap.parse_args()
if a.merge and (a.backbone != 'gptq' or a.checkpoint is None):
    ap.error('--merge needs a GPTQ --checkpoint')
parent = load_parent(a.model, device_map='cpu')
if a.backbone == 'awq':
    from kvr.awq import check_rescaling, rescale_parent
    if a.checkpoint is None:
        ap.error('AWQ needs --checkpoint')
    quantized = load_backbone('awq', a.model, a.checkpoint)
    raw = [(copy.deepcopy(l.self_attn.k_proj), copy.deepcopy(l.self_attn.v_proj)) for l in layers_of(parent)]
    rescale_parent(quantized, parent)
    check_rescaling(quantized, parent, raw)
start = time.time()
size = save_kvr(parent, a.out, scale_dtype=dict(fp16=torch.float16, fp32=torch.float32)[a.scale_dtype])
print(f'{a.out}: {size / 1e6:.1f} MB, rounded and written in {time.time() - start:.2f} s')
if a.merge:
    r = merge_gptq(a.checkpoint, a.out, a.merge)
    print(f"{a.merge}: {r['merged_bytes'] / 1e9:.3f} GB, {r['ratio']:.4f} x the GPTQ checkpoint")
