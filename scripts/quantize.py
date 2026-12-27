#!/usr/bin/env python3
"""Quantize a model with GPTQ or AWQ.

GPTQ: group size --group-size, no activation reordering, calibrated on the texts of --calibration (sequence length 1,024)
or, with --generation-task, on 128 x 2,048 tokens of that task's training conversations. AWQ: zero point, GEMM format, C4
texts; its channel scales are saved next to the checkpoint as awq_scales.pt for the low-rank baselines."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from kvr.models import cleanup, load_tokenizer, resolve, set_gptq_kernel
from kvr.projections import layers_of

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--method', choices=['gptq', 'awq'], default='gptq')
ap.add_argument('--model', required=True, help='short name from kvr.models.MODELS, hub id or path')
ap.add_argument('--calibration', type=Path)
ap.add_argument('--generation-task', choices=['gsm8k', 'math500', 'hotpotqa'])
ap.add_argument('--bits', type=int, default=4)
ap.add_argument('--group-size', type=int, default=128)
ap.add_argument('--out', required=True, type=Path)
a = ap.parse_args()
if (a.calibration is None) == (a.generation_task is None):
    ap.error('give either --calibration or --generation-task')
if a.method == 'awq' and a.calibration is None:
    ap.error('AWQ uses --calibration')
if a.out.exists() and any(a.out.iterdir()):
    raise SystemExit(f'{a.out} is not empty')

tok = load_tokenizer(a.model)
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
if a.calibration:
    data, seqlen = [json.loads(x)['text'] for x in a.calibration.read_text(encoding='utf-8').splitlines() if x.strip()], 1024
else:
    from kvr import generation as G
    data, seqlen = G.calibration_sequences(tok, a.generation_task, G.load_training(a.generation_task)), 2048
start = time.time()
if a.method == 'gptq':
    from transformers import AutoModelForCausalLM, GPTQConfig
    cfg = GPTQConfig(bits=a.bits, group_size=a.group_size, desc_act=False, dataset=data, tokenizer=tok, model_seqlen=seqlen)
    model = AutoModelForCausalLM.from_pretrained(resolve(a.model), device_map='auto', low_cpu_mem_usage=True,
                                                 torch_dtype=torch.float16, quantization_config=cfg)
    q = model.config.quantization_config             # calibration data are not written into config.json
    if isinstance(q, dict):
        q['dataset'] = None
    else:
        q.dataset = None
    model.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    set_gptq_kernel(a.out)
else:
    import awq.quantize.quantizer as AQ
    from awq import AutoAWQForCausalLM
    model = AutoAWQForCausalLM.from_pretrained(resolve(a.model), safetensors=True, device_map='auto')
    recorded, apply_scale = [], AQ.apply_scale

    def record_and_apply(module, scales, input_feat_dict=None):
        recorded.append([(str(p), tuple(map(str, names)), s.detach().float().cpu().clone()) for p, names, s in scales])
        return apply_scale(module, scales, input_feat_dict=input_feat_dict)

    AQ.apply_scale = record_and_apply
    try:
        model.quantize(tok, calib_data=data, quant_config=dict(zero_point=True, q_group_size=a.group_size, w_bit=a.bits, version='GEMM'))
    finally:
        AQ.apply_scale = apply_scale
    if len(recorded) != len(layers_of(model.model)):
        raise RuntimeError('AWQ scales were not recorded for every layer')
    model.save_quantized(str(a.out), safetensors=True)
    tok.save_pretrained(a.out)
    torch.save(recorded, a.out / 'awq_scales.pt')
del model
cleanup()
print(f'{a.method} checkpoint -> {a.out} ({time.time() - start:.0f} s)')
