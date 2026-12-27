#!/usr/bin/env python3
"""Run BoA (github.com/SamsungLabs/BoA, unmodified) and save the result as a Hugging Face checkpoint.

BoA writes the dequantized 4-bit weights back into the model but does not save it; this wrapper adds saving and a check that
every weight matrix of the first block changed and uses at most 2^bits values per row. Mistral models are loaded with BoA's
Llama class, which has the same parameter names. Needs transformers 4.53, to which BoA's modeling files are tied.
Evaluate the checkpoint with `--backbone dense`."""
import argparse
import io
import os
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--boa-dir', required=True)
ap.add_argument('--model', required=True, help='hub id or local path')
ap.add_argument('--out', required=True, type=Path)
ap.add_argument('--bits', type=int, default=4)
ap.add_argument('--sequences', type=int, default=128)
ap.add_argument('--sequence-length', type=int, default=2048)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
out = a.out.resolve()
repo = Path(a.boa_dir).resolve()
sys.path.insert(0, str(repo))
os.chdir(repo)
sys.argv = sys.argv[:1]                              # BoA parses sys.argv on import

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer

if not transformers.__version__.startswith('4.53'):
    raise SystemExit(f'BoA needs transformers 4.53.x, found {transformers.__version__}')
from quantize import boa_fwrd
from utils import model_utils as MU
from utils.data_utils import get_calib_data

name = a.model.rstrip('/').split('/')[-1]
qwen = 'qwen2' in a.model.lower()
if not qwen and not any(k in a.model.lower() for k in ('llama', 'mistral')):
    raise SystemExit(f'unsupported model: {a.model}')
with redirect_stdout(io.StringIO()):
    model = MU.get_qwen2(a.model) if qwen else MU.get_llama(a.model)
model.seqlen = a.sequence_length
model.eval()
cache = out / 'cache'
cache.mkdir(parents=True, exist_ok=True)
args = SimpleNamespace(cache_dir=str(cache), print_memory_usage=False, llm_path=a.model, tokenizer_path=a.model, eval_fp=False,
                       calib_data='c4', nsamples=a.sequences, seqlen=a.sequence_length, seed=a.seed, w_bits=a.bits, w_sym=False,
                       qparam_comput='Hessian', block_v=True, act_order_col=True, act_order_row=True, replace=1 / a.sequence_length,
                       lm_eval=False, tasks=[], lm_eval_batch_size=16, llm_name=name, llm_type=name.split('-')[0])
random.seed(a.seed)
np.random.seed(a.seed)
torch.manual_seed(a.seed)
block = MU.get_transformer_blocks(model)[0]
before = {n: p.detach().float().cpu().clone() for n, p in block.named_parameters() if p.dim() == 2}
data = get_calib_data(args)
options = dict(qparam_comput='Hessian', block_v=True, act_order_col=True, act_order_row=True)
boa_fwrd(model, data, dict(w_bits=a.bits, w_sym=False), options, dict(replace=args.replace), args)
for n, p in block.named_parameters():
    if p.dim() == 2:
        w = p.detach().float().cpu()
        if not torch.isfinite(w).all() or torch.equal(w, before[n]) or max(torch.unique(r).numel() for r in w[:64]) > 2 ** a.bits:
            raise RuntimeError(f'{n} was not quantized to {a.bits} bits')
model.config.use_cache = True
model.save_pretrained(out / 'checkpoint', safe_serialization=True)
AutoTokenizer.from_pretrained(a.model).save_pretrained(out / 'checkpoint')
print(f'BoA checkpoint -> {out / "checkpoint"}')
