#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GPTQConfig

from ucq_svd.common import (
    directory_size_bytes,
    environment_record,
    load_tokenizer,
    log,
    patch_gptq_config,
    write_json,
)


def load_texts(path: Path, limit: int) -> list[str]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            obj = json.loads(line)
            rows.append(str(obj['text']))
            if len(rows) >= limit:
                break
    return rows


def existing_bits(checkpoint: Path):
    cfg_path = checkpoint / 'config.json'
    if not cfg_path.exists():
        return None
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    qcfg = cfg.get('quantization_config', {})
    return qcfg.get('bits') if isinstance(qcfg, dict) else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-tag', required=True)
    ap.add_argument('--model-id', required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--bits', type=int, required=True)
    ap.add_argument('--calib-jsonl', required=True)
    ap.add_argument('--calib-size', type=int, default=128)
    ap.add_argument('--group-size', type=int, default=128)
    ap.add_argument('--model-seqlen', type=int, default=1024)
    ap.add_argument('--checkpoint', required=True)
    args = ap.parse_args()

    calibration = Path(args.calib_jsonl)
    checkpoint = Path(args.checkpoint)
    run_dir = checkpoint.parent
    summary_path = run_dir / 'QUANT_SUMMARY.json'
    done_path = run_dir / 'DONE.json'

    if not calibration.exists():
        raise FileNotFoundError(calibration)
    if (checkpoint / 'config.json').exists():
        bits = existing_bits(checkpoint)
        if int(bits) != int(args.bits):
            raise RuntimeError(f'Existing checkpoint bits={bits}, requested bits={args.bits}: {checkpoint}')
        patch_gptq_config(checkpoint)
        if not done_path.exists():
            write_json(done_path, {'status': 'DONE_EXISTING', 'checkpoint': str(checkpoint), 'bits': bits})
        log(f'[SKIP] valid existing checkpoint: {checkpoint}')
        return
    if checkpoint.exists() and any(checkpoint.iterdir()):
        raise RuntimeError(f'Partial nonempty checkpoint exists; refusing overwrite: {checkpoint}')

    texts = load_texts(calibration, args.calib_size)
    if len(texts) != args.calib_size:
        raise RuntimeError(f'Expected {args.calib_size} calibration texts, found {len(texts)}')

    log('=' * 80)
    log(f'Quantize {args.model_tag} × {args.dataset} to GPTQ-{args.bits}bit')
    log('=' * 80)
    log(json.dumps(vars(args), indent=2))

    tokenizer = load_tokenizer(args.model_id, args.model_tag)
    qcfg = GPTQConfig(
        bits=args.bits,
        group_size=args.group_size,
        desc_act=False,
        dataset=texts,
        tokenizer=tokenizer,
        model_seqlen=args.model_seqlen,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        device_map='auto',
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16,
        local_files_only=True,
        quantization_config=qcfg,
    )
    model.eval()
    quantization_seconds = time.time() - start

    checkpoint.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    patch_gptq_config(checkpoint)

    bits_saved = existing_bits(checkpoint)
    if int(bits_saved) != int(args.bits):
        raise RuntimeError(f'Saved checkpoint reports bits={bits_saved}; expected {args.bits}')

    summary = {
        'status': 'DONE',
        'model_tag': args.model_tag,
        'model_id': args.model_id,
        'dataset': args.dataset,
        'bits': args.bits,
        'group_size': args.group_size,
        'desc_act': False,
        'model_seqlen': args.model_seqlen,
        'calib_jsonl': str(calibration),
        'calib_size': len(texts),
        'checkpoint': str(checkpoint),
        'checkpoint_size_bytes': directory_size_bytes(checkpoint),
        'quantization_seconds': quantization_seconds,
        'peak_cuda_allocated_gb': (
            torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        ),
        'environment': environment_record(),
    }
    write_json(summary_path, summary)
    write_json(done_path, summary)
    log(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
