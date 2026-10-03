#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from ucq_svd.common import (
    MAX_NEW_TOKENS,
    MAX_PROMPT_TOKENS,
    append_jsonl,
    environment_record,
    extract_generated_answer,
    extract_gsm8k_gold,
    gsm8k_prompt,
    input_device,
    load_fp_model,
    load_gsm8k,
    load_tokenizer,
    log,
    read_jsonl,
    write_json,
)


def completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    rows = read_jsonl(path)
    ids = [str(r['example_id']) for r in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError(f'Duplicate IDs in partial output: {path}')
    return set(ids)


@torch.inference_mode()
def generate_one(model, tokenizer, prompt: str) -> tuple[str, List[int], float]:
    device = input_device(model)
    enc = tokenizer(
        prompt,
        return_tensors='pt',
        truncation=True,
        max_length=MAX_PROMPT_TOKENS,
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    input_len = int(enc['input_ids'].shape[1])
    start = time.perf_counter()
    sequence = model.generate(
        **enc,
        do_sample=False,
        num_beams=1,
        max_new_tokens=MAX_NEW_TOKENS,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )[0]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    new_ids = sequence[input_len:].detach().cpu().tolist()
    text = tokenizer.decode(new_ids, skip_special_tokens=True)
    return text, [int(x) for x in new_ids], elapsed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-tag', required=True)
    ap.add_argument('--model-id', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--max-examples', type=int, default=-1)
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    predictions = output_dir / 'predictions.jsonl'
    summary_path = output_dir / 'SUMMARY.json'
    done_path = output_dir / 'DONE.json'
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_gsm8k('test')
    total = len(dataset) if args.max_examples < 0 else min(len(dataset), args.max_examples)
    done = completed_ids(predictions)
    if done_path.exists() and len(done) == total:
        log(f'[SKIP] complete FP generation cell: {args.model_tag}')
        return

    tokenizer = load_tokenizer(args.model_id, args.model_tag)
    model = load_fp_model(args.model_id)
    log(f'FP generation start: {args.model_tag}; total={total}; resume={len(done)}')

    for idx in range(total):
        example_id = f'gsm8k:test:{idx}'
        if example_id in done:
            continue
        example = dataset[idx]
        question = str(example['question'])
        prompt = gsm8k_prompt(question)
        gold = extract_gsm8k_gold(str(example['answer']))
        completion, generated_ids, elapsed = generate_one(model, tokenizer, prompt)
        answer = extract_generated_answer(completion)
        row: Dict[str, Any] = {
            'example_id': example_id,
            'dataset_index': idx,
            'question': question,
            'prompt': prompt,
            'gold_answer': gold,
            'completion': completion,
            'generated_ids': generated_ids,
            'extracted_answer': answer,
            'correct': int(bool(answer) and answer == gold),
            'n_generated_tokens': len(generated_ids),
            'generation_seconds': elapsed,
            'ended_with_eos': bool(generated_ids and generated_ids[-1] == tokenizer.eos_token_id),
        }
        append_jsonl(predictions, row)
        if (idx + 1) % 25 == 0 or idx + 1 == total:
            log(f'FP {args.model_tag}: {idx + 1}/{total}')

    rows = read_jsonl(predictions)
    if len(rows) != total:
        raise RuntimeError(f'FP rows={len(rows)} expected={total}')
    expected = [f'gsm8k:test:{i}' for i in range(total)]
    if [r['example_id'] for r in rows] != expected:
        raise RuntimeError('FP output order/coverage mismatch')
    summary = {
        'status': 'DONE',
        'method': 'fp_reference',
        'model_tag': args.model_tag,
        'model_id': args.model_id,
        'dataset': 'gsm8k',
        'n': total,
        'accuracy': float(np.mean([r['correct'] for r in rows])),
        'mean_generated_tokens': float(np.mean([r['n_generated_tokens'] for r in rows])),
        'mean_generation_seconds': float(np.mean([r['generation_seconds'] for r in rows])),
        'total_generation_seconds': float(np.sum([r['generation_seconds'] for r in rows])),
        'answer_extraction_failure_rate': float(np.mean([not bool(r['extracted_answer']) for r in rows])),
        'predictions': str(predictions),
        'environment': environment_record(),
    }
    write_json(summary_path, summary)
    write_json(done_path, summary)
    log(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
