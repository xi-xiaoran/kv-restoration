#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ucq_svd.common import (
    MAX_NEW_TOKENS,
    MAX_PROMPT_TOKENS,
    append_jsonl,
    cache_smoke,
    environment_record,
    extract_generated_answer,
    extract_gsm8k_gold,
    gsm8k_prompt,
    input_device,
    install_kvr_hard,
    install_kvr_soft,
    load_fp_model,
    load_gsm8k,
    load_quant_model,
    load_tokenizer,
    log,
    prefix_agreement,
    read_jsonl,
    token_sequence_distance,
    write_json,
)


def existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    rows = read_jsonl(path)
    ids = [str(r['example_id']) for r in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError(f'Duplicate IDs in {path}')
    return set(ids)


@torch.inference_mode()
def generate_one(model, tokenizer, prompt: str) -> tuple[str, List[int], float]:
    device = input_device(model)
    enc = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=MAX_PROMPT_TOKENS)
    enc = {k: v.to(device) for k, v in enc.items()}
    prompt_len = int(enc['input_ids'].shape[1])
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
    generated = sequence[prompt_len:].detach().cpu().tolist()
    return tokenizer.decode(generated, skip_special_tokens=True), [int(x) for x in generated], elapsed


@torch.inference_mode()
def teacher_forced_metrics(
    fp_model,
    method_model,
    tokenizer,
    prompt: str,
    fp_generated_ids: Sequence[int],
    chunk_positions: int = 8,
) -> Dict[str, float]:
    continuation = [int(x) for x in fp_generated_ids]
    if not continuation:
        return {
            'fp_trajectory_token_count': 0,
            'fp_trajectory_gen_js': float('nan'),
            'fp_trajectory_fp_nll': float('nan'),
            'fp_trajectory_method_nll': float('nan'),
            'fp_trajectory_abs_nll_gap': float('nan'),
            'fp_trajectory_mean_abs_logprob_shift': float('nan'),
            'fp_trajectory_argmax_flip_rate': float('nan'),
        }

    device = input_device(method_model)
    prompt_ids = tokenizer(
        prompt,
        return_tensors='pt',
        truncation=True,
        max_length=MAX_PROMPT_TOKENS,
    )['input_ids'][0].tolist()
    max_context = int(getattr(method_model.config, 'max_position_embeddings', 8192) or 8192)
    max_cont = max(1, max_context - len(prompt_ids) - 1)
    continuation = continuation[:max_cont]
    full_ids = torch.tensor([prompt_ids + continuation], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(full_ids)
    start = len(prompt_ids) - 1
    end = start + len(continuation)
    targets = torch.tensor(continuation, dtype=torch.long, device=device)

    fp_out = fp_model(input_ids=full_ids, attention_mask=attention_mask, use_cache=False)
    method_out = method_model(input_ids=full_ids, attention_mask=attention_mask, use_cache=False)
    fp_logits = fp_out.logits[0, start:end, :]
    method_logits = method_out.logits[0, start:end, :]
    if fp_logits.shape != method_logits.shape:
        raise RuntimeError(f'FP/method teacher-forced logits shape mismatch: {fp_logits.shape} vs {method_logits.shape}')

    js_sum = 0.0
    fp_nll_sum = 0.0
    method_nll_sum = 0.0
    abs_logprob_shift_sum = 0.0
    argmax_flip_sum = 0
    token_count = int(targets.numel())
    log2 = math.log(2.0)

    for lo in range(0, token_count, chunk_positions):
        hi = min(token_count, lo + chunk_positions)
        fp_chunk = fp_logits[lo:hi].float()
        method_chunk = method_logits[lo:hi].float()
        target_chunk = targets[lo:hi]
        log_p = F.log_softmax(fp_chunk, dim=-1)
        log_q = F.log_softmax(method_chunk, dim=-1)
        log_m = torch.logaddexp(log_p, log_q) - log2
        p = log_p.exp()
        q = log_q.exp()
        js = 0.5 * ((p * (log_p - log_m)).sum(dim=-1) + (q * (log_q - log_m)).sum(dim=-1))
        fp_target_logp = log_p.gather(1, target_chunk[:, None]).squeeze(1)
        method_target_logp = log_q.gather(1, target_chunk[:, None]).squeeze(1)
        js_sum += float(js.sum().item())
        fp_nll_sum += float((-fp_target_logp).sum().item())
        method_nll_sum += float((-method_target_logp).sum().item())
        abs_logprob_shift_sum += float((fp_target_logp - method_target_logp).abs().sum().item())
        argmax_flip_sum += int((fp_chunk.argmax(dim=-1) != method_chunk.argmax(dim=-1)).sum().item())
        del fp_chunk, method_chunk, log_p, log_q, log_m, p, q

    del fp_out, method_out, fp_logits, method_logits, full_ids, attention_mask, targets
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    fp_nll = fp_nll_sum / token_count
    method_nll = method_nll_sum / token_count
    return {
        'fp_trajectory_token_count': token_count,
        'fp_trajectory_gen_js': js_sum / token_count,
        'fp_trajectory_fp_nll': fp_nll,
        'fp_trajectory_method_nll': method_nll,
        'fp_trajectory_abs_nll_gap': abs(method_nll - fp_nll),
        'fp_trajectory_mean_abs_logprob_shift': abs_logprob_shift_sum / token_count,
        'fp_trajectory_argmax_flip_rate': argmax_flip_sum / token_count,
    }


def finite_mean(rows: List[Dict[str, Any]], key: str) -> float:
    values = [float(r[key]) for r in rows if key in r and np.isfinite(float(r[key]))]
    return float(np.mean(values)) if values else float('nan')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-tag', required=True)
    ap.add_argument('--model-id', required=True)
    ap.add_argument('--method', required=True, choices=['gptq4_taskrandom', 'kvr_soft_lam0p75', 'kvr_hard_lam1'])
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--fp-predictions', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--max-examples', type=int, default=-1)
    args = ap.parse_args()

    checkpoint = Path(args.checkpoint)
    fp_predictions_path = Path(args.fp_predictions)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / 'predictions.jsonl'
    summary_path = output_dir / 'SUMMARY.json'
    done_path = output_dir / 'DONE.json'

    if not (checkpoint / 'config.json').exists():
        raise FileNotFoundError(f'Missing GPTQ4 checkpoint: {checkpoint}')
    if not fp_predictions_path.exists():
        raise FileNotFoundError(f'Missing FP generation predictions: {fp_predictions_path}')

    dataset = load_gsm8k('test')
    total = len(dataset) if args.max_examples < 0 else min(len(dataset), args.max_examples)
    fp_rows = read_jsonl(fp_predictions_path)
    if len(fp_rows) < total:
        raise RuntimeError(f'FP predictions rows={len(fp_rows)} < required={total}')
    fp_rows = fp_rows[:total]
    expected_ids = [f'gsm8k:test:{idx}' for idx in range(total)]
    if [r['example_id'] for r in fp_rows] != expected_ids:
        raise RuntimeError('FP generation reference order/coverage mismatch')

    done = existing_ids(predictions_path)
    if done_path.exists() and len(done) == total:
        log(f'[SKIP] complete method generation: {args.model_tag} {args.method}')
        return

    tokenizer = load_tokenizer(args.model_id, args.model_tag)
    log(f'Load FP reference/donor: {args.model_tag}')
    fp_model = load_fp_model(args.model_id)
    log(f'Load GPTQ4 backbone: {checkpoint}')
    method_model = load_quant_model(checkpoint)
    if args.method == 'kvr_soft_lam0p75':
        patch_meta = install_kvr_soft(method_model, fp_model, lam=0.75)
    elif args.method == 'kvr_hard_lam1':
        patch_meta = install_kvr_hard(method_model, fp_model)
    else:
        patch_meta = {'method_family': 'gptq4_taskrandom', 'n_replaced_modules': 0, 'lambda': 0.0}
    smoke = cache_smoke(method_model, tokenizer, gsm8k_prompt(str(dataset[0]['question'])))
    if not smoke['pass']:
        raise RuntimeError(f'KV-cache smoke failed: {smoke}')
    write_json(output_dir / 'PATCH_AND_CACHE_AUDIT.json', {'patch_meta': patch_meta, 'cache_smoke': smoke})

    log(f'Method generation start: {args.model_tag} {args.method}; total={total}; resume={len(done)}')
    for idx in range(total):
        example_id = expected_ids[idx]
        if example_id in done:
            continue
        example = dataset[idx]
        question = str(example['question'])
        prompt = gsm8k_prompt(question)
        gold = extract_gsm8k_gold(str(example['answer']))
        fp_row = fp_rows[idx]
        if fp_row['gold_answer'] != gold:
            raise RuntimeError(f'Gold mismatch at {example_id}')
        fp_ids = [int(x) for x in fp_row['generated_ids']]

        completion, generated_ids, generation_seconds = generate_one(method_model, tokenizer, prompt)
        answer = extract_generated_answer(completion)
        tf_metrics = teacher_forced_metrics(fp_model, method_model, tokenizer, prompt, fp_ids)
        row: Dict[str, Any] = {
            'example_id': example_id,
            'dataset_index': idx,
            'gold_answer': gold,
            'fp_extracted_answer': fp_row['extracted_answer'],
            'method_extracted_answer': answer,
            'fp_correct': int(fp_row['correct']),
            'correct': int(bool(answer) and answer == gold),
            'answer_flip': int(answer != fp_row['extracted_answer']),
            'correctness_flip': int(int(bool(answer) and answer == gold) != int(fp_row['correct'])),
            'completion': completion,
            'generated_ids': generated_ids,
            'n_generated_tokens': len(generated_ids),
            'generation_seconds': generation_seconds,
            'token_edit_distance_to_fp': token_sequence_distance(fp_ids, generated_ids),
            'token_prefix_agreement_to_fp': prefix_agreement(fp_ids, generated_ids),
            **tf_metrics,
        }
        append_jsonl(predictions_path, row)
        if (idx + 1) % 10 == 0 or idx + 1 == total:
            log(f'{args.model_tag} {args.method}: {idx + 1}/{total}')

    rows = read_jsonl(predictions_path)
    if len(rows) != total:
        raise RuntimeError(f'Method rows={len(rows)} expected={total}')
    if [r['example_id'] for r in rows] != expected_ids:
        raise RuntimeError('Method output order/coverage mismatch')

    summary = {
        'status': 'DONE',
        'model_tag': args.model_tag,
        'model_id': args.model_id,
        'dataset': 'gsm8k',
        'method': args.method,
        'n': total,
        'accuracy': float(np.mean([r['correct'] for r in rows])),
        'fp_accuracy': float(np.mean([r['fp_correct'] for r in rows])),
        'answer_flip_rate': float(np.mean([r['answer_flip'] for r in rows])),
        'correctness_flip_rate': float(np.mean([r['correctness_flip'] for r in rows])),
        'mean_token_edit_distance_to_fp': float(np.mean([r['token_edit_distance_to_fp'] for r in rows])),
        'mean_token_prefix_agreement_to_fp': float(np.mean([r['token_prefix_agreement_to_fp'] for r in rows])),
        'mean_fp_trajectory_gen_js': finite_mean(rows, 'fp_trajectory_gen_js'),
        'mean_fp_trajectory_abs_nll_gap': finite_mean(rows, 'fp_trajectory_abs_nll_gap'),
        'mean_fp_trajectory_abs_logprob_shift': finite_mean(rows, 'fp_trajectory_mean_abs_logprob_shift'),
        'mean_fp_trajectory_argmax_flip_rate': finite_mean(rows, 'fp_trajectory_argmax_flip_rate'),
        'mean_generation_seconds': float(np.mean([r['generation_seconds'] for r in rows])),
        'mean_generated_tokens': float(np.mean([r['n_generated_tokens'] for r in rows])),
        'answer_extraction_failure_rate': float(np.mean([not bool(r['method_extracted_answer']) for r in rows])),
        'checkpoint': str(checkpoint),
        'fp_predictions': str(fp_predictions_path),
        'patch_meta': patch_meta,
        'cache_smoke': smoke,
        'environment': environment_record(),
    }
    write_json(summary_path, summary)
    write_json(done_path, summary)
    log(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
