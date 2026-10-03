#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from ucq_svd.common import (
    input_device,
    install_kvr_hard,
    install_kvr_soft,
    load_fp_model,
    load_quant_model,
)


@torch.inference_mode()
def benchmark(model, vocab_size, batch_size, seq_len, decode_steps, warmup, repeats):
    device = input_device(model)
    input_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, seq_len),
        device=device,
    )
    for _ in range(warmup):
        output = model(input_ids=input_ids, use_cache=True)
        next_id = output.logits[:, -1:].argmax(dim=-1)
        model(
            input_ids=next_id,
            past_key_values=output.past_key_values,
            use_cache=True,
        )
    torch.cuda.synchronize()

    prefill = []
    decode = []
    peaks = []
    for _ in range(repeats):
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        output = model(input_ids=input_ids, use_cache=True)
        torch.cuda.synchronize()
        prefill.append(time.perf_counter() - start)

        past = output.past_key_values
        next_id = output.logits[:, -1:].argmax(dim=-1)
        start = time.perf_counter()
        for _step in range(decode_steps):
            output = model(
                input_ids=next_id,
                past_key_values=past,
                use_cache=True,
            )
            past = output.past_key_values
            next_id = output.logits[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize()
        decode.append(time.perf_counter() - start)
        peaks.append(torch.cuda.max_memory_allocated() / 2**30)

    return {
        "prefill_tokens_per_s": batch_size * seq_len / (sum(prefill) / len(prefill)),
        "decode_tokens_per_s": batch_size * decode_steps / (sum(decode) / len(decode)),
        "decode_latency_per_token_ms": 1000 * (sum(decode) / len(decode)) / decode_steps,
        "peak_alloc_gib": max(peaks),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--quant-checkpoint", required=True)
    ap.add_argument("--method", choices=["gptq4", "kvr_soft", "kvr_hard"], required=True)
    ap.add_argument("--lambda-value", type=float, default=0.75)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--decode-steps", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for runtime benchmarking.")
    model = load_quant_model(Path(args.quant_checkpoint))
    if args.method != "gptq4":
        donor = load_fp_model(args.model_id)
        if args.method == "kvr_soft":
            install_kvr_soft(model, donor, args.lambda_value)
        else:
            install_kvr_hard(model, donor)
        del donor
        torch.cuda.empty_cache()

    result = benchmark(
        model,
        int(model.config.vocab_size),
        args.batch_size,
        args.seq_len,
        args.decode_steps,
        args.warmup,
        args.repeats,
    )
    result.update({
        "method": args.method,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "decode_steps": args.decode_steps,
        "cuda_device": torch.cuda.get_device_name(0),
    })
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
