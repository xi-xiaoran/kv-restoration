#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path


def directory_size(path: Path) -> int:
    return sum(
        child.stat().st_size
        for child in path.rglob("*")
        if child.is_file()
    )


def safetensor_inventory(path: Path):
    total_bytes = 0
    kv_bytes = 0
    kv_parameters = 0
    kv_tensors = 0
    for file in path.rglob("*.safetensors"):
        with file.open("rb") as handle:
            header_len = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(header_len))
        for key, metadata in header.items():
            if key == "__metadata__":
                continue
            offsets = metadata["data_offsets"]
            tensor_bytes = int(offsets[1]) - int(offsets[0])
            total_bytes += tensor_bytes
            lower = key.lower()
            if ".self_attn.k_proj." in lower or ".self_attn.v_proj." in lower:
                kv_bytes += tensor_bytes
                kv_parameters += math.prod(metadata.get("shape", []))
                kv_tensors += 1
    return {
        "total_tensor_bytes": total_bytes,
        "kv_tensor_bytes": kv_bytes,
        "kv_parameters": kv_parameters,
        "kv_tensors": kv_tensors,
    }


def main():
    ap = argparse.ArgumentParser(
        description="Estimate deployable static storage for GPTQ4, KVR-Soft, KVR-Hard, and GPTQ8."
    )
    ap.add_argument("--fp-model", required=True)
    ap.add_argument("--gptq4-checkpoint", required=True)
    ap.add_argument("--gptq8-checkpoint")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    fp = Path(args.fp_model)
    g4 = Path(args.gptq4_checkpoint)
    fp_inv = safetensor_inventory(fp)
    g4_inv = safetensor_inventory(g4)
    g4_size = directory_size(g4)
    soft_size = g4_size + fp_inv["kv_tensor_bytes"]
    hard_size = (
        g4_size - g4_inv["kv_tensor_bytes"] + fp_inv["kv_tensor_bytes"]
    )
    result = {
        "gptq4_bytes": g4_size,
        "fp_kv_bytes": fp_inv["kv_tensor_bytes"],
        "gptq4_kv_bytes": g4_inv["kv_tensor_bytes"],
        "kvr_soft_bytes": soft_size,
        "kvr_hard_bytes": hard_size,
        "kvr_soft_to_gptq4": soft_size / g4_size,
        "kvr_hard_to_gptq4": hard_size / g4_size,
        "fp_kv_parameters": fp_inv["kv_parameters"],
    }
    if args.gptq8_checkpoint:
        g8_size = directory_size(Path(args.gptq8_checkpoint))
        result["gptq8_bytes"] = g8_size
        result["gptq8_to_gptq4"] = g8_size / g4_size
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
