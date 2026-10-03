# Quantization Drift Diagnostics and K/V Restoration

This repository accompanies an anonymous double-blind submission. It contains
the code needed to:

- evaluate uncertainty and behavior drift after post-training quantization;
- compute static-spectrum and attention-relation diagnostics;
- apply KVR-Soft and KVR-Hard to GPTQ models;
- evaluate fixed-choice tasks and GSM8K generation;
- compute calibration, storage, and runtime summaries.

The repository contains code and configuration templates only. It does not
include model weights, quantized checkpoints, datasets, predictions, logs, or
paper results.

## Repository layout

```text
src/ucq_svd/common.py                  KVR implementation and shared utilities
scripts/evaluate_mcqa.py               FP/quantized fixed-choice evaluation
scripts/evaluate_kvr_mcqa.py           KVR-Soft/KVR-Hard fixed-choice evaluation
scripts/quantize_gptq.py               GPTQ4/GPTQ8 checkpoint construction
scripts/diagnostics/                    static-spectrum and attention mismatch
scripts/generation/                     FP and KVR GSM8K generation
scripts/analysis/                       aggregation, calibration, storage, runtime
configs/models.example.yaml            public model IDs and frozen defaults
tests/test_kvr.py                       CPU unit tests for KVR installation
```

## Installation

Create an isolated Python 3.10 environment and install a CUDA-compatible
PyTorch build for the local system first. Then run:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-gptq.txt
python -m pip install -e .
```

The experiments used Python 3.10, PyTorch 2.4, Transformers 4.49,
Datasets 3.6, Accelerate 1.13, NumPy 1.26, and GPTQModel 2.2.
A different CUDA stack may require a compatible PyTorch build.

Models or datasets with access restrictions must be obtained from their
original providers under the applicable licenses.

## Paths and caches

No machine-specific path is hard-coded. The optional environment variables are:

```bash
export UCQ_SVD_OUTPUT_ROOT=/path/to/outputs
export UCQ_SVD_GENERATION_ROOT=/path/to/outputs/generation
export UCQ_SVD_GPTQ8_ROOT=/path/to/outputs/gptq8
export UCQ_SVD_CALIBRATION_ROOT=/path/to/outputs/calibration
export UCQ_SVD_RUNTIME_ROOT=/path/to/outputs/runtime
export HF_HOME=/path/to/huggingface/cache
export HF_DATASETS_CACHE=/path/to/huggingface/datasets
```

Set `UCQ_SVD_LOCAL_FILES_ONLY=1` to prohibit network access and require all
models and datasets to be available locally.

## GPTQ quantization

Prepare a JSONL calibration file with one `text` field per row. GPTQ4 example:

```bash
python scripts/quantize_gptq.py \
  --model-tag qwen25_7b \
  --model-id Qwen/Qwen2.5-7B-Instruct \
  --dataset arc_challenge \
  --bits 4 \
  --calib-jsonl /path/to/calibration.jsonl \
  --calib-size 128 \
  --group-size 128 \
  --model-seqlen 1024 \
  --checkpoint /path/to/checkpoint
```

Use `--bits 8` for the global GPTQ8 baseline.

## Fixed-choice evaluation

The main evaluator supports ARC-Challenge, TruthfulQA multiple choice, and the
SQuAD v2 answerability protocol:

```bash
python scripts/evaluate_mcqa.py \
  --model /path/to/model-or-checkpoint \
  --model-tag qwen25_7b \
  --dataset arc_challenge \
  --quantization gptq_checkpoint \
  --seed 2027 \
  --out-dir /path/to/output
```

KVR-Soft:

```bash
python scripts/evaluate_kvr_mcqa.py \
  --model-id Qwen/Qwen2.5-7B-Instruct \
  --model-tag qwen25_7b \
  --dataset arc_challenge \
  --quant-checkpoint /path/to/gptq4/checkpoint \
  --method kvr_soft \
  --lambda-value 0.75 \
  --output-dir /path/to/output
```

KVR-Hard uses the same command with `--method kvr_hard`.

KVR-Soft computes

```text
(1 - lambda) * projection_quantized(x) + lambda * projection_fp(x)
```

for K and V at every decoder layer. KVR-Hard replaces the quantized K/V
projection modules with the corresponding FP donor modules. Q and O remain
quantized.

## Diagnostics

Static-spectrum diagnostics:

```bash
python scripts/diagnostics/compute_static_spectrum.py --help
```

Attention-relation diagnostics:

```bash
python scripts/diagnostics/compute_attention_mismatch.py --help
```

These scripts write per-model diagnostic records to user-provided output paths.

## Open-ended generation

First create the FP reference:

```bash
python scripts/generation/evaluate_fp.py \
  --model-tag qwen25_7b \
  --model-id Qwen/Qwen2.5-7B-Instruct \
  --output-dir /path/to/generation/raw/qwen25_7b/fp_reference
```

Then evaluate GPTQ4, KVR-Soft, or KVR-Hard:

```bash
python scripts/generation/evaluate_kvr.py \
  --model-tag qwen25_7b \
  --model-id Qwen/Qwen2.5-7B-Instruct \
  --method kvr_soft_lam0p75 \
  --checkpoint /path/to/gptq4/checkpoint \
  --fp-predictions /path/to/generation/raw/qwen25_7b/fp_reference/predictions.jsonl \
  --output-dir /path/to/generation/raw/qwen25_7b/kvr_soft_lam0p75
```

Valid method names are `gptq4_taskrandom`, `kvr_soft_lam0p75`, and
`kvr_hard_lam1`.

Aggregate generation summaries with:

```bash
python scripts/analysis/aggregate_generation.py \
  --generation-root /path/to/generation \
  --models qwen25_05b,qwen25_1p5b,qwen25_3b,qwen25_7b,qwen25_14b,llama32_1b_instruct,llama32_3b_instruct,llama31_8b_instruct,mistral7b_v03,mistral_nemo_12b \
  --large-models qwen25_7b,qwen25_14b,llama31_8b_instruct,mistral7b_v03,mistral_nemo_12b \
  --output-dir /path/to/aggregate
```

## Reliability, storage, and runtime

`calibration_reliability.py` accepts a manifest containing
`model_tag,dataset,method,predictions,fp_predictions`.

```bash
python scripts/analysis/calibration_reliability.py \
  --manifest /path/to/reliability_manifest.csv \
  --output /path/to/calibration.csv
```

Static artifact accounting:

```bash
python scripts/analysis/estimate_storage.py \
  --fp-model /path/to/fp/safetensors \
  --gptq4-checkpoint /path/to/gptq4/checkpoint \
  --gptq8-checkpoint /path/to/gptq8/checkpoint \
  --output /path/to/storage.json
```

Hardware-dependent runtime measurements:

```bash
python scripts/analysis/benchmark_runtime.py --help
```

Absolute throughput should only be compared on matched hardware and software
configurations.

## Output records

Evaluation scripts produce JSON or JSONL files under paths selected by the
user. Prediction records include example identifiers, labels, predictions,
probability vectors, confidence, margin, entropy, NLL, and correctness.
Generation records additionally include generated token IDs and FP-relative
trajectory metrics. Aggregation scripts consume these records; no result files
are included in this repository.

## Tests

```bash
python -m pytest -q
python -m compileall -q src scripts tests
```

The unit tests use small CPU-only toy modules and do not download models.

## License

The code is released under the MIT License. Third-party models, datasets, and
libraries remain subject to their own licenses.
