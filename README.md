# Key and Value Restoration (KVR)

Code for an anonymous submission on reducing the behavioral drift of 4-bit language models. KVR stores the key and value
projections of every decoder layer at 8 bits instead of 4 (one scale per output channel, taken directly from the
full-precision parent) and expands them to dense FP16 layers when the model is loaded. It needs no calibration data and no
training. All other projections keep their 4-bit weights.

![Overview of KVR](assets/overview.png)

*(a) In grouped-query attention, several query heads share one key and one value head, so W<sub>K</sub> and W<sub>V</sub> are small. (b) Offline,
KVR rounds the parent's W<sub>K</sub> and W<sub>V</sub> to 8 bits and replaces only these projections. D is the checkpoint's input scale: AWQ
rescales its inputs, for the other quantizers D is the identity. (c) At load time both are expanded to FP16 once.*

The repository contains code only: no weights, datasets, predictions or result files.

## Installation

Python 3.10. Install PyTorch for the local CUDA version first (the reported runs use 2.4.0), then:

```bash
pip install -r requirements.txt
pip install -r requirements-gptq.txt      # GPTQ checkpoints
pip install -e .
python -m pytest -q                       # CPU, tiny random models, no downloads
```

NF4 needs `bitsandbytes`; AWQ needs `autoawq` (we keep it in a separate environment). BoA and OWQ run from their own
repositories, see below.

## Quick start

```bash
# 1. 4-bit GPTQ checkpoint calibrated on 128 task prompts
python scripts/make_calibration.py --source task --dataset arc_challenge --out calib/arc.jsonl
python scripts/quantize.py --model qwen25_7b --calibration calib/arc.jsonl --out ckpt/qwen25_7b_arc

# 2. 8-bit key/value file; --merge also writes a stand-alone GPTQ + KVR checkpoint
python scripts/build_kvr.py --model qwen25_7b --checkpoint ckpt/qwen25_7b_arc --merge ckpt/qwen25_7b_arc_kvr --out kvr_qwen25_7b.safetensors

# 3. fidelity to the parent
python scripts/evaluate.py --model qwen25_7b --checkpoint ckpt/qwen25_7b_arc --datasets arc_challenge --methods base,kvr,kvr16 --out runs/qwen25_7b
```

From Python:

```python
from kvr.checkpoint import apply_kvr, load_merged
from kvr.models import load_backbone

model = load_merged('ckpt/qwen25_7b_arc_kvr')                          # merged directory, or
model = load_backbone('gptq', 'qwen25_7b', 'ckpt/qwen25_7b_arc')
apply_kvr(model, 'kvr_qwen25_7b.safetensors')                          # file on top of the 4-bit checkpoint
```

`load_merged` triggers a Transformers warning about missing key and value tensors. They were removed from the checkpoint
on purpose and are filled from the 8-bit file before the function returns.

## Layout

```text
src/kvr/projections.py     rounding, restorations and controls, storage accounting
src/kvr/checkpoint.py      8-bit file format, merging, loading
src/kvr/lorc.py, qera.py   low-rank baselines
src/kvr/awq.py             aligning parent weights with AWQ's channel scales
src/kvr/fixed_choice.py    benchmarks, prompts, candidate scoring
src/kvr/generation.py      GSM8K, MATH-500, HotpotQA
src/kvr/calibration.py     calibration data for the quantizers and for QERA
src/kvr/metrics.py         JS, Flip, selective prediction, calibration error, intervals
scripts/                   command-line entry points (each has --help)
```

## Models and quantizers

Short names of the ten models are listed in `src/kvr/models.py` (`qwen25_7b`, `llama31_8b`, ...); hub ids and local paths
also work. Use the short names as run directories: `summarize.py` uses them to form the 7B+ group.

| Backbone | How to obtain it | `--backbone` |
|---|---|---|
| GPTQ-Task | `make_calibration.py --source task --dataset D`, then `quantize.py`. One checkpoint per task; TruthfulQA has no training split and uses ARC-Challenge training questions | `gptq` |
| GPTQ-C4, WikiText, RandomQA | `--source c4`, `wikitext`, `randomqa` | `gptq` |
| Boundary, ActOutlier | `--source boundary`, `actoutlier` with `--model` | `gptq` |
| Groups of 64 or 32, 8-bit GPTQ | `quantize.py --group-size 64`, `--bits 8` | `gptq` |
| AWQ | `quantize.py --method awq` with C4 texts | `awq` |
| NF4 | quantized while loading | `nf4` |
| BoA | `external/boa.py --boa-dir <clone of SamsungLabs/BoA>` (Transformers 4.53) | `dense` |
| OWQ | `external/owq.py --owq-dir <clone of xvyaward/owq>`; `--match-kvr` for the budget-matched variant | `dense` |

GPTQ checkpoints run with GPTQModel's Triton kernel, and the reported speed ratios are relative to it. Set
`KVR_GPTQ_BACKEND=torch` to run on a CPU.

## Experiments

`evaluate.py --methods` accepts any combination of:

| Experiment | Methods |
|---|---|
| KVR, KVR-16 | `kvr`, `kvr16` |
| Key and value precision | `int4:kv,int5:kv,int6:kv,kvr,kvr16` |
| Location at 8 bits | `int8:v,int8:vo,int8:qv,int8:qo` |
| Location, interpolated outputs | `mix0.75:q`, `mix0.75:kv`, `mix0.75:vo`, ... |
| Interpolation strength and layer range | `mix0.25:kv`, `mix0.75:kv@early` (`middle`, `late`, `last4`) |
| Whole matrices at FP16 | `fp16:qo`, `fp16:qkvo`, `fp16:random0` to `fp16:random2`, `fp16:late_mlp` |
| LoRC at rank 8 and at KVR's budget | `lorc:r8`, `lorc:scaled` |
| QERA at one and two times KVR's budget | `qera-approx`, `qera-exact`, `qera-exact:2x` |

QERA needs data for its input statistics:

```bash
python scripts/make_calibration.py --source qera --dataset arc_challenge --out calib/qera_arc.jsonl
python scripts/evaluate.py --model qwen25_7b --checkpoint ckpt/qwen25_7b_arc --datasets arc_challenge \
    --methods base,kvr,lorc:scaled,qera-exact,qera-exact:2x --qera-calibration calib/qera_arc.jsonl --out runs/qwen25_7b
```

To fit QERA on the exact token sequences a backbone was calibrated on, pass a `torch.save`d list of token tensors with
`--qera-tokens`.

The six additional benchmarks are `commonsenseqa,boolq,hellaswag,piqa,openbookqa,arc_easy`.

Other experiments:

```bash
# generation: run the parent first; repeat for math500 and hotpotqa
python scripts/quantize.py --model qwen25_7b --generation-task gsm8k --out ckpt/qwen25_7b_gsm8k
for m in parent base kvr kvr16; do
  python scripts/evaluate_generation.py --model qwen25_7b --task gsm8k --method $m --checkpoint ckpt/qwen25_7b_gsm8k --out runs_generation
done

# parent attention or MLP outputs replayed in the quantized model
python scripts/output_replacement.py --model qwen25_7b --checkpoint ckpt/qwen25_7b_c4 --out runs/replacement.csv

# attention patterns of GPTQ and KVR-16 compared with the parent
python scripts/attention_patterns.py --model qwen25_7b --checkpoint ckpt/qwen25_7b_arc --datasets arc_challenge --out runs/attention

# prefill, decoding, memory and construction time; low-rank ranks come from the *_info.json files of evaluate.py
python scripts/benchmark.py --model qwen25_7b --checkpoint ckpt/qwen25_7b_arc --methods base,kvr,lowrank:8 --batch-sizes 1,8,32 --build --out runs/time.csv

# tables: means over models, selective prediction, calibration error, paired intervals
python scripts/summarize.py --runs runs/qwen25_7b runs/llama31_8b --reference kvr --out tables
```

To compare the methods across quantizers, run `summarize.py` once per quantizer and pool the resulting tables:

```bash
python scripts/pool_backbones.py --tables GPTQ-Task=tables/gptq_task/per_cell.csv AWQ=tables/awq/per_cell.csv --round AWQ --out tables/pooled
```

It writes paired differences for each quantizer and pooled over quantizers, the pooled differences without each quantizer in
turn, and relative reductions with intervals.

`summarize.py` reports selective prediction (overlap with the parent's accepted set, AURC and calibration gaps) for every method
in a run directory, including LoRC and QERA. `scripts/diagnostics/` holds an exploratory comparison of weight spectra.

## Notes on reproducing the numbers

- Fixed-choice evaluation loads every model in FP16, scores one prompt at a time and limits prompts to 512 tokens (2,048
  for the additional benchmarks). ARC-Challenge, TruthfulQA and SQuAD 2.0 use their full validation splits.
- `evaluate.py` rounds the parent weights in memory with FP32 scales. `build_kvr.py` stores scales in FP16, two bytes per
  output channel, as counted in the storage figures. The expanded weights can then differ in their last FP16 digits;
  `--scale-dtype fp32` gives identical weights, and `evaluate.py --kvr-file` evaluates a stored file.
- Storage: the `*_info.json` files of `evaluate.py` report the exact tensor bytes added by each update. For NF4, BoA and OWQ the key and value weights
  are counted at their nominal bit width.
- GPTQ quantization is not bitwise reproducible across hardware. Compare updates on the same checkpoint.
- `benchmark.py` reports peak memory separately for prefill and generation. Projections replaced by KVR are freed before
  memory is measured; LoRC and QERA keep the 4-bit projections they correct.
- Speed ratios depend on the kernel, GPU, batch size and sequence length.

## License

MIT for this code. `src/kvr/math_equiv.py` is adapted from the MIT-licensed MATH repository (github.com/hendrycks/math).
Models, datasets and libraries keep their own licenses.
