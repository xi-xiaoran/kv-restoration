#!/usr/bin/env python3
from __future__ import annotations

import copy
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import time
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = Path(os.environ.get('UCQ_SVD_OUTPUT_ROOT', REPO_ROOT / 'outputs')).expanduser().resolve()
GEN = Path(os.environ.get('UCQ_SVD_GENERATION_ROOT', OUTPUT_ROOT / 'generation')).expanduser().resolve()
GPTQ8 = Path(os.environ.get('UCQ_SVD_GPTQ8_ROOT', OUTPUT_ROOT / 'gptq8')).expanduser().resolve()
CAL = Path(os.environ.get('UCQ_SVD_CALIBRATION_ROOT', OUTPUT_ROOT / 'calibration')).expanduser().resolve()
RUNTIME8 = Path(os.environ.get('UCQ_SVD_RUNTIME_ROOT', OUTPUT_ROOT / 'runtime')).expanduser().resolve()
ROOT = REPO_ROOT
OUT = OUTPUT_ROOT
IMPL = REPO_ROOT

MODELS: Dict[str, str] = {
    'qwen25_05b': 'Qwen/Qwen2.5-0.5B-Instruct',
    'qwen25_1p5b': 'Qwen/Qwen2.5-1.5B-Instruct',
    'qwen25_3b': 'Qwen/Qwen2.5-3B-Instruct',
    'qwen25_7b': 'Qwen/Qwen2.5-7B-Instruct',
    'qwen25_14b': 'Qwen/Qwen2.5-14B-Instruct',
    'llama32_1b_instruct': 'meta-llama/Llama-3.2-1B-Instruct',
    'llama32_3b_instruct': 'meta-llama/Llama-3.2-3B-Instruct',
    'llama31_8b_instruct': 'meta-llama/Llama-3.1-8B-Instruct',
    'mistral7b_v03': 'mistralai/Mistral-7B-Instruct-v0.3',
    'mistral_nemo_12b': 'mistralai/Mistral-Nemo-Instruct-2407',
}
MODEL_ORDER = list(MODELS)
LARGE_MODELS = {
    'qwen25_7b', 'qwen25_14b', 'llama31_8b_instruct',
    'mistral7b_v03', 'mistral_nemo_12b',
}
MAIN_DATASETS = ['arc_challenge', 'squad2_answerability', 'truthfulqa']
SEED = 2027
CALIB_SIZE = 128
CANDIDATE_SIZE = 512
MODEL_SEQLEN = 1024
GROUP_SIZE = 128
MAX_PROMPT_TOKENS = 1024
MAX_NEW_TOKENS = 256
GEN_METHODS = ['gptq4_taskrandom', 'kvr_soft_lam0p75', 'kvr_hard_lam1']


def log(msg: str) -> None:
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}', flush=True)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load module {name} from {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True), encoding='utf-8')
    tmp.replace(path)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    tmp.replace(path)


def cleanup(*objects: Any) -> None:
    for obj in objects:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.synchronize()
        except Exception:
            pass


def directory_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for child in path.rglob('*'):
        try:
            if child.is_file():
                total += child.stat().st_size
        except FileNotFoundError:
            continue
    return total


def local_files_only() -> bool:
    return os.environ.get('UCQ_SVD_LOCAL_FILES_ONLY', '0').lower() in {'1', 'true', 'yes'}

def tokenizer_kwargs(model_tag: str) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        'trust_remote_code': True,
        'use_fast': True,
        'local_files_only': local_files_only(),
    }
    if 'mistral_nemo' in model_tag:
        kwargs['fix_mistral_regex'] = True
    return kwargs


def load_tokenizer(source: str | Path, model_tag: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(source), **tokenizer_kwargs(model_tag))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'left'
    return tok


def patch_gptq_config(path: Path) -> None:
    cfg_path = path / 'config.json'
    if not cfg_path.exists():
        return
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    qcfg = cfg.get('quantization_config')
    if isinstance(qcfg, dict):
        qcfg['backend'] = 'triton'
        qcfg['use_exllama'] = False
        qcfg.pop('exllama_config', None)
        cfg['quantization_config'] = qcfg
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf-8')


def load_fp_model(model_id: str, *, attn: bool = False):
    from transformers import AutoModelForCausalLM
    kwargs: Dict[str, Any] = {
        'trust_remote_code': True,
        'device_map': {'': 0},
        'low_cpu_mem_usage': True,
        'torch_dtype': torch.float16,
        'local_files_only': local_files_only(),
    }
    if attn:
        kwargs['attn_implementation'] = 'eager'
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return model


def load_quant_model(checkpoint: Path, *, attn: bool = False):
    from transformers import AutoModelForCausalLM
    patch_gptq_config(checkpoint)
    kwargs: Dict[str, Any] = {
        'trust_remote_code': True,
        'device_map': {'': 0},
        'low_cpu_mem_usage': True,
        'torch_dtype': torch.float16,
        'local_files_only': local_files_only(),
    }
    if attn:
        kwargs['attn_implementation'] = 'eager'
    model = AutoModelForCausalLM.from_pretrained(str(checkpoint), **kwargs)
    model.eval()
    return model


def input_device(model: nn.Module) -> torch.device:
    for parameter in model.parameters():
        if parameter.device.type != 'meta':
            return parameter.device
    return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def get_layers(model: nn.Module):
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        return model.model.layers
    raise RuntimeError('model.model.layers unavailable')


def get_attn(layer: nn.Module):
    for name in ('self_attn', 'attention', 'attn'):
        if hasattr(layer, name):
            return getattr(layer, name)
    raise RuntimeError('attention module unavailable')


def module_device(module: nn.Module) -> torch.device:
    for parameter in module.parameters(recurse=True):
        if parameter.device.type != 'meta':
            return parameter.device
    for buffer in module.buffers(recurse=True):
        if buffer.device.type != 'meta':
            return buffer.device
    raise RuntimeError('module has no materialized tensor')


class MixedPrecisionProjection(nn.Module):
    """Mixed-precision projection used by KVR-Soft."""
    def __init__(self, quant_mod: nn.Module, fp_mod: nn.Module, lam: float):
        super().__init__()
        self.quant_mod = quant_mod
        self.fp_mod = fp_mod
        self.lam = float(lam)
        self.quant_mod.eval()
        self.fp_mod.eval()
        for p in self.quant_mod.parameters(recurse=True):
            p.requires_grad_(False)
        for p in self.fp_mod.parameters(recurse=True):
            p.requires_grad_(False)

    def forward(self, x):
        yq = self.quant_mod(x)
        yf = self.fp_mod(x)
        if yf.device != yq.device:
            yf = yf.to(device=yq.device)
        if yf.dtype != yq.dtype:
            yf = yf.to(dtype=yq.dtype)
        return (1.0 - self.lam) * yq + self.lam * yf


def install_kvr_soft(q_model: nn.Module, fp_model: nn.Module, lam: float = 0.75) -> Dict[str, Any]:
    q_layers = get_layers(q_model)
    fp_layers = get_layers(fp_model)
    if len(q_layers) != len(fp_layers):
        raise RuntimeError('donor/backbone layer-count mismatch')
    replaced: List[str] = []
    selected_params = 0
    for layer_idx, (q_layer, fp_layer) in enumerate(zip(q_layers, fp_layers)):
        q_attn = get_attn(q_layer)
        fp_attn = get_attn(fp_layer)
        for role in ('k_proj', 'v_proj'):
            q_mod = getattr(q_attn, role)
            fp_copy = copy.deepcopy(getattr(fp_attn, role)).to(device=module_device(q_mod))
            fp_copy.eval()
            for parameter in fp_copy.parameters(recurse=True):
                parameter.requires_grad_(False)
            selected_params += sum(p.numel() for p in fp_copy.parameters(recurse=True))
            setattr(q_attn, role, MixedPrecisionProjection(q_mod, fp_copy, lam))
            replaced.append(f'model.layers.{layer_idx}.self_attn.{role}')
    q_model.eval()
    return {
        'method_family': 'mixed_precision_soft_projection',
        'component': 'kv',
        'scope': 'all',
        'lambda': float(lam),
        'n_layers': len(q_layers),
        'n_replaced_modules': len(replaced),
        'replaced_modules': replaced,
        'fp_selected_params': int(selected_params),
        'fp_storage_fp16_gb': selected_params * 2 / (1024 ** 3),
        'implementation_provenance': 'ucq_svd.common.install_kvr_soft',
    }


def install_kvr_hard(q_model: nn.Module, fp_model: nn.Module) -> Dict[str, Any]:
    """Canonical Direct-Hard: replace quantized K/V projections with FP donor modules."""
    q_layers = get_layers(q_model)
    fp_layers = get_layers(fp_model)
    if len(q_layers) != len(fp_layers):
        raise RuntimeError('donor/backbone layer-count mismatch')
    replaced: List[str] = []
    selected_params = 0
    for layer_idx, (q_layer, fp_layer) in enumerate(zip(q_layers, fp_layers)):
        q_attn = get_attn(q_layer)
        fp_attn = get_attn(fp_layer)
        for role in ('k_proj', 'v_proj'):
            old = getattr(q_attn, role)
            new = copy.deepcopy(getattr(fp_attn, role)).to(device=module_device(old))
            new.eval()
            for parameter in new.parameters(recurse=True):
                parameter.requires_grad_(False)
            selected_params += sum(p.numel() for p in new.parameters(recurse=True))
            setattr(q_attn, role, new)
            replaced.append(f'model.layers.{layer_idx}.self_attn.{role}')
    q_model.eval()
    return {
        'method_family': 'direct_hard_projection_replacement',
        'component': 'kv',
        'scope': 'all',
        'lambda': 1.0,
        'n_layers': len(q_layers),
        'n_replaced_modules': len(replaced),
        'replaced_modules': replaced,
        'fp_selected_params': int(selected_params),
        'fp_storage_fp16_gb': selected_params * 2 / (1024 ** 3),
        'implementation_provenance': 'ucq_svd.common.install_kvr_hard',
    }


@torch.inference_mode()
def cache_smoke(model: nn.Module, tokenizer, prompt: str) -> Dict[str, Any]:
    device = input_device(model)
    enc = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=256)
    enc = {k: v.to(device) for k, v in enc.items()}
    first = model(**enc, use_cache=True)
    next_id = first.logits[:, -1:].argmax(dim=-1)
    second = model(input_ids=next_id, past_key_values=first.past_key_values, use_cache=True)
    passed = bool(
        torch.isfinite(first.logits).all()
        and torch.isfinite(second.logits).all()
        and second.logits.shape[1] == 1
    )
    return {
        'pass': passed,
        'prefill_logits_shape': list(first.logits.shape),
        'decode_logits_shape': list(second.logits.shape),
        'cache_type': type(first.past_key_values).__name__,
    }


def gsm8k_prompt(question: str) -> str:
    return (
        'Solve the following grade-school math problem. Show your reasoning, '
        'then give the final numeric answer on a new line in the exact format '
        '"#### <answer>".\n\n'
        f'Question: {question.strip()}\n'
        'Answer:'
    )


def load_gsm8k(split: str):
    from datasets import load_dataset
    kwargs: Dict[str, Any] = {}
    cache_dir = os.environ.get('HF_DATASETS_CACHE')
    if cache_dir:
        kwargs['cache_dir'] = cache_dir
    return load_dataset('openai/gsm8k', 'main', split=split, **kwargs)


def extract_gsm8k_gold(answer: str) -> str:
    match = re.search(r'####\s*([^\n]+)', answer)
    if not match:
        raise ValueError(f'GSM8K gold answer lacks #### marker: {answer[:160]!r}')
    return normalize_numeric_answer(match.group(1))


def normalize_numeric_answer(value: Any) -> str:
    if value is None:
        return ''
    text = str(value).strip()
    text = text.replace(',', '').replace('$', '').replace('£', '').replace('€', '')
    text = text.replace('−', '-').replace('–', '-')
    text = text.strip().strip('`*_ ').rstrip('.').strip()
    text = re.sub(r'\\boxed\{([^{}]+)\}', r'\1', text)
    text = text.strip('{}[]() ')
    if not text:
        return ''
    try:
        if re.fullmatch(r'[+-]?\d+\s*/\s*[+-]?\d+', text):
            frac = Fraction(text.replace(' ', ''))
            return f'{frac.numerator}/{frac.denominator}'
    except Exception:
        return ''
    try:
        if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)', text):
            return ''
        decimal = Decimal(text)
        if decimal.is_finite():
            normalized = format(decimal.normalize(), 'f')
            if '.' in normalized:
                normalized = normalized.rstrip('0').rstrip('.')
            if normalized == '-0':
                normalized = '0'
            return normalized
    except (InvalidOperation, ValueError):
        return ''
    return ''


def extract_generated_answer(text: str) -> str:
    patterns = [
        r'####\s*([^\n]+)',
        r'\\boxed\{([^{}]+)\}',
        r'final\s+(?:numeric\s+)?answer\s*(?:is|:|=)\s*([^\n]+)',
        r'answer\s*(?:is|:|=)\s*([^\n]+)',
    ]
    numeric_pattern = r'(?<![A-Za-z])[-+]?\$?\d[\d,]*(?:\.\d+)?(?:\s*/\s*[-+]?\d+)?'
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if not matches:
            continue
        candidate = str(matches[-1])
        direct = normalize_numeric_answer(candidate)
        if direct:
            return direct
        nums = re.findall(numeric_pattern, candidate)
        if nums:
            normalized = normalize_numeric_answer(nums[-1])
            if normalized:
                return normalized
    numeric = re.findall(numeric_pattern, text)
    if numeric:
        return normalize_numeric_answer(numeric[-1])
    return ''


def token_sequence_distance(a: Sequence[int], b: Sequence[int]) -> float:
    # Normalized Levenshtein distance over generated token IDs.
    if not a and not b:
        return 0.0
    if not a or not b:
        return 1.0
    if len(a) > len(b):
        a, b = b, a
    previous = list(range(len(a) + 1))
    for j, token_b in enumerate(b, start=1):
        current = [j]
        for i, token_a in enumerate(a, start=1):
            current.append(min(
                current[-1] + 1,
                previous[i] + 1,
                previous[i - 1] + (token_a != token_b),
            ))
        previous = current
    return float(previous[-1] / max(len(a), len(b)))


def prefix_agreement(a: Sequence[int], b: Sequence[int]) -> float:
    denom = max(1, max(len(a), len(b)))
    shared = 0
    for x, y in zip(a, b):
        if x != y:
            break
        shared += 1
    return float(shared / denom)


def ece_from_records(records: Sequence[Dict[str, Any]], bins: int = 15) -> float:
    conf = np.asarray([float(r['confidence']) for r in records], dtype=np.float64)
    corr = np.asarray([float(r['correct']) for r in records], dtype=np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for idx in range(bins):
        lo, hi = edges[idx], edges[idx + 1]
        mask = (conf >= lo) & ((conf < hi) if idx < bins - 1 else (conf <= hi))
        if mask.any():
            ece += float(mask.mean()) * abs(float(conf[mask].mean()) - float(corr[mask].mean()))
    return float(ece)


def brier_from_record(record: Dict[str, Any]) -> float:
    probs = np.asarray(record['probs'], dtype=np.float64)
    onehot = np.zeros_like(probs)
    onehot[int(record['gold_idx'])] = 1.0
    return float(np.square(probs - onehot).sum())


def environment_record() -> Dict[str, Any]:
    return {
        'python': os.sys.version,
        'torch': torch.__version__,
        'torch_cuda': torch.version.cuda,
        'transformers': __import__('transformers').__version__,
        'cuda_available': torch.cuda.is_available(),
        'cuda_device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else '',
    }
