"""Free-form generation: GSM8K, MATH-500 and HotpotQA (distractor setting).

Each model uses its own chat template and decodes greedily until an end token or the task's limit. Answers are compared
after normalization. Next-token JS and Token Flip are measured along the parent's own continuation. The GPTQ backbones are
calibrated on 128 sequences of 2,048 tokens of training material in the evaluation's chat format.
"""
from __future__ import annotations

import json
import math
import random
import re
import string
import urllib.request
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from . import math_equiv as ME
from .models import input_device

TASKS = {'gsm8k': dict(n=1319, max_new_tokens=2048), 'math500': dict(n=500, max_new_tokens=2048),
         'hotpotqa': dict(n=1000, max_new_tokens=256)}
MATH_INSTRUCTION = 'Please reason step by step, and put your final answer within \\boxed{}.'
HOTPOT_INSTRUCTION = ('Answer the question using the passages above. Think step by step briefly, then finish with a last line of the '
                      'form "Answer: <answer>". Keep <answer> as short as possible: a name, a date, a number, a few words, or yes/no.')
MAX_PROMPT = 8192           # prompts are never truncated; longer ones stop the run
DATE = '26 Jul 2024'        # fixed, because some chat templates insert the current date
MATH_TRAIN_URL = 'https://media.githubusercontent.com/media/openai/prm800k/main/prm800k/math_splits/train.jsonl'
# The batch composition is fixed per model and task so that the parent and all variants see identical batches.
BATCH = {'qwen25_14b': 24, 'mistral_nemo_12b': 24, 'qwen25_7b': 32, 'llama31_8b': 32, 'mistral_7b': 32}


def batch_size(task: str, model: str) -> int:
    return 16 if task == 'hotpotqa' else BATCH.get(model, 48)


# ---------------------------------------------------------------- GSM8K answers
def normalize_numeric_answer(value: Any) -> str:
    """Canonical form of a number, or an empty string."""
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
        d = Decimal(text)
        if d.is_finite():
            s = format(d.normalize(), 'f')
            if '.' in s:
                s = s.rstrip('0').rstrip('.')
            return '0' if s == '-0' else s
    except (InvalidOperation, ValueError):
        return ''
    return ''


NUM = r'(?<![A-Za-z])[-+]?\$?\d[\d,]*(?:\.\d+)?(?:\s*/\s*[-+]?\d+)?'


def boxed_contents(text: str) -> List[str]:
    """All \\boxed{...} contents with balanced braces (handles \\boxed{\\frac{1}{2}}, \\boxed{\\$18})."""
    out, i = [], 0
    while True:
        j = text.find('\\boxed', i)
        if j < 0:
            return out
        k = j + len('\\boxed')
        while k < len(text) and text[k] == ' ':
            k += 1
        if k >= len(text) or text[k] != '{':
            i = k; continue
        depth, s = 0, k
        for e in range(k, len(text)):
            if text[e] == '{':
                depth += 1
            elif text[e] == '}':
                depth -= 1
                if depth == 0:
                    out.append(text[s + 1:e]); break
        else:
            return out
        i = e + 1


def _from_candidate(c: str) -> str:
    c = re.sub(r'\\frac\{([^{}]+)\}\{([^{}]+)\}', r'\1/\2', c)
    c = re.sub(r'\\(?:text|mathrm|textbf)\{([^{}]*)\}', r'\1', c)
    c = c.replace('\\$', '$').replace('\\%', '').replace('%', '').replace('\\,', '').replace('\\!', '')
    d = normalize_numeric_answer(c)
    if d:
        return d
    nums = re.findall(NUM, c)
    return normalize_numeric_answer(nums[-1]) if nums else ''


def extract_gsm8k(text: str) -> Dict[str, str]:
    """Last boxed answer, then "#### x", then "answer is x", then the last number."""
    b = boxed_contents(text)
    if b:
        a = _from_candidate(b[-1])
        if a:
            return {'answer': a, 'rule': 'boxed'}
    for rule, pat in (('hash', r'####\s*([^\n]+)'),
                      ('answer_is', r'final\s+(?:numeric\s+)?answer\s*(?:is|:|=)\s*([^\n]+)'),
                      ('answer_is', r'answer\s*(?:is|:|=)\s*([^\n]+)')):
        ms = re.findall(pat, text, flags=re.IGNORECASE)
        if ms:
            a = _from_candidate(str(ms[-1]))
            if a:
                return {'answer': a, 'rule': rule}
    nums = re.findall(NUM, text)
    if nums:
        a = normalize_numeric_answer(nums[-1])
        if a:
            return {'answer': a, 'rule': 'last_number'}
    return {'answer': '', 'rule': 'none'}


# ---------------------------------------------------------------- HotpotQA answers
def hotpot_normalize(s: str) -> str:
    """normalize_answer of the official hotpot_evaluate_v1.py."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    return white_space_fix(remove_articles(remove_punc(s.lower())))


def hotpot_f1(prediction: str, ground_truth: str) -> float:
    """f1_score of the official hotpot_evaluate_v1.py (first component)."""
    normalized_prediction = hotpot_normalize(prediction)
    normalized_ground_truth = hotpot_normalize(ground_truth)
    if normalized_prediction in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return 0.0
    if normalized_ground_truth in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return 0.0
    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall)


ANS_LINE = re.compile(r'answer\W{0,4}?[:：][ \t]*([^\n]*)', flags=re.IGNORECASE)


def _clean_span(s: str) -> str:
    return s.strip().strip('*_`"“”\' ').strip()


def hotpot_extract(text: str) -> Dict[str, str]:
    """Text after the last 'Answer:' (rest of that line, or the next non-empty line when the line ends there);
    without such a line, the last non-empty line."""
    ms = list(ANS_LINE.finditer(text))
    if ms:
        m = ms[-1]
        span = _clean_span(m.group(1))
        if not span:
            rest = [x for x in text[m.end():].split('\n') if _clean_span(x)]
            span = _clean_span(rest[0]) if rest else ''
        if span:
            return {'raw_answer': span, 'rule': 'answer_line'}
    lines = [x for x in text.split('\n') if _clean_span(x)]
    if lines:
        return {'raw_answer': _clean_span(lines[-1]), 'rule': 'last_line'}
    return {'raw_answer': '', 'rule': 'none'}


def score(task: str, text: str, gold: str) -> Dict[str, Any]:
    """'answer' is the normalized string compared with the gold answer and with the parent's answer. Empty is incorrect."""
    if task == 'gsm8k':
        a = extract_gsm8k(text)['answer']
        return dict(answer=a, correct=int(a != '' and a == gold))
    if task == 'math500':
        b = ME.remove_boxed(ME.last_boxed_only_string(text))
        if b is None or not b.strip():
            return dict(answer='', correct=0)
        a = ME.norm(b)
        return dict(answer=a, correct=int(a == ME.norm(gold)))
    raw = hotpot_extract(text)['raw_answer']
    a = hotpot_normalize(raw)
    return dict(answer=a, correct=int(bool(a) and a == hotpot_normalize(gold)), f1=hotpot_f1(raw, gold))


# ---------------------------------------------------------------- data
def _hotpot(split: str, n: int) -> List[Dict]:
    from datasets import load_dataset
    ds = load_dataset('hotpotqa/hotpot_qa', 'distractor', split=split)
    rows = []
    for r in ds.select(sorted(random.Random(0).sample(range(len(ds)), n))):
        facts = r['supporting_facts']
        rows.append(dict(id=f"hotpotqa:{r['id']}", question=r['question'], gold=r['answer'], titles=r['context']['title'],
                         sentences=r['context']['sentences'], facts=list(zip(facts['title'], facts['sent_id']))))
    return rows


def load_evaluation(task: str, limit: int = None) -> List[Dict]:
    from datasets import load_dataset
    if task == 'gsm8k':
        rows = [dict(id=f'gsm8k:test:{i}', question=r['question'], gold=normalize_numeric_answer(r['answer'].split('####')[1]))
                for i, r in enumerate(load_dataset('openai/gsm8k', 'main', split='test'))]
    elif task == 'math500':
        rows = [dict(id=f"math500:{r['unique_id']}", question=r['problem'], gold=r['answer'])
                for r in load_dataset('HuggingFaceH4/MATH-500', split='test')]
    else:
        rows = _hotpot('validation', TASKS[task]['n'])
    if len(rows) != TASKS[task]['n']:
        raise RuntimeError(f'{task}: {len(rows)} examples, expected {TASKS[task]["n"]}')
    return rows[:limit]


def load_training(task: str, cache_dir='data') -> List[Dict]:
    """MATH: the training problems of the original split (7,499 rows of the PRM800K file); none is in MATH-500."""
    if task == 'gsm8k':
        from datasets import load_dataset
        return [dict(question=r['question'], solution=r['answer']) for r in load_dataset('openai/gsm8k', 'main', split='train')]
    if task == 'hotpotqa':
        return _hotpot('train', 800)
    path = Path(cache_dir) / 'math_train.jsonl'
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MATH_TRAIN_URL, str(path) + '.tmp')
        Path(str(path) + '.tmp').rename(path)
    rows = [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
    rows = [r for r in rows if r['unique_id'].startswith('train/')]
    if len(rows) != 7499:
        raise RuntimeError(f'{path}: {len(rows)} training problems, expected 7499')
    return [dict(question=r['problem'], solution=r['solution']) for r in rows]


# ---------------------------------------------------------------- prompts and calibration sequences
def user_turn(task: str, ex: Dict) -> str:
    if task != 'hotpotqa':
        return f"{ex['question'].strip()}\n{MATH_INSTRUCTION}"
    passages = '\n\n'.join(f'[{i + 1}] {t}\n{" ".join(x.strip() for x in s)}' for i, (t, s) in enumerate(zip(ex['titles'], ex['sentences'])))
    return f"Passages:\n{passages}\n\nQuestion: {ex['question'].strip()}\n\n{HOTPOT_INSTRUCTION}"


def reference_turn(task: str, ex: Dict):
    """Assistant turn of a training example, or None when the example cannot be used."""
    if task == 'gsm8k':
        solution, _, gold = ex['solution'].partition('####')
        return f"{re.sub(r'<<[^>]*>>', '', solution).strip()}\nThe final answer is \\boxed{{{gold.strip()}}}."
    if task == 'math500':
        return ex['solution'].strip() if ME.last_boxed_only_string(ex['solution']) else None
    by_title, facts = dict(zip(ex['titles'], ex['sentences'])), []
    for title, i in ex['facts']:
        if title not in by_title or not 0 <= int(i) < len(by_title[title]):
            return None
        facts.append(by_title[title][int(i)].strip())
    return f"{' '.join(facts)}\nAnswer: {ex['gold'].strip()}" if facts else None


def chat_ids(tokenizer, messages, add_generation_prompt: bool) -> List[int]:
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, tokenize=True, date_string=DATE)
    return [int(x) for x in (ids['input_ids'] if hasattr(ids, 'keys') else ids)]


def prompt_ids(tokenizer, task: str, ex: Dict) -> List[int]:
    ids = chat_ids(tokenizer, [dict(role='user', content=user_turn(task, ex))], True)
    if len(ids) > MAX_PROMPT:
        raise RuntimeError(f"{ex['id']}: prompt of {len(ids)} tokens exceeds {MAX_PROMPT}")
    return ids


def calibration_sequences(tokenizer, task: str, training: List[Dict], n: int = 128, length: int = 2048) -> List[Dict]:
    """Shuffled training conversations, concatenated and cut into windows. GSM8K starts each window with a new problem."""
    import torch
    order, out, buffer = list(range(len(training))), [], []
    random.Random(0).shuffle(order)
    for j in order:
        reply = reference_turn(task, training[j])
        if reply is None:
            continue
        buffer += chat_ids(tokenizer, [dict(role='user', content=user_turn(task, training[j])), dict(role='assistant', content=reply)], False)
        while len(buffer) >= length and len(out) < n:
            window = torch.tensor([buffer[:length]], dtype=torch.long)
            out.append(dict(input_ids=window, attention_mask=torch.ones_like(window)))
            buffer = [] if task == 'gsm8k' else buffer[length:]
        if len(out) == n:
            return out
    raise RuntimeError(f'{task}: only {len(out)} sequences of {length} tokens')


# ---------------------------------------------------------------- decoding and token-level fidelity
def eos_ids(tok, gen_cfg=None) -> List[int]:
    ids = set()
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    g = getattr(gen_cfg, 'eos_token_id', None) if gen_cfg is not None else None
    if isinstance(g, int):
        ids.add(g)
    elif isinstance(g, (list, tuple)):
        ids.update(int(x) for x in g)
    added = tok.get_added_vocab()          # special/added tokens only (Qwen's ordinary BPE vocab contains '</s>')
    for t in ('<|im_end|>', '<|eot_id|>', '<|end_of_text|>', '</s>', '<|endoftext|>'):
        if t in added or t in tok.all_special_tokens:
            tid = tok.convert_tokens_to_ids(t)
            if tid is not None and tid != tok.unk_token_id:
                ids.add(int(tid))
    return sorted(ids)


def batch_plan(prompts: List[List[int]], bs: int) -> List[List[int]]:
    order = sorted(range(len(prompts)), key=lambda i: (len(prompts[i]), i))
    return [order[i:i + bs] for i in range(0, len(order), bs)]


def generate_batch(model, tok, prompts: List[List[int]], eos: List[int], max_new: int):
    import torch
    dev = input_device(model)
    L = max(len(p) for p in prompts)
    pad = tok.pad_token_id
    ids = torch.full((len(prompts), L), pad, dtype=torch.long)
    att = torch.zeros((len(prompts), L), dtype=torch.long)
    for r, p in enumerate(prompts):
        ids[r, L - len(p):] = torch.tensor(p); att[r, L - len(p):] = 1
    with torch.inference_mode():
        out = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), do_sample=False, num_beams=1,
                             temperature=None, top_p=None, top_k=None, max_new_tokens=max_new,
                             eos_token_id=eos, pad_token_id=pad, use_cache=True)
    res = []
    eos_set = set(eos)
    for r in range(len(prompts)):
        new = out[r, L:].tolist()
        cut = next((k for k, t in enumerate(new) if t in eos_set), None)
        if cut is None:
            gen, ended = new, False
            while gen and gen[-1] == pad and pad not in eos_set:
                gen = gen[:-1]
        else:
            gen, ended = new[:cut + 1], True
        res.append({'ids': [int(x) for x in gen], 'ended_with_eos': ended,
                    'truncated': (not ended) and len(gen) >= max_new})
    return res


def teacher_forced(fp_model, method_model, prompt: List[int], cont: Sequence[int], chunk: int = 16):
    import torch, torch.nn.functional as F
    cont = [int(x) for x in cont]
    if not cont:
        return {'tf_tokens': 0, 'gen_js': float('nan'), 'tok_flip': float('nan'), 'abs_nll_gap': float('nan')}
    dev = input_device(method_model)
    full = torch.tensor([prompt + cont], dtype=torch.long, device=dev)
    s, e = len(prompt) - 1, len(prompt) - 1 + len(cont)
    tgt = torch.tensor(cont, device=dev)
    with torch.inference_mode():
        fl = fp_model(input_ids=full, use_cache=False).logits[0, s:e]
        ml = method_model(input_ids=full, use_cache=False).logits[0, s:e]
        js = flips = fnll = mnll = 0.0
        l2 = math.log(2.0)
        for lo in range(0, len(cont), chunk):
            a, b = fl[lo:lo + chunk].float(), ml[lo:lo + chunk].float()
            lp, lq = F.log_softmax(a, -1), F.log_softmax(b, -1)
            lm = torch.logaddexp(lp, lq) - l2
            js += float((0.5 * ((lp.exp() * (lp - lm)).sum(-1) + (lq.exp() * (lq - lm)).sum(-1))).sum())
            flips += float((a.argmax(-1) != b.argmax(-1)).sum())
            t = tgt[lo:lo + chunk, None]
            fnll += float(-lp.gather(1, t).sum()); mnll += float(-lq.gather(1, t).sum())
    n = len(cont)
    del fl, ml, full
    return {'tf_tokens': n, 'gen_js': js / n, 'tok_flip': flips / n, 'abs_nll_gap': abs(mnll - fnll) / n}


def summarize(rows: List[Dict]) -> Dict[str, float]:
    def mean(key, keep=lambda r: True):
        v = [float(r[key]) for r in rows if keep(r) and r.get(key) is not None and math.isfinite(float(r[key]))]
        return float(np.mean(v)) if v else float('nan')
    out = dict(n=len(rows), accuracy=mean('correct'), truncation_rate=mean('truncated'), mean_generated_tokens=mean('n_tokens'),
               no_answer_rate=float(np.mean([r['answer'] == '' for r in rows])))
    if 'f1' in rows[0]:
        out['f1'] = mean('f1')
    if 'answer_flip' in rows[0]:
        out.update({k: mean(k) for k in ('answer_flip', 'correctness_flip', 'gen_js', 'tok_flip', 'abs_nll_gap', 'parent_correct')})
        complete = lambda r: not r['truncated'] and not r['parent_truncated']
        out.update(answer_flip_both_complete=mean('answer_flip', complete), n_both_complete=sum(map(complete, rows)))
    return out
