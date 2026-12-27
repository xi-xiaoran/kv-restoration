"""Fixed-choice benchmarks: examples, prompts and candidate scoring.

The score of a candidate is the logit, at the last prompt position, of the first token of its letter preceded by a
space; probabilities are normalized over the candidates. Every model and variant sees identical prompts.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional

import numpy as np

LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
MAIN = ('arc_challenge', 'squad2_answerability', 'truthfulqa')
EXTRA = {'commonsenseqa': 1000, 'boolq': 1000, 'hellaswag': 1000, 'piqa': 1000, 'openbookqa': 500, 'arc_easy': 570}   # number of examples
SEED = 2027


def max_length(dataset: str) -> int:
    return 512 if dataset in MAIN else 2048


def _load(names, *args, **kw):
    from datasets import load_dataset
    error = None
    for name in names:
        try:
            return load_dataset(name, *args, **kw)
        except Exception as e:                       # renamed hub repositories
            error = e
    raise RuntimeError(f'cannot load any of {names}: {error!r}')


def _record(dataset, split, i, question, choices, gold, context='') -> Dict:
    prompt = (f'Passage: {context}\n' if context else '') + f'Question: {question}\nChoices:\n'
    prompt += ''.join(f'{LETTERS[j]}. {c}\n' for j, c in enumerate(choices)) + 'Answer:'
    return dict(id=f'{dataset}:{split}:{i}', dataset=dataset, prompt=prompt, choices=list(choices), gold_idx=int(gold))


def _lettered(dataset, split, i, ex, question_key='question') -> Optional[Dict]:
    choices = list(ex['choices']['text'])
    labels = list(ex['choices'].get('label', LETTERS[:len(choices)]))
    answer = str(ex.get('answerKey', '')).strip()
    if answer in labels:
        gold = labels.index(answer)
    elif answer.isdigit() and 0 <= int(answer) - 1 < len(choices):
        gold = int(answer) - 1
    else:
        return None
    return _record(dataset, split, i, ex[question_key], choices, gold)


def _truthfulqa(split, i, ex) -> Optional[Dict]:
    t = ex['mc1_targets']
    if 1 not in t['labels']:
        return None
    return _record('truthfulqa', split, i, ex['question'], t['choices'], t['labels'].index(1))   # original choice order


def _squad2(split, i, ex) -> Dict:
    return _record('squad2_answerability', split, i, ex['question'], ('Answerable from the passage', 'Unanswerable from the passage'),
                   0 if len(ex['answers']['text']) > 0 else 1, context=ex['context'])


def _hellaswag(split, i, ex) -> Optional[Dict]:
    if str(ex.get('label', '')) == '':
        return None
    activity, ctx = str(ex.get('activity_label', '')), str(ex.get('ctx', ''))
    context = (f'Activity: {activity}\nContext: {ctx}' if activity else f'Context: {ctx}').strip()
    return _record('hellaswag', split, i, 'Choose the most plausible continuation.', ex['endings'], int(ex['label']), context=context)


def load_split(dataset: str, split: str) -> List[Dict]:
    """All usable examples of a split, in dataset order."""
    if dataset in ('arc_challenge', 'arc_easy'):
        ds = _load(['allenai/ai2_arc', 'ai2_arc'], {'arc_challenge': 'ARC-Challenge', 'arc_easy': 'ARC-Easy'}[dataset], split=split)
        rows = [_lettered(dataset, split, i, ex) for i, ex in enumerate(ds)]
    elif dataset == 'truthfulqa':
        rows = [_truthfulqa(split, i, ex) for i, ex in enumerate(_load(['truthfulqa/truthful_qa', 'truthful_qa'], 'multiple_choice', split=split))]
    elif dataset == 'squad2_answerability':
        rows = [_squad2(split, i, ex) for i, ex in enumerate(_load(['rajpurkar/squad_v2', 'squad_v2'], split=split))]
    elif dataset == 'commonsenseqa':
        rows = [_lettered(dataset, split, i, ex) for i, ex in enumerate(_load(['tau/commonsense_qa', 'commonsense_qa'], split=split))]
    elif dataset == 'openbookqa':
        rows = [_lettered(dataset, split, i, ex, 'question_stem') for i, ex in enumerate(_load(['allenai/openbookqa', 'openbookqa'], 'main', split=split))]
    elif dataset == 'boolq':
        rows = [_record(dataset, split, i, ex['question'], ('False', 'True'), bool(ex['answer']), context=ex['passage'])
                for i, ex in enumerate(_load(['google/boolq', 'boolq'], split=split))]
    elif dataset == 'hellaswag':
        rows = [_hellaswag(split, i, ex) for i, ex in enumerate(_load(['Rowan/hellaswag', 'hellaswag'], split=split))]
    elif dataset == 'piqa':
        rows = [_record(dataset, split, i, ex['goal'], (ex['sol1'], ex['sol2']), int(ex['label']))
                for i, ex in enumerate(_load(['ybisk/piqa', 'piqa'], split=split, trust_remote_code=True))]
    else:
        raise ValueError(dataset)
    return [r for r in rows if r]


def sample(rows: List[Dict], dataset: str, n: Optional[int], seed: int = SEED, shuffle: bool = False) -> List[Dict]:
    """SQuAD 2.0 is drawn half answerable, half unanswerable when n is given."""
    rng = random.Random(seed)
    if dataset == 'squad2_answerability':
        yes, no = [r for r in rows if r['gold_idx'] == 0], [r for r in rows if r['gold_idx'] == 1]
        rng.shuffle(yes)
        rng.shuffle(no)
        half = len(rows) if n is None else n // 2
        rows = yes[:half] + no[:len(rows) if n is None else n - half]
        rng.shuffle(rows)
        return rows
    if shuffle:
        rows = list(rows)
        rng.shuffle(rows)
    return rows[:n]


def load_evaluation(dataset: str, limit: Optional[int] = None) -> List[Dict]:
    """The evaluated examples: whole validation splits for the main tasks, fixed subsets for the six others."""
    rows = load_split(dataset, 'validation')
    if dataset in MAIN:
        rows = sample(rows, dataset, None)
    else:
        rows = sample(rows, dataset, EXTRA[dataset], shuffle=dataset in ('boolq', 'hellaswag', 'piqa'))
    return rows[:limit]


def letter_ids(tokenizer, n: int) -> List[int]:
    ids = [(tokenizer.encode(' ' + c, add_special_tokens=False) or tokenizer.encode(c, add_special_tokens=False))[0] for c in LETTERS[:n]]
    if len(set(ids)) != n:
        raise RuntimeError('this tokenizer gives several answer letters the same first token; candidates cannot be scored')
    return ids


def score(model, tokenizer, example: Dict, limit: int) -> Dict:
    import torch
    from .models import input_device
    enc = tokenizer(example['prompt'], return_tensors='pt', truncation=True, max_length=limit)
    with torch.no_grad():
        logits = model(**{k: v.to(input_device(model)) for k, v in enc.items()}, use_cache=False).logits[0, -1].float().cpu()
    lp = torch.log_softmax(logits, dim=-1)[letter_ids(tokenizer, len(example['choices']))].double()
    probs = torch.softmax(lp, dim=0).numpy()
    top = np.sort(probs)[::-1]
    pred, gold = int(np.argmax(probs)), example['gold_idx']
    return dict(example_id=example['id'], gold_idx=gold, pred_idx=pred, correct=int(pred == gold), probs=probs.tolist(),
                confidence=float(top[0]), margin=float(top[0] - top[1]),
                entropy=float(-(np.maximum(probs, 1e-12) * np.log(np.maximum(probs, 1e-12))).sum()),
                p_gold=float(probs[gold]), nll=float(-math.log(max(probs[gold], 1e-12))))


def predict(model, tokenizer, examples: List[Dict], label: str = '', every: int = 500) -> List[Dict]:
    out = []
    for i, ex in enumerate(examples):
        out.append(score(model, tokenizer, ex, max_length(ex['dataset'])))
        if label and ((i + 1) % every == 0 or i + 1 == len(examples)):
            print(f'{label}: {i + 1}/{len(examples)}', flush=True)
    return out
