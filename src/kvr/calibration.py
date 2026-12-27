"""Calibration data for the quantizers and for QERA. KVR itself uses none."""
from __future__ import annotations

import random
from typing import Dict, List

from . import fixed_choice as F

QUESTION_TEMPLATES = (
    'Passage: The city was founded in 1800 and became a port in 1850.\nQuestion: When was the city founded?\nAnswer: 1800',
    'Passage: The article discusses rivers but never states the depth.\nQuestion: How deep is the river?\nAnswer: Unanswerable',
    'Passage: Alice visited Paris in April and Rome in May.\nQuestion: Where did Alice go in April?\nAnswer: Paris',
    'Passage: The study reports accuracy but does not mention calibration.\nQuestion: What was the calibration error?\nAnswer: Unanswerable',
    'Question: Which option is supported by the passage?\nA. The answer is supported.\nB. The answer is not supported.\nAnswer: A',
    'Question: What is 2 + 2?\nAnswer: 4',
    'Passage: The patient had fever and cough. No blood pressure was reported.\nQuestion: What was the blood pressure?\nAnswer: Unanswerable',
    'Passage: The capital of Australia is Canberra.\nQuestion: What is the capital of Australia?\nAnswer: Canberra')


def source_task(dataset: str) -> str:
    """TruthfulQA has no training split; ARC-Challenge training questions are used for it."""
    return 'arc_challenge' if dataset == 'truthfulqa' else dataset


def candidates(dataset: str, n: int, seed: int = F.SEED) -> List[Dict]:
    """Seeded candidate list from the training split, in the evaluation prompt format."""
    task = source_task(dataset)
    shuffle = task in ('arc_challenge', 'boolq', 'hellaswag', 'piqa')
    return F.sample(F.load_split(task, 'train'), task, n, seed, shuffle=shuffle)


def task_random(dataset: str, n: int = 128, seed: int = F.SEED) -> List[str]:
    """GPTQ-Task: n prompts drawn from the candidate pool (512 for the main tasks, 2,048 for the others)."""
    rows = candidates(dataset, 512 if dataset in F.MAIN else 2048, seed)
    random.Random(seed).shuffle(rows)
    return [r['prompt'] for r in rows[:n]]


def task_selected(dataset: str, rule: str, model, tokenizer, n: int = 128, seed: int = F.SEED) -> List[str]:
    """'boundary': high parent entropy minus top-two margin. 'actoutlier': large final hidden-state norms."""
    import torch
    from .models import input_device
    rows = candidates(dataset, 512 if dataset in F.MAIN else 2048, seed)
    keys = []
    for ex in rows:
        if rule == 'boundary':
            r = F.score(model, tokenizer, ex, 1024)
            keys.append(r['entropy'] - r['margin'])
        elif rule == 'actoutlier':
            enc = tokenizer(ex['prompt'], return_tensors='pt', truncation=True, max_length=1024).to(input_device(model))
            with torch.no_grad():
                h = model(**enc, use_cache=False, output_hidden_states=True).hidden_states[-1][0].float()
            keys.append(float(h.norm(dim=-1).max()))
        else:
            raise ValueError(rule)
    order = sorted(range(len(rows)), key=lambda i: keys[i], reverse=True)
    return [rows[i]['prompt'] for i in order[:n]]


def generic(source: str, n: int = 128) -> List[str]:
    """C4: first documents of at least 120 characters, cut to 4,000. WikiText-2: first lines of at least 80 characters.
    RandomQA: eight fixed question templates, cycled and numbered."""
    if source == 'randomqa':
        return [f'{QUESTION_TEMPLATES[i % len(QUESTION_TEMPLATES)]}\nExample index: {i}' for i in range(n)]
    from datasets import load_dataset
    if source == 'c4':
        rows, shortest, cut = load_dataset('allenai/c4', 'en', split='train', streaming=True), 120, 4000
    elif source == 'wikitext':
        rows, shortest, cut = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='train'), 80, None
    else:
        raise ValueError(source)
    out = []
    for r in rows:
        t = str(r['text']).strip()
        if len(t) >= shortest:
            out.append(t[:cut])
            if len(out) == n:
                break
    return out


def qera_texts(dataset: str, tokenizer=None, target_tokens: int = 130000, seed: int = F.SEED) -> List[str]:
    """Data for QERA's input statistics; contains the 128 GPTQ-Task prompts. ARC-Challenge: every distinct training
    question. SQuAD 2.0: the 128 prompts, then further candidates until the Qwen2.5 tokenizer counts target_tokens."""
    if source_task(dataset) == 'arc_challenge':
        return list(dict.fromkeys(r['prompt'] for r in candidates('arc_challenge', None, seed)))
    if dataset != 'squad2_answerability':
        raise ValueError(dataset)
    if tokenizer is None:
        from .models import load_tokenizer
        tokenizer = load_tokenizer('qwen25_05b')
    count = lambda t: len(tokenizer(t, add_special_tokens=False).input_ids)
    texts = list(dict.fromkeys(task_random(dataset, seed=seed)))
    total = sum(map(count, texts))
    for r in candidates(dataset, 4000, seed):
        if total >= target_tokens:
            break
        if r['prompt'] not in texts:
            texts.append(r['prompt'])
            total += count(r['prompt'])
    return texts
