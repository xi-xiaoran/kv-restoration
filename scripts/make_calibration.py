#!/usr/bin/env python3
"""Write a calibration file (JSONL, one `text` per line).

  --source task        128 training prompts of --dataset (GPTQ-Task)
  --source c4 | wikitext | randomqa
  --source boundary | actoutlier     training prompts selected with the parent model (--model)
  --source qera        data for QERA's input statistics on --dataset (arc_challenge, truthfulqa, squad2_answerability)
"""
import argparse
import json
from pathlib import Path

from kvr import calibration as C

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--source', required=True, choices=['task', 'c4', 'wikitext', 'randomqa', 'boundary', 'actoutlier', 'qera'])
ap.add_argument('--dataset')
ap.add_argument('--model')
ap.add_argument('--n', type=int, default=128)
ap.add_argument('--out', required=True, type=Path)
a = ap.parse_args()
if a.source in ('task', 'boundary', 'actoutlier', 'qera') and not a.dataset:
    ap.error(f'--source {a.source} needs --dataset')
if a.source == 'task':
    texts = C.task_random(a.dataset, a.n)
elif a.source == 'qera':
    texts = C.qera_texts(a.dataset)
elif a.source in ('boundary', 'actoutlier'):
    if not a.model:
        ap.error(f'--source {a.source} needs --model')
    from kvr.models import load_parent, load_tokenizer
    texts = C.task_selected(a.dataset, a.source, load_parent(a.model), load_tokenizer(a.model), a.n)
else:
    texts = C.generic(a.source, a.n)
if a.source != 'qera' and len(texts) != a.n:
    raise SystemExit(f'{len(texts)} texts, expected {a.n}')
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(''.join(json.dumps(dict(text=t), ensure_ascii=False) + '\n' for t in texts), encoding='utf-8')
print(f'{len(texts)} texts -> {a.out}')
