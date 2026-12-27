#!/usr/bin/env python3
"""Free-form generation on GSM8K, MATH-500 or HotpotQA. Run --method parent first; the others compare against it.

Methods: parent, base, and any restoration name accepted by evaluate.py (kvr, kvr16, mix0.75:kv, ...).
Interrupted runs continue with the next batch."""
import argparse
import hashlib
import json
from pathlib import Path

from kvr import generation as G
from kvr.models import load_backbone, load_parent, load_tokenizer
from kvr.projections import ProjectionSwitch, parse_restoration

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--model', required=True)
ap.add_argument('--task', required=True, choices=list(G.TASKS))
ap.add_argument('--method', required=True)
ap.add_argument('--checkpoint', type=Path)
ap.add_argument('--limit', type=int)
ap.add_argument('--max-new-tokens', type=int)
ap.add_argument('--out', required=True, type=Path)
a = ap.parse_args()
r = parse_restoration(a.method)
if r is None and a.method not in ('parent', 'base'):
    ap.error(f'unknown method {a.method}')
if a.method != 'parent' and a.checkpoint is None:
    ap.error('--checkpoint is needed')


def read(p):
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()] if p.exists() else []


folder = a.out / a.model.replace('/', '_') / a.task
folder.mkdir(parents=True, exist_ok=True)
path = folder / f'{a.method.replace(":", "-")}.jsonl'
tok = load_tokenizer(a.model, padding_side='left')
data = G.load_evaluation(a.task, a.limit)
prompts = [G.prompt_ids(tok, a.task, ex) for ex in data]
batches = G.batch_plan(prompts, G.batch_size(a.task, a.model))
reference = {}
if a.method != 'parent':
    reference = {x['example_id']: x for x in read(folder / 'parent.jsonl')}
    if set(reference) != {ex['id'] for ex in data}:
        raise SystemExit('run --method parent on the same examples first')
parent = load_parent(a.model, device_map={'': 0})
model = parent
if a.method != 'parent':
    model = load_backbone('gptq', a.model, a.checkpoint, device_map={'': 0})
    if r:
        ProjectionSwitch(model, parent).install(r)
eos = G.eos_ids(tok, getattr(parent, 'generation_config', None))
done = {x['example_id'] for x in read(path)}
for b, batch in enumerate(batches):
    finished = [data[i]['id'] in done for i in batch]
    if all(finished):
        continue
    if any(finished):
        raise SystemExit(f'{path} ends inside batch {b}; remove its last {sum(finished)} lines to keep batches intact')
    rows = []
    for i, g in zip(batch, G.generate_batch(model, tok, [prompts[i] for i in batch], eos, a.max_new_tokens or G.TASKS[a.task]['max_new_tokens'])):
        ex, text = data[i], tok.decode(g['ids'], skip_special_tokens=True)
        row = dict(example_id=ex['id'], gold=ex['gold'], completion=text, generated_ids=g['ids'], n_tokens=len(g['ids']),
                   truncated=int(g['truncated']), prompt_md5=hashlib.md5(json.dumps(prompts[i]).encode()).hexdigest(),
                   **G.score(a.task, text, ex['gold']))
        if reference:
            p = reference[ex['id']]
            if p['prompt_md5'] != row['prompt_md5']:
                raise SystemExit(f"{ex['id']}: prompt differs from the parent's")
            row.update(answer_flip=int(row['answer'] != p['answer']), correctness_flip=int(row['correct'] != p['correct']),
                       parent_correct=p['correct'], parent_truncated=p['truncated'],
                       **G.teacher_forced(parent, model, prompts[i], p['generated_ids']))
        rows.append(row)
    with open(path, 'a', encoding='utf-8') as f:
        f.write(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows))
    print(f'{a.model} {a.task} {a.method}: batch {b + 1}/{len(batches)}', flush=True)
s = G.summarize(read(path))
path.with_suffix('.summary.json').write_text(json.dumps(s, indent=2))
print(json.dumps(s, indent=2))
