#!/usr/bin/env python3
"""Replace recorded attention or MLP outputs of the quantized model by a fraction alpha of the parent's.

The parent and the quantized model read the same prompt; at every layer the block output becomes
(1 - alpha) * quantized + alpha * parent. The first 128 validation examples per task are used (SQuAD 2.0: 64 answerable and
64 unanswerable) with prompts cut to 256 tokens."""
import argparse
import csv
import json
from pathlib import Path


from kvr import fixed_choice as F
from kvr.metrics import fidelity
from kvr.models import BACKBONES, load_backbone, load_parent, load_tokenizer
from kvr.projections import layers_of


def first(output):
    return output[0] if isinstance(output, tuple) else output


def with_hooks(model, block, hook, run):
    handles = [getattr(l, block).register_forward_hook(lambda m, x, y, i=i: hook(i, y)) for i, l in enumerate(layers_of(model))]
    try:
        return run()
    finally:
        for h in handles:
            h.remove()


def record_outputs(parent, block, run):
    store = {}
    return with_hooks(parent, block, lambda i, y: store.__setitem__(i, first(y).detach()), run), store


def replace_outputs(model, block, store, alpha, run):
    def hook(i, y):
        q = first(y)
        new = (1 - alpha) * q + alpha * store[i].to(device=q.device, dtype=q.dtype)
        return (new,) + tuple(y[1:]) if isinstance(y, tuple) else new
    return with_hooks(model, block, hook, run)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True)
    ap.add_argument('--backbone', choices=BACKBONES, default='gptq')
    ap.add_argument('--checkpoint', type=Path)
    ap.add_argument('--datasets', default=','.join(F.MAIN))
    ap.add_argument('--blocks', default='self_attn,mlp')
    ap.add_argument('--alphas', default='0.25,0.5,0.75,1.0')
    ap.add_argument('--examples', type=int, default=128)
    ap.add_argument('--out', required=True, type=Path)
    a = ap.parse_args()
    tok = load_tokenizer(a.model)
    parent, model = load_parent(a.model), load_backbone(a.backbone, a.model, a.checkpoint)
    blocks, alphas, table = a.blocks.split(','), [float(x) for x in a.alphas.split(',')], []
    for d in a.datasets.split(','):
        examples = F.sample(F.load_split(d, 'validation'), d, a.examples)
        rows = {}
        for ex in examples:
            rows.setdefault(('base', 0.0), []).append(F.score(model, tok, ex, 256))
            for b in blocks:
                p, store = record_outputs(parent, b, lambda: F.score(parent, tok, ex, 256))
                if b == blocks[0]:
                    rows.setdefault(('parent', 0.0), []).append(p)
                for x in alphas:
                    rows.setdefault((b, x), []).append(replace_outputs(model, b, store, x, lambda: F.score(model, tok, ex, 256)))
        reference = rows.pop(('parent', 0.0))
        for (b, x), r in rows.items():
            table.append(dict(model=a.model, dataset=d, block=b, alpha=x, **fidelity(r, reference)))
            print(json.dumps({k: table[-1][k] for k in ('dataset', 'block', 'alpha', 'js', 'flip', 'accuracy')}), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)


if __name__ == '__main__':
    main()
