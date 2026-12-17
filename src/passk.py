"""Sample n completions per test problem and count the correct ones.

The output keeps, for every problem, the count c of correct samples out of n, plus one greedy
answer. pass@k is computed later from (n, c) with the unbiased estimator in metrics.py.
All completions are saved for the failure analysis.

    python src/passk.py --out results/base/passk_test.json
    python src/passk.py --adapter results/sft200_s1/adapter --out results/sft200_s1/passk_test.json
"""
import argparse
import gzip
import json
import os
import time

import torch

import data
from metrics import curve
from model import generate, load
from prompting import render
from reward import INVALID, parse_answer

ap = argparse.ArgumentParser()
ap.add_argument('--adapter', default=None)
ap.add_argument('--split', default='test')
ap.add_argument('--n', type=int, default=64, help='samples per problem')
ap.add_argument('--temperature', type=float, default=0.6)
ap.add_argument('--top_p', type=float, default=0.95)
ap.add_argument('--max_new', type=int, default=128)
ap.add_argument('--batch', type=int, default=1024, help='sequences per generate call')
ap.add_argument('--limit', type=int, default=0, help='use only the first problems (smoke tests)')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)

rows = data.load(a.split)
if a.limit:
    rows = rows[:a.limit]
model, tok = load(a.adapter, merge=True)
texts = [render(tok, r['expression']) for r in rows]
t0 = time.time()
greedy = generate(model, tok, texts, max_new_tokens=a.max_new, bs=100)
t_greedy = time.time() - t0

torch.manual_seed(a.seed)
per = max(1, a.batch // a.n)  # problems per generate call
problems, samples = [], []
t1 = time.time()
for i in range(0, len(rows), per):
    chunk = rows[i:i + per]
    outs = generate(model, tok, [t for t in texts[i:i + per] for _ in range(a.n)], max_new_tokens=a.max_new,
                    bs=len(chunk) * a.n, sample=True, temperature=a.temperature, top_p=a.top_p)
    for j, r in enumerate(chunk):
        comps = outs[j * a.n:(j + 1) * a.n]
        preds = [parse_answer(c) for c in comps]
        ok = [p == r['answer'] for p in preds]
        g = parse_answer(greedy[i + j])
        problems.append({'id': r['id'], 'kind': r['kind'], 'n': a.n, 'c': sum(ok),
                         'valid': sum(p != INVALID for p in preds), 'greedy_ok': g == r['answer'], 'greedy_pred': g})
        samples.append({'id': r['id'], 'expression': r['expression'], 'answer': r['answer'],
                        'greedy': greedy[i + j], 'completions': comps, 'correct': ok})
    print(f'{min(i + per, len(rows))}/{len(rows)} problems, {time.time() - t1:.0f} s', flush=True)

summary = curve(problems)
result = dict(config=vars(a), seconds_greedy=round(t_greedy, 1), seconds_sampling=round(time.time() - t1, 1),
              greedy_acc=sum(p['greedy_ok'] for p in problems) / len(problems),
              pass_at_k=summary, problems=problems)
json.dump(result, open(a.out, 'w'), indent=1)
with gzip.open(a.out.replace('.json', '_samples.jsonl.gz'), 'wt') as f:
    for s in samples:
        f.write(json.dumps(s) + '\n')
ks = sorted(summary['all'])
print('greedy', round(result['greedy_acc'], 4), '| pass@k', {k: round(summary['all'][k], 4) for k in ks}, flush=True)
