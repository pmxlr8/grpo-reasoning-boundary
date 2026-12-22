"""Sample n completions per problem and count the correct ones.

For every problem the output keeps c, the number of correct samples out of n under the strict
course parser, and c_lenient under the last-integer rule (reward.last_integer), plus one greedy
answer. pass@k is computed later from (n, c) with the unbiased estimator in metrics.py.
All completions are saved for the failure analysis.

    python src/passk.py --out_dir results/base --splits test,hard
    python src/passk.py --adapter results/sft200_s1/adapter --out_dir results/sft200_s1
    python src/passk.py --out_dir results/base --max_new 384 --tag long   # writes passk_test_long.json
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
from reward import INVALID, last_integer, parse_answer

ap = argparse.ArgumentParser()
ap.add_argument('--adapter', default=None)
ap.add_argument('--splits', default='test,hard')
ap.add_argument('--n', type=int, default=64, help='samples per problem')
ap.add_argument('--temperature', type=float, default=0.6)
ap.add_argument('--top_p', type=float, default=0.95)
ap.add_argument('--max_new', type=int, default=128)
ap.add_argument('--batch', type=int, default=1024, help='sequences per generate call')
ap.add_argument('--limit', type=int, default=0, help='use only this many problems (smoke tests or splitting a run)')
ap.add_argument('--start', type=int, default=0, help='index of the first problem (to split one evaluation over two GPUs)')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--tag', default='', help='suffix for the output file names')
ap.add_argument('--out_dir', required=True)
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
model, tok = load(a.adapter, merge=True)


def run(split):
    rows = data.load(split)[a.start:]
    if a.limit:
        rows = rows[:a.limit]
    texts = [render(tok, r['expression']) for r in rows]
    t0 = time.time()
    greedy = generate(model, tok, texts, max_new_tokens=a.max_new, bs=100)
    t_greedy = time.time() - t0
    torch.manual_seed(a.seed)
    per = max(1, a.batch // a.n)  # problems per generate call
    problems, samples, t1 = [], [], time.time()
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
                             'c_lenient': sum(last_integer(c) == r['answer'] for c in comps),
                             'valid': sum(p != INVALID for p in preds), 'greedy_ok': g == r['answer'],
                             'greedy_lenient_ok': last_integer(greedy[i + j]) == r['answer'], 'greedy_pred': g})
            samples.append({'id': r['id'], 'expression': r['expression'], 'answer': r['answer'],
                            'greedy': greedy[i + j], 'completions': comps, 'correct': ok})
        print(f'{split}: {min(i + per, len(rows))}/{len(rows)} problems, {time.time() - t1:.0f} s', flush=True)
    summary = curve(problems)
    out = os.path.join(a.out_dir, f'passk_{split}{"_" + a.tag if a.tag else ""}.json')
    result = dict(config={**vars(a), 'split': split}, seconds_greedy=round(t_greedy, 1),
                  seconds_sampling=round(time.time() - t1, 1),
                  greedy_acc=sum(p['greedy_ok'] for p in problems) / len(problems),
                  pass_at_k=summary, problems=problems)
    json.dump(result, open(out, 'w'), indent=1)
    with gzip.open(out.replace('.json', '_samples.jsonl.gz'), 'wt') as f:
        for s in samples:
            f.write(json.dumps(s) + '\n')
    print(split, 'greedy', round(result['greedy_acc'], 4), '| pass@k',
          {k: round(v, 4) for k, v in summary['all'].items()}, flush=True)


for split in a.splits.split(','):
    run(split)
