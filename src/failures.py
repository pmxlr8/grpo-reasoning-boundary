"""Classify every incorrect sample by its first wrong step.

    python src/failures.py --results results --out results/failures.json

Categories (strict scoring):
  format       no valid 'FINAL: <n>' last line
  answer_only  a FINAL line but no equation before it
  mult / add / sub
               the first equation whose two sides differ; named by the operation on its left side
               ('a * b = c' -> mult, 'c + d = e' -> add, 'e - f = g' -> sub)
  plan         every equation is true but the final answer is wrong (wrong split, copied
               the wrong number, or stopped early)
Equations may be chained ('a * b - c = d - c = e'); each '=' is checked against the next part.
"""
import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path

from reward import INVALID, parse_answer

SAFE = re.compile(r'^[\d\s+\-*()]+$')


def value(expr):
    expr = expr.strip()
    if not expr or not SAFE.match(expr):
        return None
    try:
        return eval(expr, {'__builtins__': {}})  # digits, spaces, + - * and brackets only
    except Exception:
        return None


def classify(text, answer):
    if parse_answer(text) == answer:
        return 'correct'
    if parse_answer(text) == INVALID:
        return 'format'
    lines = [l.strip() for l in text.strip().splitlines()[:-1] if '=' in l]
    if not lines:
        return 'answer_only'
    for line in lines:
        parts = [p.strip() for p in line.replace('\\times', '*').replace('×', '*').split('=')]
        vals = [value(p) for p in parts]
        for left, a, b in zip(parts, vals, vals[1:]):
            if a is not None and b is not None and a != b:
                return 'mult' if '*' in left else 'add' if '+' in left else 'sub'
    return 'plan'


def summarize(samples):
    counts = Counter()
    for s in samples:
        for c in s['completions']:
            counts[classify(c, s['answer'])] += 1
    wrong = sum(v for k, v in counts.items() if k != 'correct')
    return {'samples': sum(counts.values()), 'wrong': wrong,
            'share_of_wrong': {k: round(v / wrong, 3) for k, v in sorted(counts.items()) if k != 'correct' and wrong}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    ap.add_argument('--out', default='results/failures.json')
    a = ap.parse_args()
    report = {}
    for f in sorted(Path(a.results).glob('*/passk_*_samples.jsonl.gz')):
        run, split = f.parent.name, f.name[len('passk_'):-len('_samples.jsonl.gz')]
        with gzip.open(f, 'rt') as fh:
            samples = [json.loads(l) for l in fh]
        if split == 'test':  # the long products are where the methods differ
            samples = [s for s in samples if re.fullmatch(r'\d\d \* \d\d - \d\d', s['expression'])]
            split = 'test_prod'
        report[f'{run}/{split}'] = summarize(samples)
    json.dump(report, open(a.out, 'w'), indent=1)
    for k, v in report.items():
        print(k.ljust(32), v['wrong'], v['share_of_wrong'])


if __name__ == '__main__':
    main()
