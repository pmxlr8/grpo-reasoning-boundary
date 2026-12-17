"""Synthetic arithmetic problems in six formats, with seeded and disjoint splits.

The formats follow the course data from Project 2: two-digit numbers are 10-99, single
digits are 2-9 and every answer is a non-negative integer. Because the data are synthetic,
the label of each problem is computed here.

    python src/data.py            # writes data/{train,val,test}.csv
    python src/data.py --check    # regenerates in memory and compares with data/
"""
import argparse
import csv
import random
from pathlib import Path

KINDS = ('add', 'sub', 'mul', 'addmul', 'submul', 'prod')
LEVEL = {'add': 'easy', 'sub': 'easy', 'mul': 'medium', 'addmul': 'medium',
         'submul': 'hard', 'prod': 'hard', 'prod3': 'held-out'}
PATTERN = {'add': 'a + b', 'sub': 'a - b', 'mul': 'a * i', 'addmul': 'a + i * j',
           'submul': '(a - b) * i', 'prod': 'a * b - c', 'prod3': 'A * b - c'}
SIZES = {'train': 400, 'val': 50, 'test': 100}   # problems per kind
HARD_SIZE = 100  # held-out split: three-digit A, a type that no model trains on
SEED = 2026
DATA = Path(__file__).resolve().parents[1] / 'data'


def sample(kind, rng):
    """Return (expression, answer) for one random problem of the given kind."""
    two = lambda: rng.randint(10, 99)
    one = lambda: rng.randint(2, 9)
    if kind == 'add':
        a, b = two(), two()
        return f'{a} + {b}', a + b
    if kind == 'sub':
        a, b = two(), two()
        while a == b:
            b = two()
        a, b = max(a, b), min(a, b)
        return f'{a} - {b}', a - b
    if kind == 'mul':
        a, i = two(), one()
        return f'{a} * {i}', a * i
    if kind == 'addmul':
        a, i, j = two(), one(), one()
        return f'{a} + {i} * {j}', a + i * j
    if kind == 'submul':
        a, b = two(), two()
        while a == b:
            b = two()
        a, b, i = max(a, b), min(a, b), one()
        return f'({a} - {b}) * {i}', (a - b) * i
    if kind == 'prod':
        a, b, c = two(), two(), two()
        return f'{a} * {b} - {c}', a * b - c
    if kind == 'prod3':
        a, b, c = rng.randint(100, 999), two(), two()
        return f'{a} * {b} - {c}', a * b - c
    raise ValueError(kind)


def build(seed=SEED):
    """Draw unique expressions per kind, then cut them into train, val and test."""
    rng = random.Random(seed)
    splits = {name: [] for name in SIZES}
    for kind in KINDS:
        need = sum(SIZES.values())
        seen, items = set(), []
        while len(items) < need:
            expr, ans = sample(kind, rng)
            if expr not in seen:
                seen.add(expr)
                items.append((expr, ans))
        start = 0
        for name, size in SIZES.items():
            for expr, ans in items[start:start + size]:
                splits[name].append({'kind': kind, 'level': LEVEL[kind], 'expression': expr, 'answer': ans})
            start += size
    for name, rows in splits.items():
        random.Random(f'{seed}-{name}').shuffle(rows)
        for k, r in enumerate(rows):
            r['id'] = f'{name}_{k:04d}'
    # Added after the pilot run with its own random stream, so the three splits above are unchanged.
    rng, seen, hard = random.Random(f'{seed}-hard'), set(), []
    while len(hard) < HARD_SIZE:
        expr, ans = sample('prod3', rng)
        if expr not in seen:
            seen.add(expr)
            hard.append({'id': f'hard_{len(hard):04d}', 'kind': 'prod3', 'level': LEVEL['prod3'],
                         'expression': expr, 'answer': ans})
    splits['hard'] = hard
    return splits


FIELDS = ['id', 'kind', 'level', 'expression', 'answer']


def load(split):
    with open(DATA / f'{split}.csv', newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['answer'] = int(r['answer'])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true', help='compare a fresh build with the saved CSV files')
    a = ap.parse_args()
    splits = build()
    exprs = [r['expression'] for rows in splits.values() for r in rows]
    assert len(exprs) == len(set(exprs)), 'splits overlap'
    if a.check:
        for name, rows in splits.items():
            saved = load(name)
            assert [r['expression'] for r in saved] == [r['expression'] for r in rows], name
            assert [r['answer'] for r in saved] == [r['answer'] for r in rows], name
        print('data/ matches a fresh build with seed', SEED)
        return
    DATA.mkdir(exist_ok=True)
    for name, rows in splits.items():
        with open(DATA / f'{name}.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows({k: r[k] for k in FIELDS} for r in rows)
        print(f'{name}: {len(rows)} problems')


if __name__ == '__main__':
    main()
