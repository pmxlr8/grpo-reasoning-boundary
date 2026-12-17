"""Add last-integer counts (c_lenient) to pass@k files written before passk.py stored them.

The pilot run saved every completion, so the counts come from the saved samples.

    python src/backfill_lenient.py results/*/passk_test.json
"""
import gzip
import json
import sys

from reward import last_integer

for path in sys.argv[1:]:
    d = json.load(open(path))
    if all('c_lenient' in p for p in d['problems']):
        continue
    with gzip.open(path.replace('.json', '_samples.jsonl.gz'), 'rt') as f:
        samples = {s['id']: s for s in map(json.loads, f)}
    for p in d['problems']:
        s = samples[p['id']]
        assert sum(s['correct']) == p['c'] and len(s['completions']) == p['n']
        p['c_lenient'] = sum(last_integer(c) == s['answer'] for c in s['completions'])
        p['greedy_lenient_ok'] = last_integer(s['greedy']) == s['answer']
    json.dump(d, open(path, 'w'), indent=1)
    print('added c_lenient to', path)
