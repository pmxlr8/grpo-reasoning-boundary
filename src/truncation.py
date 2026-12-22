"""Share of samples that reached the token limit (cut off before they ended), per run and split.

    python src/truncation.py results/base/passk_test_samples.jsonl.gz --max_new 128
"""
import argparse
import gzip
import json

from transformers import AutoTokenizer

from model import MODEL

ap = argparse.ArgumentParser()
ap.add_argument('files', nargs='+')
ap.add_argument('--max_new', type=int, default=128)
ap.add_argument('--out', default='results/truncation.json')
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(MODEL)
report = {}
for path in a.files:
    with gzip.open(path, 'rt') as f:
        comps = [c for s in map(json.loads, f) for c in s['completions']]
    # Decoding drops special tokens, so a cut-off sample re-encodes to about max_new tokens.
    lengths = [len(ids) for ids in tok(comps, add_special_tokens=False)['input_ids']]
    report[path] = {'samples': len(comps), 'at_limit': sum(n >= a.max_new - 2 for n in lengths) / len(comps)}
    print(path, report[path])
json.dump(report, open(a.out, 'w'), indent=1)
