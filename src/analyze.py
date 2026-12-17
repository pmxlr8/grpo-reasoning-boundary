"""Tables and figures from the saved pass@k results.

    python src/analyze.py --results results --figures figures

Run names: base, sft{n}_s{seed}, {init}_rl_s{seed}, {init}_rl_G{G}_s{seed}.
Each run folder holds passk_test.json (from passk.py) and, for GRPO runs, grpo_stats.json.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from metrics import pass_at_k

KINDS = ('add', 'sub', 'mul', 'addmul', 'submul', 'prod')
NAME = re.compile(r'^(?P<init>base|sft\d+)(?:_s(?P<sseed>\d+))?$|^(?P<rinit>base|sft\d+)_rl(?:_G(?P<G>\d+))?_s(?P<seed>\d+)$')


def parse(run):
    m = NAME.match(run)
    if not m:
        return None
    if m['rinit']:
        return {'init': m['rinit'], 'rl': True, 'G': int(m['G'] or 8), 'seed': int(m['seed'])}
    return {'init': m['init'], 'rl': False, 'G': None, 'seed': int(m['sseed'] or 0)}


def load(results):
    runs = {}
    for f in sorted(Path(results).glob('*/passk_test.json')):
        info = parse(f.parent.name)
        if info is None:
            continue
        d = json.load(open(f))
        runs[f.parent.name] = {**info, 'problems': d['problems'], 'greedy': d['greedy_acc'], 'n': d['config']['n'],
                               'stats': (json.load(open(f.parent / 'grpo_stats.json'))
                                         if (f.parent / 'grpo_stats.json').exists() else None)}
    return runs


def before(run, runs):
    """The model that GRPO started from."""
    r = runs[run]
    name = 'base' if r['init'] == 'base' else f'{r["init"]}_s{r["seed"]}'
    return name if name in runs else None


def curve(problems, ks, kinds=None):
    ps = [p for p in problems if kinds is None or p['kind'] in kinds]
    return [mean(pass_at_k(p['n'], p['c'], k) for p in ps) for k in ks]


def summarize(runs):
    rows = []
    for name, r in sorted(runs.items()):
        n = r['n']
        row = {'run': name, 'init': r['init'], 'rl': r['rl'], 'G': r['G'], 'seed': r['seed'], 'greedy': r['greedy']}
        for k in (1, 8, n):
            row[f'pass@{k}'] = curve(r['problems'], [k])[0]
            row[f'prod pass@{k}'] = curve(r['problems'], [k], {'prod'})[0]
        row['coverage'] = sum(p['c'] > 0 for p in r['problems'])
        b = before(name, runs) if r['rl'] else None
        if b:
            pb = {p['id']: p['c'] for p in runs[b]['problems']}
            row['gained'] = sum(pb[p['id']] == 0 and p['c'] > 0 for p in r['problems'])
            row['lost'] = sum(pb[p['id']] > 0 and p['c'] == 0 for p in r['problems'])
        rows.append(row)
    return rows


def group(rows, keys):
    """Mean and standard deviation over seeds for rows that share the given keys."""
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for key, rs in groups.items():
        agg = dict(zip(keys, key), seeds=len(rs))
        for col in rs[0]:
            if col in keys or col in ('run', 'seed') or not isinstance(rs[0][col], (int, float)) or isinstance(rs[0][col], bool):
                continue
            vals = [r[col] for r in rs if col in r]
            agg[col] = mean(vals)
            agg[col + '_sd'] = stdev(vals) if len(vals) > 1 else 0.0
        out.append(agg)
    return out


def fig_curves(runs, out):
    """pass@k before and after GRPO for each starting point (mean over seeds)."""
    inits = sorted({r['init'] for r in runs.values()}, key=lambda s: (s != 'base', int(s[3:]) if s != 'base' else 0))
    n = max(r['n'] for r in runs.values())
    ks = [k for k in (1, 2, 4, 8, 16, 32, 64, 128, 256) if k <= n]
    for kinds, tag in ((None, 'all'), ({'prod'}, 'prod')):
        fig, axes = plt.subplots(1, len(inits), figsize=(3.2 * len(inits), 3), sharey=True, squeeze=False)
        for ax, init in zip(axes[0], inits):
            for rl, style in ((False, '--'), (True, '-')):
                cs = [curve(r['problems'], ks, kinds) for r in runs.values()
                      if r['init'] == init and r['rl'] == rl and r['G'] in (None, 8)]
                if cs:
                    m = [mean(c[i] for c in cs) for i in range(len(ks))]
                    ax.plot(ks, m, style, marker='o', ms=3, label=('GRPO' if rl else 'before GRPO') + f' ({len(cs)})')
            ax.set_xscale('log', base=2)
            ax.set_title(init)
            ax.set_xlabel('k')
            ax.grid(alpha=0.3)
        axes[0][0].set_ylabel('pass@k' + ('' if tag == 'all' else ', a*b-c only'))
        axes[0][0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f'passk_{tag}.png', dpi=160)
        plt.close(fig)


def fig_training(runs, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3))
    for name, r in sorted(runs.items()):
        if not r['stats'] or r['G'] != 8:
            continue
        vc = r['stats']['val_curve']
        a1.plot([v['step'] for v in vc], [v['acc'] for v in vc], label=name, lw=1)
        lh = [h for h in r['stats']['log_history'] if 'reward' in h]
        a2.plot([h['step'] for h in lh], [h['reward'] for h in lh], lw=1)
    a1.set_xlabel('GRPO step'); a1.set_ylabel('greedy validation accuracy'); a1.legend(fontsize=6)
    a2.set_xlabel('GRPO step'); a2.set_ylabel('mean training reward')
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / 'training.png', dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    ap.add_argument('--figures', default='figures')
    a = ap.parse_args()
    out = Path(a.figures)
    out.mkdir(exist_ok=True)
    runs = load(a.results)
    rows = summarize(runs)
    summary = {'runs': rows, 'conditions': group(rows, ['init', 'rl', 'G'])}
    json.dump(summary, open(Path(a.results) / 'summary.json', 'w'), indent=1)
    for r in rows:
        print(r['run'].ljust(18), ' '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}'
                                          for k, v in r.items() if k not in ('run', 'init', 'rl', 'G', 'seed')))
    fig_curves(runs, out)
    fig_training(runs, out)


if __name__ == '__main__':
    main()
