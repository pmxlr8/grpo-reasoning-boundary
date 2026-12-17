"""Tables and figures from the saved pass@k results.

    python src/analyze.py --results results --figures figures

Run folders: base, sft{n}_s{seed}, {init}_rl_s{seed} and {init}_rl_G{G}_s{seed}.
Each holds passk_<split>.json files from passk.py and, for training runs, sft_stats.json or
grpo_stats.json. Two scoring rules are reported: 'strict' (the course parser, which needs a
final 'FINAL: <n>' line) and 'lenient' (the last integer in the text).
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

NAME = re.compile(r'^(?P<init>base|sft\d+)(?:_s(?P<sseed>\d+))?$|^(?P<rinit>base|sft\d+)_rl(?:_G(?P<G>\d+))?_s(?P<seed>\d+)$')
KS = (1, 2, 4, 8, 16, 32, 64)
COUNT = {'strict': 'c', 'lenient': 'c_lenient'}
INITS = ('base', 'sft50', 'sft200', 'sft1600')
LABEL = {'base': 'base', 'sft50': 'SFT 50', 'sft200': 'SFT 200', 'sft1600': 'SFT 1600'}


def parse(run):
    m = NAME.match(run)
    if not m:
        return None
    if m['rinit']:
        return {'init': m['rinit'], 'rl': True, 'G': int(m['G'] or 8), 'seed': int(m['seed'])}
    return {'init': m['init'], 'rl': False, 'G': None, 'seed': int(m['sseed'] or 0)}


def load(results):
    runs = {}
    for folder in sorted(Path(results).iterdir()):
        info = parse(folder.name) if folder.is_dir() else None
        if info is None:
            continue
        evals = {f.stem[len('passk_'):]: json.load(open(f)) for f in folder.glob('passk_*.json')}
        if not evals:
            continue
        stats = {}
        for name in ('grpo_stats.json', 'sft_stats.json'):
            if (folder / name).exists():
                stats = json.load(open(folder / name))
        runs[folder.name] = {**info, 'evals': evals, 'stats': stats}
    return runs


def start_of(run, runs):
    """The run that GRPO started from."""
    r = runs[run]
    name = 'base' if r['init'] == 'base' else f'{r["init"]}_s{r["seed"]}'
    return name if name in runs else None


def passk(problems, k, rule='strict', kinds=None):
    ps = [p for p in problems if kinds is None or p['kind'] in kinds]
    return mean(pass_at_k(p['n'], p[COUNT[rule]], k) for p in ps)


def coverage(problems, rule='strict', kinds=None):
    return sum(p[COUNT[rule]] > 0 for p in problems if kinds is None or p['kind'] in kinds)


def rows_for(runs):
    """One row per (run, evaluation, rule)."""
    rows = []
    for name, r in sorted(runs.items()):
        for ev, d in sorted(r['evals'].items()):
            for rule in ('strict', 'lenient'):
                ps = d['problems']
                if COUNT[rule] not in ps[0]:
                    continue
                row = {'run': name, 'init': r['init'], 'rl': r['rl'], 'G': r['G'], 'seed': r['seed'], 'eval': ev,
                       'rule': rule, 'greedy': mean(p['greedy_ok' if rule == 'strict' else 'greedy_lenient_ok'] for p in ps),
                       'coverage': coverage(ps, rule), 'problems': len(ps)}
                for k in KS:
                    row[f'pass@{k}'] = passk(ps, k, rule)
                if ev == 'test':
                    row['prod pass@1'] = passk(ps, 1, rule, {'prod'})
                    row['prod pass@64'] = passk(ps, 64, rule, {'prod'})
                start = start_of(name, runs) if r['rl'] else None
                if start and ev in runs[start]['evals']:
                    before = {p['id']: p[COUNT[rule]] for p in runs[start]['evals'][ev]['problems']}
                    row['gained'] = sum(before[p['id']] == 0 and p[COUNT[rule]] > 0 for p in ps)
                    row['lost'] = sum(before[p['id']] > 0 and p[COUNT[rule]] == 0 for p in ps)
                if r['stats'].get('log_history'):
                    lens = [h['completions/mean_length'] for h in r['stats']['log_history'] if 'completions/mean_length' in h]
                    row['final_len'] = mean(lens[-4:]) if lens else None
                rows.append(row)
    return rows


def group(rows, keys):
    """Mean and sample standard deviation over seeds for rows that share the keys."""
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for key, rs in groups.items():
        agg = dict(zip(keys, key), seeds=len(rs))
        for col, val in rs[0].items():
            if col in keys or col in ('run', 'seed') or isinstance(val, bool) or not isinstance(val, (int, float)):
                continue
            vals = [r[col] for r in rs if r.get(col) is not None]
            if vals:
                agg[col] = mean(vals)
                agg[col + '_sd'] = stdev(vals) if len(vals) > 1 else 0.0
        out.append(agg)
    return out


def mean_curve(runs, init, rl, ev, rule, G=8, kinds=None):
    cs = [[passk(r['evals'][ev]['problems'], k, rule, kinds) for k in KS] for r in runs.values()
          if r['init'] == init and r['rl'] == rl and (not rl or r['G'] == G) and ev in r['evals']]
    if not cs:
        return None, 0
    return [mean(c[i] for c in cs) for i in range(len(KS))], len(cs)


def fig_base(runs, out):
    """Reproduction: base model vs GRPO from the base model, both scoring rules."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, rule in zip(axes, ('strict', 'lenient')):
        for rl, ev, style, label in ((False, 'test', '--', 'base, 128 tokens'), (False, 'test_long', ':', 'base, 384 tokens'),
                                     (True, 'test', '-', 'base + GRPO')):
            c, n = mean_curve(runs, 'base', rl, ev, rule)
            if c:
                ax.plot(KS, c, style, marker='o', ms=3, label=label + (f' ({n} seeds)' if rl else ''))
        ax.set_xscale('log', base=2)
        ax.set_xticks(KS, [str(k) for k in KS])
        ax.set_title(f'{rule} scoring')
        ax.set_xlabel('k')
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('pass@k on the 600 test problems')
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'base_vs_grpo.png', dpi=170)
    plt.close(fig)


def fig_sft(runs, out):
    """pass@k before and after GRPO for each SFT start, on the test a*b-c problems and the held-out split."""
    panels = [('test', {'prod'}, 'test, a*b-c'), ('hard', None, 'held-out, A*b-c')]
    fig, axes = plt.subplots(len(panels), 3, figsize=(9, 5.6), sharex=True)
    for row, (ev, kinds, title) in enumerate(panels):
        for col, init in enumerate(INITS[1:]):
            ax = axes[row][col]
            for rl, style in ((False, '--'), (True, '-')):
                c, n = mean_curve(runs, init, rl, ev, 'strict', kinds=kinds)
                if c:
                    ax.plot(KS, c, style, marker='o', ms=3, label=('+ GRPO' if rl else 'SFT only') + f' ({n})')
            ax.set_xscale('log', base=2)
            ax.set_xticks(KS, [str(k) for k in KS])
            ax.set_title(f'{LABEL[init]}: {title}', fontsize=9)
            ax.grid(alpha=0.3)
            if row == 1:
                ax.set_xlabel('k')
        axes[row][0].set_ylabel('pass@k')
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'sft_vs_grpo.png', dpi=170)
    plt.close(fig)


def fig_group_size(rows, out):
    """Group-size study: GRPO from the base model with 32 completions per step."""
    agg = [g for g in group([r for r in rows if r['init'] == 'base' and r['rl'] and r['eval'] == 'test'
                             and r['rule'] == 'lenient'], ['G']) if g['seeds']]
    if len(agg) < 2:
        return
    agg.sort(key=lambda g: g['G'])
    fig, ax = plt.subplots(figsize=(4.2, 3))
    for k in (1, 64):
        ax.errorbar([g['G'] for g in agg], [g[f'pass@{k}'] for g in agg], yerr=[g[f'pass@{k}_sd'] for g in agg],
                    marker='o', capsize=3, label=f'pass@{k}')
    base = [r for r in rows if r['run'] == 'base' and r['eval'] == 'test' and r['rule'] == 'lenient']
    if base:
        ax.axhline(base[0]['pass@64'], ls=':', c='gray', label='base pass@64')
    ax.set_xscale('log', base=2)
    ax.set_xticks([g['G'] for g in agg], [str(g['G']) for g in agg])
    ax.set_xlabel('group size G (32 completions per step)')
    ax.set_ylabel('lenient pass@k, test')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / 'group_size.png', dpi=170)
    plt.close(fig)


def fig_transitions(runs, out):
    """Per-problem correct counts (out of 64) before and after GRPO, seed 1."""
    pairs = [('base_rl_s1', 'test', 'lenient', 'base -> GRPO, test'),
             ('sft200_rl_s1', 'hard', 'strict', 'SFT 200 -> GRPO, held-out')]
    pairs = [p for p in pairs if p[0] in runs and p[1] in runs[p[0]]['evals']]
    if not pairs:
        return
    fig, axes = plt.subplots(1, len(pairs), figsize=(4 * len(pairs), 3.6), squeeze=False)
    for ax, (run, ev, rule, title) in zip(axes[0], pairs):
        start = start_of(run, runs)
        before = {p['id']: p[COUNT[rule]] for p in runs[start]['evals'][ev]['problems']}
        pts = [(before[p['id']], p[COUNT[rule]]) for p in runs[run]['evals'][ev]['problems']]
        ax.scatter([b for b, _ in pts], [a for _, a in pts], s=8, alpha=0.4)
        ax.plot([0, 64], [0, 64], c='gray', lw=0.8)
        ax.set_xlabel('correct of 64, before GRPO')
        ax.set_ylabel('correct of 64, after GRPO')
        ax.set_title(f'{title} ({rule})', fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'transitions.png', dpi=170)
    plt.close(fig)


def fig_training(runs, out):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for name, r in sorted(runs.items()):
        lh = r['stats'].get('log_history')
        if not lh or r['seed'] != 1:
            continue
        vc = r['stats']['val_curve']
        axes[0].plot([v['step'] for v in vc], [v['acc'] for v in vc], lw=1, label=name)
        rh = [h for h in lh if 'reward' in h]
        axes[1].plot([h['step'] for h in rh], [h['reward'] for h in rh], lw=1)
        axes[2].plot([h['step'] for h in rh], [h['completions/mean_length'] for h in rh], lw=1)
    for ax, y in zip(axes, ('greedy validation accuracy (strict)', 'mean training reward', 'mean completion tokens')):
        ax.set_xlabel('GRPO step')
        ax.set_ylabel(y)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / 'training.png', dpi=170)
    plt.close(fig)


def table(aggs, cols):
    head = '| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n'
    lines = []
    for g in aggs:
        cells = []
        for c in cols:
            v = g.get(c, '')
            if isinstance(v, float) and c + '_sd' in g and g['seeds'] > 1:
                cells.append(f'{v:.3f} ± {g[c + "_sd"]:.3f}')
            elif isinstance(v, float):
                cells.append(f'{v:.3f}')
            else:
                cells.append(str(v))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return head + '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    ap.add_argument('--figures', default='figures')
    a = ap.parse_args()
    out = Path(a.figures)
    out.mkdir(exist_ok=True)
    runs = load(a.results)
    rows = rows_for(runs)
    order = lambda g: (g['eval'], g['rule'], INITS.index(g['init']), g['rl'], g['G'] or 0)
    aggs = sorted(group(rows, ['eval', 'rule', 'init', 'rl', 'G']), key=order)
    json.dump({'runs': rows, 'conditions': aggs}, open(Path(a.results) / 'summary.json', 'w'), indent=1)
    cols = ['init', 'rl', 'G', 'seeds', 'greedy', 'pass@1', 'pass@8', 'pass@64', 'coverage', 'gained', 'lost']
    md = []
    for ev in ('test', 'test_long', 'hard'):
        for rule in ('strict', 'lenient'):
            sel = [g for g in aggs if g['eval'] == ev and g['rule'] == rule]
            if sel:
                md.append(f'### {ev}, {rule} scoring\n\n' + table(sel, cols))
    (Path(a.results) / 'summary.md').write_text('\n'.join(md))
    print('\n'.join(md))
    fig_base(runs, out)
    fig_sft(runs, out)
    fig_group_size(rows, out)
    fig_transitions(runs, out)
    fig_training(runs, out)


if __name__ == '__main__':
    main()
