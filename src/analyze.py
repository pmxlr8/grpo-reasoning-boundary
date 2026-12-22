"""Tables and figures from the saved pass@k results.

    python src/analyze.py --results results --figures figures

Run folders: base, sft{n}_s{seed}, {init}_rl_s{seed}, {init}_rl_G{G}_s{seed} and {init}_rl_G{G}p{P}_s{seed}.
GRPO uses G completions for each of P prompts per step. The defaults are G = 8 and P = 32 / G.
Each holds passk_<split>.json files from passk.py and, for training runs, sft_stats.json or
grpo_stats.json. Two scoring rules are reported: 'strict' (the course parser, which needs a
final 'FINAL: <n>' line) and 'lenient' (the last integer in the text).
"""
import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'legend.fontsize': 7})

from metrics import pass_at_k

NAME = re.compile(r'^(?P<init>base|sft\d+)(?:_s(?P<sseed>\d+))?$'
                  r'|^(?P<rinit>base|sft\d+)_rl(?:_G(?P<G>\d+)(?:p(?P<P>\d+))?)?_s(?P<seed>\d+)$')
KS = (1, 2, 4, 8, 16, 32, 64)
COUNT = {'strict': 'c', 'lenient': 'c_lenient'}
INITS = ('base', 'sft50', 'sft200', 'sft1600')
ANSWER_ONLY = re.compile(r'^\s*FINAL:\s*-?\d+\s*$')  # a bare final line with no working
COLLAPSED = 0.9  # a run counts as collapsed when more than 90% of its test samples are answer-only lines
LABEL = {'base': 'base', 'sft50': 'SFT 50', 'sft200': 'SFT 200', 'sft1600': 'SFT 1600'}


def parse(run):
    m = NAME.match(run)
    if not m:
        return None
    if m['rinit']:
        G = int(m['G'] or 8)
        return {'init': m['rinit'], 'rl': True, 'G': G, 'P': int(m['P'] or 32 // G), 'seed': int(m['seed'])}
    return {'init': m['init'], 'rl': False, 'G': None, 'P': None, 'seed': int(m['sseed'] or 0)}


def answer_only_share(folder):
    """Share of the run's test samples that are a bare 'FINAL: <n>' line."""
    path = folder / 'passk_test_samples.jsonl.gz'
    if not path.exists():
        return None
    with gzip.open(path, 'rt') as f:
        return mean(bool(ANSWER_ONLY.match(c)) for line in f for c in json.loads(line)['completions'])


def load(results):
    runs = {}
    for folder in sorted(Path(results).iterdir()):
        info = parse(folder.name) if folder.is_dir() else None
        if info is None:
            continue
        evals = {f.stem[len('passk_'):]: json.load(open(f)) for f in folder.glob('passk_*.json')}
        halves = [evals.pop(k) for k in ('test_long_a', 'test_long_b') if k in evals]
        if len(halves) == 2:  # one evaluation split over two GPUs
            evals['test_long'] = {**halves[0], 'problems': halves[0]['problems'] + halves[1]['problems']}
        if not evals:
            continue
        stats = {}
        for name in ('grpo_stats.json', 'sft_stats.json'):
            if (folder / name).exists():
                stats = json.load(open(folder / name))
        runs[folder.name] = {**info, 'evals': evals, 'stats': stats, 'answer_only': answer_only_share(folder)}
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
                row = {'run': name, 'init': r['init'], 'rl': r['rl'], 'G': r['G'], 'P': r['P'], 'seed': r['seed'], 'eval': ev,
                       'rule': rule, 'greedy': mean(p['greedy_ok' if rule == 'strict' else 'greedy_lenient_ok'] for p in ps),
                       'coverage': coverage(ps, rule), 'problems': len(ps)}
                for k in KS:
                    row[f'pass@{k}'] = passk(ps, k, rule)
                if ev == 'test':
                    if r['answer_only'] is not None:
                        row['answer_only'] = r['answer_only']
                        row['collapsed'] = int(r['answer_only'] > COLLAPSED)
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


def mean_curve(runs, init, rl, ev, rule, G=8, P=None, kinds=None):
    P = P or 32 // G
    cs = [[passk(r['evals'][ev]['problems'], k, rule, kinds) for k in KS] for r in runs.values()
          if r['init'] == init and r['rl'] == rl and (not rl or (r['G'], r['P']) == (G, P)) and ev in r['evals']]
    if not cs:
        return None, 0
    return [mean(c[i] for c in cs) for i in range(len(KS))], len(cs)


def fig_base(runs, out):
    """Reproduction: base model vs GRPO from the base model, both scoring rules."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, rule in zip(axes, ('strict', 'lenient')):
        for rl, G, ev, style, label in ((False, 8, 'test', '--', 'base, 128 tokens'), (False, 8, 'test_long', ':', 'base, 384 tokens'),
                                        (True, 8, 'test', '-', 'GRPO, G = 8'), (True, 16, 'test', '-', 'GRPO, G = 16')):
            c, n = mean_curve(runs, 'base', rl, ev, rule, G=G)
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
    """GRPO from the base model: lenient test pass@1 and pass@64 of every run against prompts per step P.

    One point per seed, because some settings split into collapsed and non-collapsed runs."""
    sel = [r for r in rows if r['init'] == 'base' and r['rl'] and r['eval'] == 'test' and r['rule'] == 'lenient']
    if len(sel) < 2:
        return
    base = {ev: [r for r in rows if r['run'] == 'base' and r['eval'] == ev and r['rule'] == 'lenient']
            for ev in ('test', 'test_long')}
    shift = {4: 0.94, 8: 1.0, 16: 1.06}
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.4), sharey=True)
    for ax, k in zip(axes, (1, 64)):
        for G, marker in ((4, 's'), (8, 'o'), (16, '^')):
            g = [r for r in sel if r['G'] == G]
            if g:
                ax.scatter([r['P'] * shift[G] for r in g], [r[f'pass@{k}'] for r in g], marker=marker, s=22, alpha=0.8,
                           label=f'G = {G}')
        for ev, ls, label in (('test', ':', 'base, 128 tokens'), ('test_long', '--', 'base, 384 tokens')):
            if base[ev]:
                ax.axhline(base[ev][0][f'pass@{k}'], ls=ls, c='gray', lw=1, label=label)
        ax.set_xscale('log', base=2)
        ax.set_xticks([2, 4, 8], ['2', '4', '8'])
        ax.set_xlim(1.6, 10)
        ax.set_xlabel('prompts per step P')
        ax.set_title(f'lenient pass@{k}, test')
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=6, loc='lower left')
    fig.tight_layout()
    fig.savefig(out / 'group_size.png', dpi=170)
    plt.close(fig)


def fig_transitions(runs, out):
    """Per-problem correct counts (out of 64) before and after GRPO, seed 1."""
    pairs = [('base_rl_s1', 'test', 'lenient', 'base -> GRPO G=8, test'),
             ('base_rl_G16_s1', 'test', 'lenient', 'base -> GRPO G=16, test'),
             ('sft50_rl_s1', 'hard', 'strict', 'SFT 50 -> GRPO, held-out'),
             ('sft1600_rl_s1', 'hard', 'strict', 'SFT 1600 -> GRPO, held-out')]
    pairs = [p for p in pairs if p[0] in runs and p[1] in runs[p[0]]['evals']]
    if not pairs:
        return
    fig, axes = plt.subplots(1, len(pairs), figsize=(3.1 * len(pairs), 3.1), squeeze=False)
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


def fig_training(runs, out, results):
    """GRPO from the base model, seed 1: validation accuracy (all runs) and completion length per step.

    The per-step length comes from the pilot run (G=8, P=4), the control run G=8, P=2 and repeated runs in
    results/curves (G=4, G=16), because the stage-2 runs did not save their training metrics.
    """
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.3))
    curves = [('G = 4, P = 8', 'base_rl_G4_s1', 'curves/G4_s1'), ('G = 8, P = 4', 'base_rl_s1', 'base_rl_s1'),
              ('G = 16, P = 2', 'base_rl_G16_s1', 'curves/G16_s1'), ('G = 8, P = 2', 'base_rl_G8p2_s1', 'base_rl_G8p2_s1')]
    for label, name, log in curves:
        style = '--' if label.endswith('P = 2') and label.startswith('G = 8') else '-'
        if name in runs:
            vc = runs[name]['stats']['val_curve']
            axes[0].plot([v['step'] for v in vc], [v['acc'] for v in vc], style, marker='o', ms=3, lw=1, label=label)
        f = Path(results) / log / 'grpo_stats.json'
        if f.exists():
            lh = [h for h in json.load(open(f))['log_history'] if 'completions/mean_length' in h]
            if lh:
                axes[1].plot([h['step'] for h in lh], [h['completions/mean_length'] for h in lh], style, lw=1, label=label)
    axes[0].set_ylabel('greedy validation accuracy')
    axes[1].set_ylabel('mean completion tokens')
    for ax in axes:
        ax.set_xlabel('GRPO step')
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / 'training.png', dpi=170)
    plt.close(fig)

def paired_deltas(runs, ev='hard', rule='strict'):
    """GRPO minus its own SFT start, per seed, for pass@1 and pass@64."""
    out = {}
    for init in INITS[1:]:
        d1, d64 = [], []
        for name, r in runs.items():
            if r['init'] == init and r['rl'] and (r['G'], r['P']) == (8, 4):
                start = start_of(name, runs)
                if start and ev in r['evals'] and ev in runs[start]['evals']:
                    a, b = r['evals'][ev]['problems'], runs[start]['evals'][ev]['problems']
                    d1.append(passk(a, 1, rule) - passk(b, 1, rule))
                    d64.append(passk(a, 64, rule) - passk(b, 64, rule))
        if d1:
            out[init] = {'seeds': len(d1), 'd_pass@1': mean(d1), 'd_pass@1_sd': stdev(d1) if len(d1) > 1 else 0.0,
                         'd_pass@64': mean(d64), 'd_pass@64_sd': stdev(d64) if len(d64) > 1 else 0.0,
                         'd_pass@1_each': d1, 'd_pass@64_each': d64}
    return out


def fig_sft_size(rows, out):
    """Held-out split: pass@1 and pass@64 against the number of SFT examples, before and after GRPO."""
    sel = [r for r in rows if r['eval'] == 'hard' and r['rule'] == 'strict' and r['init'] != 'base' and r['P'] in (None, 4)]
    agg = group(sel, ['init', 'rl'])
    if not agg:
        return
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.3))
    for ax, k in zip(axes, (1, 64)):
        for rl, style in ((False, '--'), (True, '-')):
            g = sorted([x for x in agg if x['rl'] == rl], key=lambda x: int(x['init'][3:]))
            ns = [int(x['init'][3:]) for x in g]
            ax.errorbar(ns, [x[f'pass@{k}'] for x in g], yerr=[x[f'pass@{k}_sd'] for x in g], fmt=style, marker='o',
                        capsize=3, label='SFT + GRPO' if rl else 'SFT only')
        ax.set_xscale('log')
        ax.set_xticks([50, 200, 1600], ['50', '200', '1600'])
        ax.set_xlabel('SFT examples')
        ax.set_ylabel(f'pass@{k}, held-out A*b-c')
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'sft_size.png', dpi=170)
    plt.close(fig)


def fig_failures(failures, out):
    """Share of wrong samples by first wrong step, seed 1."""
    order = ['answer_only', 'format', 'mult', 'add', 'sub', 'plan']
    names = {'answer_only': 'answer only', 'format': 'format', 'mult': 'multiply', 'add': 'add', 'sub': 'subtract',
             'plan': 'plan'}
    keys = [('base_rl_s1/test_prod', 'GRPO G=8\ntest a*b-c'), ('base_rl_G16_s1/test_prod', 'GRPO G=16\ntest a*b-c'),
            ('sft200_s1/test_prod', 'SFT 200\ntest a*b-c'), ('sft50_s1/hard', 'SFT 50\nheld-out'),
            ('sft50_rl_s1/hard', 'SFT 50+GRPO\nheld-out'), ('sft1600_s1/hard', 'SFT 1600\nheld-out'),
            ('sft1600_rl_s1/hard', 'SFT 1600+GRPO\nheld-out')]
    keys = [(k, l) for k, l in keys if k in failures]
    if not keys:
        return
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    bottom = [0.0] * len(keys)
    for cat in order:
        vals = [failures[k]['share_of_wrong'].get(cat, 0.0) for k, _ in keys]
        ax.bar(range(len(keys)), vals, bottom=bottom, label=names[cat])
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(range(len(keys)), [l for _, l in keys], fontsize=7)
    ax.set_ylabel('share of wrong samples')
    ax.legend(fontsize=7, ncol=6, loc='upper center', bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    fig.savefig(out / 'failures.png', dpi=170)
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
    order = lambda g: (g['eval'], g['rule'], INITS.index(g['init']), g['rl'], g['G'] or 0, -(g['P'] or 0))
    aggs = sorted(group(rows, ['eval', 'rule', 'init', 'rl', 'G', 'P']), key=order)
    json.dump({'runs': rows, 'conditions': aggs}, open(Path(a.results) / 'summary.json', 'w'), indent=1)
    cols = ['init', 'rl', 'G', 'P', 'seeds', 'collapsed', 'greedy', 'pass@1', 'pass@8', 'pass@64', 'coverage', 'gained', 'lost']
    md = []
    for ev in ('test', 'test_long', 'hard', 'hard_long'):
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
    fig_training(runs, out, a.results)
    fig_sft_size(rows, out)
    deltas = {ev: paired_deltas(runs, ev) for ev in ('hard', 'test')}
    json.dump(deltas, open(Path(a.results) / 'paired_deltas.json', 'w'), indent=1)
    print(json.dumps({ev: {k: {m: round(v, 4) if isinstance(v, float) else v for m, v in d.items() if 'each' not in m}
                          for k, d in dd.items()} for ev, dd in deltas.items()}, indent=1))
    fpath = Path(a.results) / 'failures.json'
    if fpath.exists():
        fig_failures(json.load(open(fpath)), out)


if __name__ == '__main__':
    main()
