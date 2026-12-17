"""Job plans. Each plan has two queues (GPU 0 and GPU 1) of (name, command) pairs.

Run names: base, sft{n}_s{seed} (SFT only), {init}_rl_s{seed} (GRPO from that init),
and {init}_rl_G{G}_s{seed} for the group-size study. Every evaluation writes
results/<run>/passk_<split>.json.
"""


def passk(run, adapter=True, splits='test,hard', extra=''):
    arg = f'--adapter results/{run}/adapter ' if adapter else ''
    return (f'{run}_passk_{splits.replace(",", "_")}{extra.split()[-1] if extra else ""}',
            f'python src/passk.py {arg}--splits {splits} {extra}--out_dir results/{run}')


def sft(n, seed):
    run = f'sft{n}_s{seed}'
    return [(run, f'python src/sft.py --n {n} --seed {seed} --out results/{run}'), passk(run)]


def rl(init, seed, extra='', tag=''):
    run = f'{init}_rl{tag}_s{seed}'
    start = '' if init == 'base' else f'--init_adapter results/{init}_s{seed}/adapter '
    return [(run, f'python src/grpo.py {start}--seed {seed} {extra}--out results/{run}'), passk(run)]


def group_size(G, seed):
    # 32 completions per step in every setting: G completions for each of 32 / G prompts.
    return rl('base', seed, extra=f'--G {G} --P {32 // G} ', tag=f'_G{G}')


PLANS = {
    # Seed 1 of the main study, plus timing for every stage. (Ran before the held-out split existed.)
    'pilot': {'user': 'pmxlr8', 'queues': [
        [('base_passk', 'python src/passk.py --splits test --out_dir results/base')]
        + sft(200, 1) + rl('sft200', 1),
        rl('base', 1) + sft(50, 1) + sft(1600, 1),
    ]},
    # Held-out split for the pilot models, the rest of seed 1, base GRPO for seeds 2-3,
    # the group-size study and the base model with a 384-token budget.
    'stage2a': {'user': 'pmxlr8', 'datasets': ['pmxlr8/p3-pilot-runs'], 'queues': [
        [passk('base', adapter=False, splits='hard')]
        + [passk(r, splits='hard') for r in ('base_rl_s1', 'sft50_s1', 'sft200_s1', 'sft200_rl_s1', 'sft1600_s1')]
        + rl('sft50', 1) + rl('sft1600', 1) + rl('base', 3) + group_size(4, 1) + group_size(16, 1) + group_size(16, 2),
        [passk('base', adapter=False, extra='--max_new 384 --tag long ')]
        + rl('base', 2) + group_size(4, 2),
    ]},
    # Seeds 2 and 3 of the SFT starts, one seed per GPU.
    'stage2b': {'user': 'pmxlr8', 'queues': [
        sft(50, s) + rl('sft50', s) + sft(200, s) + rl('sft200', s) + sft(1600, s) + rl('sft1600', s)
        for s in (2, 3)
    ]},
}
