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
    # Base model with a 384-token budget (the stage2a attempt ran out of memory at 1,024 sequences per call).
    # The 600 test problems are split over the two GPUs; analyze.py joins the two halves.
    'stage3long': {'user': 'pmxlr8', 'queues': [
        [('base_long_a', 'python src/passk.py --splits test --max_new 384 --batch 512 --start 0 --limit 300 '
                         '--tag long_a --out_dir results/base')],
        [('base_long_b', 'python src/passk.py --splits test --max_new 384 --batch 512 --start 300 --limit 300 '
                         '--tag long_b --out_dir results/base'),
         ('base_long_hard', 'python src/passk.py --splits hard --max_new 384 --batch 512 --tag long --out_dir results/base')],
    ]},
    # Training curves only (reward and completion length per step), repeated after fixing the metric
    # logging in grpo.py. Same settings as base_rl_G16_s1 and base_rl_G4_s1; not evaluated with pass@k.
    'curves': {'user': 'pmxlr8', 'queues': [
        [('curve_G16_s1', 'python src/grpo.py --seed 1 --G 16 --P 2 --out results/curves/G16_s1')],
        [('curve_G4_s1', 'python src/grpo.py --seed 1 --G 4 --P 8 --out results/curves/G4_s1')],
    ]},
    # G = 8 with 2 prompts per step (16 completions), the same prompts per step as G = 16. This separates the
    # group size from the number of distinct prompts, which change together in the main group-size study.
    'deconf': {'user': 'pmxlr8', 'queues': [
        rl('base', 1, extra='--G 8 --P 2 ', tag='_G8p2'),
        rl('base', 2, extra='--G 8 --P 2 ', tag='_G8p2'),
    ]},
    # Prompts per step at G = 4: P = 2 and P = 4 (P = 8 is the group-size study). Tests whether the
    # number of prompts per step, not G, decides the collapse.
    'psweep': {'user': 'pmxlr8', 'queues': [
        rl('base', 1, extra='--G 4 --P 2 ', tag='_G4p2') + rl('base', 2, extra='--G 4 --P 4 ', tag='_G4p4'),
        rl('base', 1, extra='--G 4 --P 4 ', tag='_G4p4') + rl('base', 2, extra='--G 4 --P 2 ', tag='_G4p2'),
    ]},
}
