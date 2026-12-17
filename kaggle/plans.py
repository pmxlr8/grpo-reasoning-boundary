"""Job plans. Each plan has two queues (GPU 0 and GPU 1) of (name, command) pairs.

Run names: base, sft{n}_s{seed} (SFT only), {init}_rl_s{seed} (GRPO from that init),
and {init}_rl_G{G}_s{seed} for the group-size study.
"""


def passk(run, adapter=True):
    arg = f'--adapter results/{run}/adapter ' if adapter else ''
    return (f'{run}_passk', f'python src/passk.py {arg}--out results/{run}/passk_test.json')


def sft(n, seed):
    run = f'sft{n}_s{seed}'
    return [(run, f'python src/sft.py --n {n} --seed {seed} --out results/{run}'), passk(run)]


def rl(init, seed, extra='', tag=''):
    run = f'{init}_rl{tag}_s{seed}'
    start = '' if init == 'base' else f'--init_adapter results/{init}_s{seed}/adapter '
    return [(run, f'python src/grpo.py {start}--seed {seed} {extra}--out results/{run}'.replace('  ', ' ')), passk(run)]


PLANS = {
    # Seed 1 of the main study, plus timing for every stage.
    'pilot': {'user': 'pmxlr8', 'queues': [
        [('base_passk', 'python src/passk.py --out results/base/passk_test.json')]
        + sft(200, 1) + rl('sft200', 1),
        rl('base', 1) + sft(50, 1) + sft(1600, 1),
    ]},
}
