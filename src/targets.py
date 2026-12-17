"""Worked solutions used as SFT targets (the demonstrations).

Each target writes one operation per line and ends with 'FINAL: <answer>'. For a two-digit
multiplier the product is split into a tens part and a ones part, as the system prompt asks.
The targets are used only to build SFT data, never at evaluation time.
"""
import re

from reward import parse_answer


def worked(expression, kind, answer):
    e, y = expression, int(answer)
    if kind in ('add', 'sub', 'mul'):
        lines = [f'{e} = {y}']
    elif kind == 'addmul':
        a, i, j = map(int, re.fullmatch(r'(\d+) \+ (\d) \* (\d)', e).groups())
        lines = [f'{i} * {j} = {i * j}', f'{a} + {i * j} = {y}']
    elif kind == 'submul':
        a, b, i = map(int, re.fullmatch(r'\((\d+) - (\d+)\) \* (\d)', e).groups())
        lines = [f'{a} - {b} = {a - b}', f'{a - b} * {i} = {y}']
    elif kind == 'prod':
        a, b, c = map(int, re.fullmatch(r'(\d+) \* (\d+) - (\d+)', e).groups())
        t, u = b // 10 * 10, b % 10
        if u == 0:
            lines = [f'{a} * {b} = {a * b}', f'{a * b} - {c} = {y}']
        else:
            lines = [f'{a} * {t} = {a * t}', f'{a} * {u} = {a * u}',
                     f'{a * t} + {a * u} = {a * b}', f'{a * b} - {c} = {y}']
    else:
        raise ValueError(kind)
    text = '\n'.join(lines + [f'FINAL: {y}'])
    assert parse_answer(text) == y
    return text
