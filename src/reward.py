"""Answer parser and rewards.

parse_answer is the parser from the NYU Deep Learning Fall 2026 Project 2 starter kit,
unchanged, so every accuracy in this project uses the same rule as that course leaderboard.
"""
import re

INVALID = -999999


def parse_answer(text):
    # Require exactly one explicit final marker, on the final nonempty line.
    if len(re.findall(r'(?im)^\s*FINAL\s*:', text)) != 1:
        return INVALID
    match = re.fullmatch(r'FINAL:\s*([+-]?[0-9]{1,6})', text.strip().splitlines()[-1].strip(), re.I)
    if not match:
        return INVALID
    return int(match.group(1))


def last_integer(text):
    """Lenient rule used only in the analysis: the last integer anywhere in the text.

    It scores what a model computed even when it ignores the FINAL: format, for example
    '\\boxed{104}' or a solution cut off after its result line. Commas in numbers are removed.
    """
    found = re.findall(r'-?\d+', text.replace(',', ''))
    return int(found[-1]) if found else INVALID


def _texts(completions):
    # TRL passes conversational completions as lists of messages.
    return [c[0]['content'] if isinstance(c, list) else c for c in completions]


def format_reward(completions, answer, **kwargs):
    """Starter-kit reward: 1 if correct, 0.1 if well formatted but wrong, 0 if invalid."""
    out = []
    for t, y in zip(_texts(completions), answer):
        p = parse_answer(t)
        out.append(1.0 if p == int(y) else 0.1 if p != INVALID else 0.0)
    return out


def binary_reward(completions, answer, **kwargs):
    """Verifiable reward only: 1 if the parsed answer is correct, else 0."""
    return [1.0 if parse_answer(t) == int(y) else 0.0 for t, y in zip(_texts(completions), answer)]


REWARDS = {'format': format_reward, 'binary': binary_reward}
