"""Unit tests for the parts that do not need a GPU: data, targets, reward, pass@k and the failure classifier.

    python -m pytest -q tests
"""
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import data
from failures import classify
from metrics import pass_at_k
from reward import INVALID, binary_reward, format_reward, last_integer, parse_answer
from targets import worked


def test_splits_are_disjoint_and_match_saved_files():
    built = data.build()
    exprs = [r['expression'] for rows in built.values() for r in rows]
    assert len(exprs) == len(set(exprs))
    for name, rows in built.items():
        saved = data.load(name)
        assert [(r['expression'], r['answer']) for r in saved] == [(r['expression'], r['answer']) for r in rows]
    assert {len(v) for k, v in built.items() if k != 'hard'} == {2400, 300, 600}
    assert all(r['kind'] == 'prod3' for r in built['hard'])


def test_labels_are_correct():
    for name in ('train', 'val', 'test', 'hard'):
        for r in data.load(name):
            assert eval(r['expression']) == r['answer'] >= 0


def test_worked_solutions_end_with_the_label():
    for r in data.load('train') + data.load('hard'):
        kind = 'prod' if r['kind'] == 'prod3' else r['kind']
        assert parse_answer(worked(r['expression'], kind, r['answer'])) == r['answer']
    assert worked('88 * 36 - 93', 'prod', 3075).splitlines() == [
        '88 * 30 = 2640', '88 * 6 = 528', '2640 + 528 = 3168', '3168 - 93 = 3075', 'FINAL: 3075']


def test_parser_and_rewards():
    assert parse_answer('Working: 5 + 2 = 7\nFINAL: 7') == 7
    for text in ('7', 'FINAL: 7\nFINAL: 8', 'FINAL: 7.0', 'FINAL: 7\nextra', ''):
        assert parse_answer(text) == INVALID
    assert format_reward(['FINAL: 7', 'FINAL: 8', '7'], [7, 7, 7]) == [1.0, 0.1, 0.0]
    assert binary_reward(['FINAL: 7', 'FINAL: 8'], [7, 7]) == [1.0, 0.0]
    assert last_integer('so \\boxed{1,234}') == 1234 and last_integer('none') == INVALID


def test_pass_at_k_matches_the_closed_form():
    for n, c, k in [(64, 0, 1), (64, 1, 64), (64, 10, 8), (16, 3, 5), (8, 8, 2)]:
        assert abs(pass_at_k(n, c, k) - (1 - comb(n - c, k) / comb(n, k))) < 1e-12
    assert pass_at_k(64, 16, 1) == 0.25


def test_failure_classifier():
    ok = '88 * 30 = 2640\n88 * 6 = 528\n2640 + 528 = 3168\n3168 - 93 = 3075\nFINAL: 3075'
    assert classify(ok, 3075) == 'correct'
    assert classify(ok.replace('528', '538').replace('3168', '3178').replace('3075', '3085'), 3075) == 'mult'
    assert classify('88 * 36 - 93 = 3168 - 93 = 3085\nFINAL: 3085', 3075) == 'sub'
    assert classify('FINAL: 2824', 3075) == 'answer_only'
    assert classify('no answer', 3075) == 'format'
    assert classify('88 * 30 = 2640\n2640 - 93 = 2547\nFINAL: 2547', 3075) == 'plan'
