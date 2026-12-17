"""pass@k and the per-problem summaries used in the analysis."""
from collections import defaultdict


def pass_at_k(n, c, k):
    """Unbiased estimator of Chen et al. (2021): 1 - C(n-c, k) / C(n, k).

    n samples were drawn for one problem and c of them were correct.
    """
    if k > n:
        raise ValueError('k must not exceed n')
    if n - c < k:
        return 1.0
    miss = 1.0
    for i in range(k):
        miss *= (n - c - i) / (n - i)
    return 1.0 - miss


def ks_for(n):
    """Powers of two up to n: 1, 2, 4, ..., n."""
    ks, k = [], 1
    while k <= n:
        ks.append(k)
        k *= 2
    return ks


def curve(problems, ks=None, key=None):
    """Mean pass@k over problems, overall and per group (default group: problem kind)."""
    n = problems[0]['n']
    ks = ks or ks_for(n)
    key = key or (lambda p: p['kind'])
    groups = defaultdict(list)
    for p in problems:
        groups['all'].append(p)
        groups[key(p)].append(p)
    return {g: {k: sum(pass_at_k(p['n'], p['c'], k) for p in ps) / len(ps) for k in ks}
            for g, ps in groups.items()}


if __name__ == '__main__':
    from math import comb
    for n, c, k in [(64, 0, 1), (64, 1, 1), (64, 1, 64), (64, 10, 8), (16, 3, 5), (8, 8, 2)]:
        exact = 1 - comb(n - c, k) / comb(n, k)
        assert abs(pass_at_k(n, c, k) - exact) < 1e-12, (n, c, k)
    assert pass_at_k(64, 16, 1) == 0.25
    print('pass@k tests passed')
