"""Statistics helpers for stage 6. numpy only (scipy optional is not required).

All bootstrap functions take an explicit seed so the analysis itself is reproducible.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np


def bootstrap_ci(x: Sequence[float], stat: Callable = np.mean, B: int = 10000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI of stat(x) over items. Returns (point, lo, hi)."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    boots = np.apply_along_axis(stat, 1, x[idx])
    return float(stat(x)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], B: int = 10000, alpha: float = 0.05, seed: int = 0):
    """CI for mean(b - a) on paired items. Returns (diff, lo, hi)."""
    d = np.asarray(b, float) - np.asarray(a, float)
    return bootstrap_ci(d, np.mean, B, alpha, seed)


def paired_ppl_ratio(nll_base: Sequence[float], tok_base: Sequence[float], nll_arm: Sequence[float], tok_arm: Sequence[float],
                     B: int = 10000, alpha: float = 0.05, seed: int = 0):
    """Perplexity ratio arm/base with a paired bootstrap over windows (sum NLL and token counts per window)."""
    nb, tb, na, ta = (np.asarray(v, float) for v in (nll_base, tok_base, nll_arm, tok_arm))
    rng = np.random.default_rng(seed)
    n = len(nb)
    point = math.exp(na.sum() / ta.sum() - nb.sum() / tb.sum())
    idx = rng.integers(0, n, size=(B, n))
    r = np.exp(na[idx].sum(1) / ta[idx].sum(1) - nb[idx].sum(1) / tb[idx].sum(1))
    return point, float(np.quantile(r, alpha / 2)), float(np.quantile(r, 1 - alpha / 2))


def paired_permutation_test(a: Sequence[float], b: Sequence[float], n_perm: int = 20000, seed: int = 0) -> float:
    """Two-sided sign-flip permutation test on paired differences. Returns p."""
    d = np.asarray(b, float) - np.asarray(a, float)
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(1))
    return float((1 + (null >= obs - 1e-12).sum()) / (n_perm + 1))


def wilson_ci(k: int, n: int, alpha: float = 0.05):
    """Wilson score interval for a binomial proportion. Returns (p, lo, hi)."""
    if n == 0:
        return float("nan"), 0.0, 1.0
    z = 1.959963984540054 if alpha == 0.05 else _z(1 - alpha / 2)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(b01: int, b10: int) -> float:
    """Exact two-sided McNemar p from discordant counts (a wrong/b right, a right/b wrong)."""
    n = b01 + b10
    if n == 0:
        return 1.0
    k = min(b01, b10)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def hedges_g(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = math.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    d = (b.mean() - a.mean()) / sp if sp > 0 else float("inf")
    return d * (1 - 3 / (4 * (na + nb) - 9))


def cohens_dz(a: Sequence[float], b: Sequence[float]) -> float:
    d = np.asarray(b, float) - np.asarray(a, float)
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else float("inf")


def holm(pvals: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p values, same order as input."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def _z(q: float) -> float:
    # Acklam-free fallback: bisection on the normal CDF via erf.
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


if __name__ == "__main__":
    # self-test with known values
    p, lo, hi = wilson_ci(20, 20)
    assert abs(lo - 0.8389) < 1e-3, lo
    assert abs(mcnemar_exact(0, 6) - 0.03125) < 1e-9
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    pt, l, h = bootstrap_ci(list(range(100)), seed=1)
    assert l < pt < h
    print("stats self-test ok; 20/20 Wilson lower bound =", round(lo, 4))
