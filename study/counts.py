import json
from functools import lru_cache
from math import comb

import numpy as np


def validate_counts(n, counts):
    a = np.array(counts)
    if (
        not isinstance(n, (int, np.integer))
        or n < 2
        or a.ndim != 1
        or a.size < 2
        or a.dtype.kind not in "ui"
        or np.any(a < 0)
        or np.any(a > n)
    ):
        raise ValueError("require n>=2 and at least two integer counts in [0,n]")
    return a.astype(np.int64, copy=False)


def witnesses(n, counts):
    k = validate_counts(n, counts)
    a = np.arange(n)
    return ((a[None, :] - (k.cumsum() - k)[:, None]) % n < k[:, None], a[None, :] < k[:, None])


def bounds(n, counts):
    k = validate_counts(n, counts)
    r = len(k)
    t = int(k.sum())
    q, u = divmod(t, n)
    high = ((n - u) * q * (r - q) + u * (q + 1) * (r - q - 1)) / (r * (r - 1) * n * n)

    low = sum(int(v) * (2 * i + 1 - r) for i, v in enumerate(sorted(k))) / (r * (r - 1) * n * n)
    obs = (r * sum(int(v) ** 2 for v in k) - t * t) / (r * (r - 1) * n * n)
    a, b = witnesses(n, k)
    assert np.all(a.sum(1) == k) and np.all(b.sum(1) == k)
    assert abs(a.var(axis=0, ddof=1).sum() / n**2 - high) < 1e-12
    assert abs(b.var(axis=0, ddof=1).sum() / n**2 - low) < 1e-12
    return dict(
        observed=obs,
        min_ind=low,
        max_ind=high,
        lower=obs - high,
        upper=obs - low,
        ratio_lower=obs / high if high else None,
    )


def bin_cdf(n, p, h):
    if h <= 0:
        return 0.0
    if h > n:
        return 1.0
    return sum(comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(h))


@lru_cache(None)
def product(n, r, t, h):
    options = []
    for a in range(min(t // r, n) + 1):
        for b in range(n - a + 1):
            if 0 <= t - a * r <= b * r:
                p = (t - a * r) / (b * r) if b else 0.0
                options.append((min(1.0, bin_cdf(b, p, h - a)), a, b, p))
    lo, hi = min(options), max(options)
    return dict(
        prod_min=lo[0],
        prod_max=hi[0],
        binomial=bin_cdf(n, t / (r * n), h),
        lo_ones=lo[1],
        lo_equal=lo[2],
        lo_p=lo[3],
        hi_ones=hi[1],
        hi_equal=hi[2],
        hi_p=hi[3],
    )


def homogeneous(n, r, t, B, rng):
    return rng.multivariate_hypergeometric([n] * r, t, size=B, method="marginals")


def exact_extreme(n, k):
    r = len(k)
    t = sum(map(int, k))
    l = min(k)
    h = max(k)
    m = n * (r - 1)
    ways = [comb(n, j) * comb(m, t - j) if 0 <= t - j <= m else 0 for j in range(n + 1)]
    den = comb(n * r, t)
    assert sum(ways) == den
    return min(1.0, 2 * r * min(sum(ways[: l + 1]), sum(ways[h:])) / den)


def assess(n, counts, draws=10000, seed=26100583, h=None):
    k = validate_counts(n, counts)
    r = len(k)
    t = int(k.sum())
    h = (n + 1) // 2 if h is None else h
    if not (1 <= h <= n):
        raise ValueError("invalid target")
    y = homogeneous(n, r, t, draws, np.random.default_rng(seed))
    assert (y.sum(1) == t).all()
    return dict(
        n=n,
        R=r,
        T=t,
        threshold=h,
        misses=int(sum(k < h)),
        **bounds(n, k),
        **product(n, r, t, h),
        conditional_p=float(
            (1 + (np.square(y).sum(1) >= sum(int(v) ** 2 for v in k)).sum()) / (1 + draws)
        ),
        extreme_bound=exact_extreme(n, k),
        draws=draws,
        seed=seed,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Assess counts when individual binary outcomes are withheld.\n\npython -m study.counts 9 6 6 3\nThe first argument is the number of binary requirements in EACH session.\n"
    )
    p.add_argument("n", type=int)
    p.add_argument("counts", nargs="+", type=int)
    p.add_argument("--target", type=int)
    args = p.parse_args()
    print(json.dumps(assess(args.n, args.counts, h=args.target), indent=2))
    print(
        "Historical binary bounds. Conditional p assumes independent repeats of the same product law."
    )
