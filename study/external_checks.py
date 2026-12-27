from collections import Counter, defaultdict
from itertools import product as cross

import numpy as np

from . import test_majorization
from .counts import assess, bounds, product
from .files import save


def run():
    count = Counter()
    for n in range(1, 6):
        for r in range(1, 6):
            test_majorization.check(n, r, count)
    for n in range(2, 13):
        test_majorization.check_masking(n, count)
    totals = Counter()
    for r, n in ((2, 2), (3, 2), (3, 3), (4, 3), (3, 4)):
        raw = defaultdict(list)
        for z in cross([0, 1], repeat=r * n):
            k = tuple(sum(z[i * n : i * n + n]) for i in range(r))
            b = sum(sum(z[j::n]) * (r - sum(z[j::n])) for j in range(n)) / (r * (r - 1) * n * n)
            raw[k].append(b)
            totals["matrices"] += 1
        for k, v in raw.items():
            m = bounds(n, k)
            totals["row_fibres"] += 1
            assert abs(min(v) - m["min_ind"]) < 1e-12 and abs(max(v) - m["max_ind"]) < 1e-12
    for n in range(2, 6):
        for u in cross(range(5), repeat=n):
            a = np.ones(1)
            for j in u:
                a = np.convolve(a, [1 - j / 4, j / 4])
            for h in range(1, n + 1):
                t = product(n, 4, sum(u), h)
                p = a[:h].sum()
                assert t["prod_min"] - 1e-12 <= p <= t["prod_max"] + 1e-12
                totals["product_tails"] += 1
    assert assess(10, [6, 9, 9, 0], 500) == assess(10, np.array([6, 9, 9, 0], dtype="int8"), 500)
    for k in ([1.2, 2.0], [1, -2], [1, 5], [2], [[1], [2]]):
        try:
            bounds(3, k)
        except ValueError:
            continue
        raise AssertionError(k)
    save("audit/external_fixtures.json", dict(majorization=count, attainability=totals))


if __name__ == "__main__":
    run()
