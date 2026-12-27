from itertools import product
from math import lcm

import numpy as np

from .files import put, read


def values(k, n):
    r = len(k)
    t = sum(k)
    q, u = divmod(t, n)
    return r * sum(v * v for v in k) - t * t, (n - u) * q * (r - q) + u * (q + 1) * (r - q - 1)


def cost(k, n, x, y):
    a, b = values(k, n)
    return y * a - x * b


def minimum_square(k, n):
    r = len(k)
    f = np.full((r + 1, sum(k) + 1), r * n * n + 1, dtype="int64")
    f[0, 0] = 0
    for j, x in enumerate(k):
        old = f[: j + 1, : f.shape[1] - x]
        new = f[1 : j + 2, x:]
        np.minimum(new, old + x * x, out=new)
    return f


def recover_subset(k, n, i, t):
    keep = []
    for j in range(len(k), 0, -1):
        v = k[j - 1]
        f = minimum_square(k[:j], n)
        old = minimum_square(k[: j - 1], n)
        if i and t >= v and t - v < old.shape[1] and f[i, t] == v * v + old[i - 1, t - v]:
            i -= 1
            t -= v
            keep.append(v)
    assert i == t == 0
    return keep


def options(k, n, ratios, zeros=False):
    r = len(k)
    f = minimum_square(k, n)
    curves = {pair: [] for pair in ratios}
    for d in range((k.count(0) if zeros else r) + 1):
        t = np.array([sum(k)], dtype="int64") if zeros else np.where(f[r - d] <= r * n * n)[0]
        s = np.arange(1 + d * n, dtype="int64")
        m = max(d, 1)
        a, b = divmod(s, m)
        sq = (m - b) * a * a + b * (a + 1) * (a + 1)
        T = t[:, None] + s
        q, u = divmod(T, n)
        A = r * (f[r - d, t, None] + sq) - T * T
        B = (n - u) * q * (r - q) + u * (q + 1) * (r - q - 1)
        for x, y in ratios:
            z = y * A - x * B
            it, j = divmod(int(z.argmin()), z.shape[1])
            curves[x, y].append((int(z[it, j]), int(t[it]), int(s[j])))
    return curves


def certificate(k, n, d, entry, x, y, zeros):
    best, t, s = entry
    keep = recover_subset(k, n, len(k) - d, t) if not zeros else sorted(k)[d:]
    a, b = divmod(s, max(1, d))
    edited = sorted(keep + [a] * (d - b) + [a + 1] * b)
    assert (
        len(edited) == len(k)
        and min(edited) >= 0
        and max(edited) <= n
        and cost(edited, n, x, y) == best
    )
    return " ".join(map(str, edited))


def allocate(items, scale, ratio, zeros):
    x, y = ratio

    cap = sum(v[2].count(0) for v in items) if zeros else 300
    paths = []
    dp = [0]
    for c, n, k, o in items:
        cm = [a * (scale // (n * n)) for a, _, _ in o[ratio]]
        size = min(cap + 1, len(dp) + len(cm) - 1)
        tmp = [None] * size
        st = [None] * size
        for d, v in enumerate(cm):
            for j, t in enumerate(dp[: size - d]):
                if tmp[j + d] is None or tmp[j + d] > t + v:
                    tmp[j + d] = t + v
                    st[j + d] = d
        dp = tmp
        paths.append(st)
    assert all(a >= b for a, b in zip(dp, dp[1:]))
    crossing = next((j for j, t in enumerate(dp) if t <= 0), None)
    if not zeros:
        assert crossing is not None
    D = len(items) * 20 * 19 * scale * y
    rows = [
        dict(
            allowed="zeros" if zeros else "any",
            multiplier=x / y,
            budget=j,
            numerator=v,
            denominator=D,
            margin=v / D,
            first_nonpositive=crossing,
        )
        for j, v in enumerate(dp)
    ]
    witnesses = []
    for limit in [crossing - 1, crossing] if crossing is not None else [cap]:
        i = limit
        total = 0
        for path, (c, n, k, o) in zip(reversed(paths), reversed(items)):
            d = path[i]
            i -= d
            modified = certificate(k, n, d, o[ratio][d], x, y, zeros)
            total += o[ratio][d][0] * (scale // (n * n))
            witnesses.append(
                dict(
                    allowed=rows[0]["allowed"],
                    multiplier=x / y,
                    budget=limit,
                    model=c["model"],
                    scenario=c["scenario"],
                    n=n,
                    edits_allowed=d,
                    original=c["counts"],
                    edited_sorted=modified,
                )
            )
        assert i == 0 and total == dp[limit]
    return rows, witnesses


def test():
    for n, k in [(3, [0, 2, 3, 1]), (4, [4, 2, 0, 0]), (2, [0, 0, 0, 0, 1])]:
        for zero in [False, True]:
            for (x, y), o in options(k, n, [(1, 1), (3, 2), (2, 1)], zero).items():
                for d, u in enumerate(o):
                    expect = min(
                        cost(z, n, x, y)
                        for z in product(range(n + 1), repeat=len(k))
                        if sum(a != b for a, b in zip(z, k)) <= d
                        and (not zero or all(not b or a == b for a, b in zip(z, k)))
                    )
                    assert u[0] == expect
                    certificate(k, n, d, u, x, y, zero)


def run():
    test()
    rows = []
    witnesses = []
    for zeros in [False, True]:
        items = []
        ratios = [(1, 1), (3, 2), (2, 1), (3, 1)] + (
            [(2134, 1000), (21341, 10000)] if zeros else []
        )
        for c in read("tables/clinic_cells.csv"):
            if c["formation"] != "coordinator":
                continue
            k = list(map(int, c["counts"].split()))
            n = int(c["n"])
            assert len(k) == 20
            items.append((c, n, k, options(k, n, ratios, zeros)))
        assert len(items) == 96
        assert sum(len(k) - max(k.count(0), k.count(n)) for _, n, k, _ in items) == 1053
        scale = lcm(*(n * n for c, n, k, o in items))
        for pair in ratios:
            data, w = allocate(items, scale, pair, zeros)
            rows.extend(data)
            witnesses.extend(w)
            i = data[-1]["first_nonpositive"]
            print(
                "zero-only" if zeros else "any",
                pair,
                i,
                data[i - 1 if i else -1]["margin"],
                data[i if i else -1]["margin"],
            )
    put("tables/replacement_margin.csv", rows)
    put("tables/replacement_witness.csv", witnesses)
    endpoints = {d["multiplier"]: d for d in rows if d["allowed"] == "zeros" and d["budget"] == 141}
    assert endpoints[2.134]["numerator"] > 0 > endpoints[2.1341]["numerator"]


if __name__ == "__main__":
    run()
