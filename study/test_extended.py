import csv
import gzip
from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations_with_replacement
from math import comb

import numpy as np


def read(name):
    with open("tables/" + name + ".csv", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def close(a, b, eps=1e-10):
    assert np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))) < eps, (a, b)


def truncated(n, target):
    if target <= 1:
        return np.r_[1.0, np.zeros(n - 1)]
    if target >= n:
        return np.r_[np.zeros(n - 1), 1.0]
    k = np.arange(1, n + 1)
    c = np.log([float(comb(n, j)) for j in k])
    a, b = -45.0, 45.0
    for _ in range(62):
        m = (a + b) / 2
        v = c + m * k
        w = np.exp(v - v.max())
        w /= w.sum()
        if w @ k > target:
            b = m
        else:
            a = m
    close(w @ k, target)
    return w


def grid():
    total = 0
    for n in range(2, 7):
        for u in combinations_with_replacement(range(5), n):
            k = np.array([1.0])
            for v in u:
                k = np.convolve(k, [1 - v / 4, v / 4])
            if not k[1:].sum():
                continue
            cond = k[1:] / k[1:].sum()
            upper = truncated(n, cond @ np.arange(1, n + 1))
            v = (upper - cond).cumsum().cumsum()
            assert abs(v[-1]) < 1e-10 and v.min() > -1e-10
            total += 1
    return total


def raw():
    with gzip.open("inputs/clinic/episodes_of_record.csv.gz", "rt") as f:
        data = defaultdict(dict)
        sizes = {}
        for z in csv.DictReader(f):
            if z["set"] != "corpus_of_record" or z["model"].startswith("qwen"):
                continue
            k = z["formation"], z["model"], z["scenario"]
            assert int(z["epoch"]) not in data[k]
            data[k][int(z["epoch"])] = int(z["joint"])
            sizes[k] = int(z["n_contests"])
    assert len(data) == 192
    return {k: (sizes[k], [v[i] for i in range(1, 21)]) for k, v in data.items()}


def check_hurdle(data):
    groups = defaultdict(list)
    ident = lambda x: (x["formation"], x["model"], x["scenario"])
    for r in read("hurdle_dual"):
        groups[ident(r)].append(r)
    assert set(groups) == set(data)
    for r in read("hurdle_cells"):
        k = ident(r)
        n, v = data[k]
        a = v[:10]
        test = v[10:]
        pos = [i for i in a if i]
        z = 1 - len(pos) / 10
        e = truncated(n, sum(pos) / len(pos) if pos else 1)
        ref = z + (1 - z) * np.r_[0.0, e.cumsum()[:-1]]
        y = np.array([sum(j <= s for j in test) / 10 for s in range(n)])
        t = groups[k]
        x, u = [np.array([float(q[key]) for q in t]) for key in ("x", "u")]
        close([q["hurdle"] for q in t], ref)
        close(x[0], z)
        close(x[1:], np.clip(y[1:] - u[1:], z, 1.0))
        assert np.all(np.diff(u[1:]) <= 1e-12) and np.diff(x).min() >= -1e-12
        assert (ref - x).cumsum().min() > -1e-10
        close(u @ (x - ref), 0.0)

        score = np.mean([np.mean((x - (np.arange(n) >= s)) ** 2) for s in test])
        close(score, r["bound"])
    print("Verified 192 augmented-score duals and", grid(), "synthetic conditional product laws")


def check_epoch(data):
    for row in read("epoch_assumptions"):
        if row["selection"] != "all":
            continue
        d = int(row["block_size"])
        B = 20 // d
        a = [(n, x) for k, (n, x) in data.items() if k[0] == row["formation"]]
        U = np.zeros((B, B))
        V = np.zeros_like(U)
        for n, x in a:
            p = np.array(x).reshape(B, d) / n
            U += np.mean((p[None, :, :] - p[:, None, :]) ** 2, axis=2) / 2
            V += np.mean(
                p[None, :, :] * (1 - p[:, None, :]) + p[:, None, :] * (1 - p[None, :, :]), axis=2
            ) / (2 * n)
        c = sum(0.25 / n for n, x in a)
        for t in [1.5, float(row["limit95"])]:
            M = 1 + (U / t - V) / c

            @lru_cache(None)
            def match(mask):
                if not mask:
                    return 1.0
                i = mask.bit_length() - 1
                return sum(
                    M[i, j] * match(mask ^ (1 << i) ^ (1 << j)) for j in range(i) if mask & (1 << j)
                ) / (mask.bit_count() - 1)

            got = match((1 << B) - 1)
            close(got, float(row["e_1.5"]) if t == 1.5 else 20.0, 1e-8)
    print("Verified paired epoch inversion for both formations and all block sizes")


def check_grid(data):
    for r in read("free_products"):
        n, y = data[r["formation"], r["model"], r["scenario"]]
        x = [Q(1)]
        a, b, k = int(r["deterministic_ones"]), int(r["deterministic_zeros"]), int(r["uncertain"])
        p = Q(int(r["prob_numerator"]), int(r["prob_denominator"]))
        for e in [Q(1)] * a + [Q(0)] * b + [p] * k:
            x = [l * e + h * (1 - e) for l, h in zip([0] + x, x + [0])]
        assert len(x) == n + 1 and sum(x) == 1

        score = (
            sum(pr * sum(abs(i - j) for j in y[10:]) / 10 for i, pr in enumerate(x))
            - sum(x[i] * x[j] * (i - j) for i in range(len(x)) for j in range(i))
        ) / n
        assert score == Q(r["exact"])
    print("Verified 192 feasible products exactly")


if __name__ == "__main__":
    data = raw()
    check_hurdle(data)
    check_epoch(data)
    check_grid(data)
