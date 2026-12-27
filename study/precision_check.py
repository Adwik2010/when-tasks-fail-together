import csv
import json
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations_with_replacement
from math import isqrt
from pathlib import Path


def rounded(n, a, b, c):
    s = F(100 * (a + b + c), 3 * n)
    v = F(10000 * ((a - b) ** 2 + (a - c) ** 2 + (b - c) ** 2), 6 * n * n)
    sd = isqrt(v.numerator // v.denominator)
    return int(s + F(1, 2)), sd + int(4 * v >= (2 * sd + 1) ** 2)


def main():
    counts = {}
    for n in range(1, 16):
        pairs = defaultdict(list)
        augmented = defaultdict(list)
        for a, b, c in combinations_with_replacement(range(n + 1), 3):
            key = rounded(n, a, b, c)
            pairs[key].append((a, b, c))
            augmented[key + (int(2 * b >= a + c),)].append((a, b, c))
        maximum = max(map(len, pairs.values()))
        counts[n] = [maximum, max(map(len, augmented.values()))]
        if n <= 13:
            assert maximum <= 2
        if n <= 12:
            assert counts[n][1] == 1
    assert counts[13] == [2, 2]
    for n, totals, expected in [
        (13, [(0, 2, 9), (1, 1, 9)], (28, 36)),
        (14, [(0, 10, 11), (1, 7, 13), (3, 4, 14)], (50, 43)),
        (15, [(0, 8, 10), (0, 9, 9), (2, 4, 12), (3, 3, 12)], (40, 35)),
    ]:
        assert {rounded(n, *t) for t in totals} == {expected}
    witness = [(0, 11, 13), (1, 8, 15), (3, 5, 16)]
    assert {(sum(t), sum(x * x for x in t)) for t in witness} == {(24, 290)}

    def table(name):
        with open("tables/" + name + ".csv", encoding="utf8") as f:
            return list(csv.DictReader(f))

    data = {}
    for q in table("summary_identification_cells"):
        if q["known"] == "observed" and q["panel"] != "heavy":
            n = int(q["n"])
            abc = tuple(map(int, q["counts"].split()))
            a, b, c = abc
            assert rounded(n, *abc) == (int(q["mean"]), int(q["sd"]))
            by_format = defaultdict(list)
            for x, y, z in combinations_with_replacement(range(n + 1), 3):
                if x + y + z != a + b + c:
                    continue
                if z - x == c - a:
                    by_format["mean_range"].append((x, y, z))
                if rounded(n, x, y, z) == rounded(n, a, b, c):
                    by_format["mean_sd"].append((x, y, z))
            data[q["arm"], q["policy"], q["wid"]] = (n, by_format)
    out = dict(ceiling_by_n=counts, native_unique={}, policies={}, omissions={})
    for key in ["mean_range", "mean_sd"]:
        out["native_unique"][key] = sum(
            len(g[key]) == 1 for (a, p, w), (n, g) in data.items() if p == "native"
        )
        for policy in ["fixed-k2", "guidance", "serial"]:
            ids = sorted(w for a, p, w in data if p == policy and ("glm", "native", w) in data)
            cuts = {F(1, 2)}
            for w in ids:
                n, _ = data["glm", policy, w]
                cuts.update(F(i, n) for i in range(n + 1))

            def interval(wids, f):
                def limits(p):
                    candidates = []
                    for w in wids:
                        n, g = data["glm", p, w]
                        candidates.append([sum(F(k, n) < f for k in u) for u in g[key]])
                    return [F(sum(map(fn, candidates)), 3 * len(wids)) for fn in (min, max)]

                a, b = limits("native")
                c, d = limits(policy)
                return c - b, d - a

            measure = F(0)
            for l, r in zip(sorted(cuts), sorted(cuts)[1:]):
                lo, hi = interval(ids, r)
                if lo > 0 or hi < 0 or lo == hi == 0:
                    measure += r - l
            out["policies"][policy + "_" + key] = dict(
                order_length=str(measure), half=list(map(str, interval(ids, F(1, 2))))
            )
            out["omissions"][policy + "_" + key] = {
                w: list(map(str, interval([v for v in ids if v != w], F(1, 2)))) for w in ids
            }
    obs = {}
    for policy in ["fixed-k2", "guidance", "serial"]:
        ids = sorted(w for a, p, w in data if p == policy and ("glm", "native", w) in data)

        def count(arm):
            return sum(
                5 * x < 4 * int(q["n"])
                for q in table("summary_identification_cells")
                if q["arm"] == "glm"
                and q["policy"] == arm
                and q["known"] == "observed"
                and q["wid"] in ids
                for x in map(int, q["counts"].split())
            )

        obs[policy] = [count("native"), count(policy)]
    assert obs["fixed-k2"] == [20, 22]
    out["misses_at_four_fifths_native_then_other"] = obs
    return out


def run():
    Path("tables/precision.json").write_bytes((json.dumps(main(), indent=2) + "\n").encode())


if __name__ == "__main__":
    run()
