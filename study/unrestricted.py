from fractions import Fraction as Q
from math import comb

import numpy as np

from .files import put, read


def evaluate(y, m, h, a):
    prob = Q(a, 250)
    cum = Q(0)
    total = Q(0)
    for j, v in enumerate(y):
        if h <= j <= h + m:
            k = j - h
            cum += comb(m, k) * prob**k * (1 - prob) ** (m - k)
        total += v * (1 - v) + (v - cum) ** 2
    return total / len(y)


def run():
    rows = read("tables/clinic_cells.csv")
    detail = []
    totals = []
    for arm in ["coordinator", "team"]:
        vals = []
        for n in sorted({int(d["n"]) for d in rows}):
            part = [r for r in rows if r["formation"] == arm and int(r["n"]) == n]
            k = np.array([np.fromstring(r["counts"], sep=" ").astype(int)[10:] for r in part])
            y = (k[:, :, None] <= np.arange(n)).mean(axis=1)
            best = np.full(len(k), np.inf)
            choices = [None] * len(k)
            p = np.arange(251) / 250
            for m in range(1, n + 1):
                v = np.array([comb(m, i) * p**i * (1 - p) ** (m - i) for i in range(m)]).cumsum(0).T
                for h in range(n + 1 - m):
                    cdf = np.pad(v, ((0, 0), (h, n - h - m)), constant_values=(0, 1))
                    score = ((cdf * cdf).sum(1)[:, None] + y.sum(1) - 2 * cdf @ y.T) / n
                    idx = score.argmin(0)
                    for j, g in enumerate(idx):
                        if score[g, j] < best[j]:
                            best[j] = score[g, j]
                            choices[j] = (m, h, int(g))
            for j, (m, h, a) in enumerate(choices):
                z = [Q(int(sum(k[j] <= i)), 10) for i in range(n)]
                rat = evaluate(z, m, h, a)
                assert abs(float(rat) - best[j]) < 1e-11 and 0 <= h <= n - m
                vals.append(rat)
                detail.append(
                    dict(
                        formation=arm,
                        model=part[j]["model"],
                        scenario=part[j]["scenario"],
                        n=n,
                        deterministic_ones=h,
                        deterministic_zeros=n - h - m,
                        uncertain=m,
                        prob_numerator=a,
                        prob_denominator=250,
                        rps=float(rat),
                        exact=str(rat),
                    )
                )
        agg = sum(vals, Q(0)) / len(vals)
        floor = next(
            r
            for r in read("tables/score_certificate.csv")
            if r["formation"] == arm
            and r["system"] == "all"
            and r["method"] == "empirical"
            and r["mode"] == "ten_shot"
            and r["comparator"] == "any_mean"
        )
        lb = float(floor["floor"])
        emp = float(floor["score"])
        assert lb <= float(agg) + 1e-11
        totals.append(
            dict(
                formation=arm,
                cells=len(vals),
                floor=lb,
                feasible=float(agg),
                exact=str(agg),
                empirical=emp,
                minimum_gap=lb - emp,
                maximum_gap=float(agg) - emp,
            )
        )
    put("tables/free_products.csv", detail)
    put("tables/free_bracket.csv", totals)


if __name__ == "__main__":
    run()
