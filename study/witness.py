import csv
from fractions import Fraction as Q
from itertools import accumulate, product
from math import comb


def witness(n, obs, p, eps):
    y = [Q(sum(i <= j for i in obs), len(obs)) for j in range(n)]
    options = []
    for diff in (-eps, Q(0), eps):
        q = min(Q(1), max(Q(0), p + diff))

        tight = [min(Q(1), max(Q(0), j + 1 - n * q)) for j in range(n)]

        a, b = q.numerator, q.denominator
        broad = [
            Q(v, b**n) for v in accumulate(comb(n, j) * a**j * (b - a) ** (n - j) for j in range(n))
        ]
        for name, cdf in (("binomial", broad), ("adjacent", tight)):
            assert sum(cdf) == n * (1 - q)
            score = sum(v * (1 - v) + (v - g) ** 2 for v, g in zip(y, cdf)) / n
            options.append((score, name, q))
    return min(options)


def run():
    out = []
    with open("tables/clinic_cells.csv", newline="", encoding="utf8") as f:
        cells = {
            (r["model"], r["formation"], r["scenario"]): (
                int(r["n"]),
                tuple(map(int, r["counts"].split())),
            )
            for r in csv.DictReader(f)
        }
    with open("tables/score_certificate_cells.csv", newline="", encoding="utf8") as f:
        scores = {
            (r["model"], r["formation"], r["scenario"], r["mode"]): r for r in csv.DictReader(f)
        }
    for f, mode in product(("coordinator", "team"), ("ten_shot", "cold")):
        for pct in (0, 1, 5, 10):
            parts = []
            for k, (n, z) in cells.items():
                if k[1] != f:
                    continue
                if mode == "ten_shot":
                    p = Q(sum(z[:10]), 10 * n)
                else:
                    train = [
                        Q(sum(w[:10]), 10 * m)
                        for h, (m, w) in cells.items()
                        if h[:2] == k[:2] and h != k and h[2].split("_")[-1] == k[2].split("_")[-1]
                    ]
                    assert len(train) == 11
                    p = sum(train) / len(train)
                val, kind, q = witness(n, z[10:], p, Q(pct, 100))
                row = scores[k + (mode,)]
                assert abs(Q(row["p"]) - p) < Q(1, 10**13)
                assert val + Q(1, 10**12) >= Q(row["dual_" + str(pct)] if pct else row["bound"])
                parts.append(
                    (
                        val,
                        Q(row["beta_binomial"]) - val,
                        Q(row["empirical"]) - val,
                        kind == "adjacent",
                    )
                )
            u, b, e, t = map(sum, zip(*parts))
            N = len(parts)
            out.append(
                dict(
                    formation=f,
                    mode=mode,
                    pp=pct,
                    upper=float(u / N),
                    beta_minus=float(b / N),
                    empirical_minus=float(e / N),
                    adjacent=t,
                    cells=N,
                )
            )
            if __name__ == "__main__":
                print(
                    f,
                    mode,
                    pct,
                    "upper",
                    f"{float(u / N):.15f}",
                    "beta minus upper",
                    f"{float(b / N):.15f}",
                    "empirical minus upper",
                    f"{float(e / N):.15f}",
                    "adjacent incl ties",
                    t,
                    N,
                )

    return out


if __name__ == "__main__":
    run()
