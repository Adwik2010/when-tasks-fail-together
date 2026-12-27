import csv
from math import comb
from pathlib import Path

import numpy as np


def positive_law(n, target):
    if target <= 1:
        return np.r_[1.0, np.zeros(n - 1)]
    if target >= n:
        return np.r_[np.zeros(n - 1), 1.0]
    k = np.arange(1, n + 1)
    a = np.array([comb(n, j) for j in k], float)
    lo = 0.0
    hi = 1.0
    for _ in range(64):
        p = (lo + hi) / 2
        z = a * p ** (k - 1) * (1 - p) ** (n - k)
        z = z / z.sum()
        if z @ k > target:
            hi = p
        else:
            lo = p
    assert abs(z @ k - target) < 2e-12
    return z


def projection(y, b, l):
    blocks = []
    for i in range(len(b)):
        blocks.append((i, y[i] - b[i]))
        while len(blocks) > 1 and blocks[-2][1] < blocks[-1][1]:
            blocks.pop()
            j = blocks.pop()[0]
            t = b[j : i + 1].sum()
            a = y[j : i + 1]
            left, right = -1.0, 1.0
            for _ in range(55):
                u = (left + right) / 2
                if np.clip(a - u, l, 1.0).sum() > t:
                    left = u
                else:
                    right = u
            blocks.append((j, u))
    u = np.repeat([q for i, q in blocks], np.diff([i for i, q in blocks] + [len(y)]))
    x = np.clip(y - u, l, 1.0)
    assert np.all(np.diff(u) <= 0)
    assert np.diff(x).min(initial=0) > -1e-10 and np.cumsum(b - x).min(initial=0) > -1e-10
    assert abs((b - x).sum()) < 1e-10 and abs(u @ (x - b)) < 1e-10
    return x, u


def rows(source):
    def get(k):
        with (Path(source) / "tables" / (k + ".csv")).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    originals = {
        (r["model"], r["formation"], r["scenario"]): r
        for r in get("score_certificate_cells")
        if r["mode"] == "ten_shot"
    }
    out = []
    audit = []
    for r in get("clinic_cells"):
        n = int(r["n"])
        k = np.fromstring(r["counts"], sep=" ").astype(int)
        y = (k[10:, None] <= np.arange(n)).mean(axis=0)
        z = (k[:10] == 0).mean()
        mean = k[:10].mean()
        p = positive_law(n, mean / (1 - z) if z < 1 else 1)
        cdf = z + (1 - z) * np.r_[0.0, p[:-1].cumsum()]
        x, u = projection(y[1:], cdf[1:], z)
        x = np.r_[z, x]
        assert abs((1 - cdf).sum() - mean) < 2e-11
        score = lambda t: ((y - t) ** 2 + y * (1 - y)).mean()
        lb = score(x) + 2 * u @ (x[1:] - cdf[1:]) / n
        assert lb <= score(cdf) + 1e-10
        ident = {k: r[k] for k in ["model", "formation", "scenario", "mechanism"]}
        orig = originals[r["model"], r["formation"], r["scenario"]]
        out.append(
            dict(
                **ident,
                n=n,
                z=z,
                mean=mean,
                observed_zero=float(y[0]),
                bound=lb,
                hurdle=score(cdf),
                empirical=float(orig["empirical"]),
                hist_minus_bound=float(orig["empirical"]) - lb,
                hist_minus_hurdle=float(orig["empirical"]) - score(cdf),
            )
        )
        for j in range(n):
            audit.append(
                dict(**ident, j=j, test=y[j], hurdle=cdf[j], x=x[j], u=0 if j == 0 else u[j - 1])
            )
    return out, audit


def groups(out):
    names = sorted({r["mechanism"] for r in out})
    assert len(names) == 12
    draws = np.random.default_rng(20261226).integers(12, size=(10000, 12))
    for form in ["coordinator", "team"]:
        for group in ["all", "zero", "none"]:
            p = [
                r
                for r in out
                if r["formation"] == form and (group == "all" or (r["z"] > 0) == (group == "zero"))
            ]
            d = dict(formation=form, group=group, cells=len(p))
            den = np.array([sum(r["mechanism"] == m for r in p) for m in names])[draws].sum(1)
            d["empty"] = int((den == 0).sum())
            for field in ["empirical", "bound", "hurdle", "hist_minus_bound", "hist_minus_hurdle"]:
                z = np.array([sum(r[field] for r in p if r["mechanism"] == m) for m in names])
                v = z[draws].sum(1)
                d[field] = np.mean([r[field] for r in p])
                d[field + "_lo"], d[field + "_hi"] = np.quantile(
                    v[den > 0] / den[den > 0], [0.025, 0.975]
                )
            yield d


def run():
    from .files import put

    a, b = rows(".")
    put("tables/hurdle_cells.csv", a)
    put("tables/hurdle_dual.csv", b)
    put("tables/hurdle_summary.csv", groups(a))


if __name__ == "__main__":
    run()
