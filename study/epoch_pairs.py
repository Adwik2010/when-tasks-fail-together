from functools import lru_cache
from itertools import product

import numpy as np


def coefficients(u, w, c):
    a = 1 - w / c
    b = u / c

    @lru_cache(None)
    def recur(mask):
        if not mask:
            return np.ones(1)
        l = mask & -mask
        left = mask - l
        i = l.bit_length() - 1
        n = mask.bit_count()
        acc = np.zeros(1 + n // 2)
        unused = left
        while unused:
            bit = unused & -unused
            unused -= bit
            j = bit.bit_length() - 1
            t = recur(left - bit)
            acc[:-1] += a[i, j] * t
            acc[1:] += b[i, j] * t
        return acc / (n - 1)

    return recur((1 << len(u)) - 1)


def direct(matrix):
    @lru_cache(None)
    def recur(mask):
        if mask == 0:
            return 1.0
        l = mask & -mask
        left = mask - l
        i = l.bit_length() - 1
        acc = 0.0
        unused = left
        while unused:
            bit = unused & -unused
            unused -= bit
            acc += matrix[i, bit.bit_length() - 1] * recur(left - bit)
        return acc / (mask.bit_count() - 1)

    return recur((1 << len(matrix)) - 1)


def moment(x, n):
    assert x.ndim == 2 and len(x) % 2 == 0 and n.ndim == 1 and len(n) == x.shape[1]
    assert 0 <= x.min() and x.max() <= 1 and n.min() >= 2
    a, b = x[:, None, :], x[None, :, :]
    u = ((a - b) ** 2 / 2).mean(axis=-1)
    w = (((a + b) / 2 - a * b) / n).mean(axis=-1)
    c = np.mean(0.25 / n)

    idx = np.triu_indices(len(u), 1)
    assert abs(u[idx].mean() - x.var(0, ddof=1).mean()) < 1e-11
    assert (
        abs(w[idx].mean() - ((x.mean(0) * (1 - x.mean(0)) + x.var(0, ddof=1) / len(x)) / n).mean())
        < 1e-11
    )
    v = coefficients(u, w, c)

    def evalue(lam):
        return np.polynomial.polynomial.polyval(1 / lam, v)

    def bound(alpha):
        lo, hi = 0.0, 2.0 * n.min()
        for _ in range(48):
            mid = (lo + hi) / 2
            if evalue(mid) >= 1 / alpha:
                lo = mid
            else:
                hi = mid
        return lo

    out = dict(
        blocks=len(x),
        num_est=u[idx].mean(),
        denom_est=w[idx].mean(),
        ratio_est=u[idx].mean() / w[idx].mean() if w[idx].mean() > 0 else None,
        c=c,
        limit95=bound(0.05),
        limit975=bound(0.025),
        limit99=bound(0.01),
    )
    for t in [1.0, 1.25, 1.5, 2.0]:
        matrix = 1 + (u / t - w) / c
        assert matrix.min() > -1e-11
        ev = direct(matrix)
        assert np.isclose(evalue(t), ev, rtol=1e-10, atol=1e-10)
        out["e_" + str(t)] = ev
        out["p_upper_" + str(t)] = min(1, 1 / ev) if ev > 0 else 1.0
    return out


def fixtures():
    n = np.array([2, 2])
    s = np.array([0.0, 0.5, 0.5, 1.0])
    e = []
    for z in product(s, repeat=4):
        x = np.array(z)[:, None] * np.ones((1, 2))
        r = moment(x, n)
        e.append(r["e_1.0"])
    assert abs(np.mean(e) - 1) < 1e-11
    return len(e)


def run():
    from .files import put, read, save

    a = read("tables/clinic_cells.csv")
    s = read("tables/clinic_forecast_cells.csv")
    base = {
        (w["formation"], w["model"], w["scenario"]): np.fromstring(w["counts"], sep=" ").astype(int)
        for w in a
    }
    forecasts = {
        (w["formation"], w["model"], w["scenario"], w["method"]): np.fromstring(
            w["pmf_0_through_n"], sep="|"
        ).cumsum()[:-1]
        for w in s
        if w["mode"] == "ten_shot"
    }
    selection = {
        "all": lambda m: True,
        "omit_opus": lambda m: "opus" not in m,
        "omit_sonnet": lambda m: "sonnet" not in m,
        "omit_both": lambda m: "gpt-" in m,
    }
    results = []
    loss = []
    subsets = []
    decision = {
        (z["model"], z["scenario"], z["method"]): z["chosen"]
        for z in read("tables/clinic_forecast_decisions.csv")
        if z["mode"] == "ten_shot"
    }
    for arm in ["coordinator", "team"]:
        for label, select in selection.items():
            data = [d for d in a if d["formation"] == arm and select(d["model"])]
            key = [(arm, d["model"], d["scenario"]) for d in data]
            sizes = np.array([int(d["n"]) for d in data])
            x = np.stack([base[z] for z in key]).T / sizes
            for n in [1, 2, 5]:
                metrics = moment(x.reshape(20 // n, -1), np.tile(sizes, n))
                results.append(
                    dict(formation=arm, selection=label, cells=len(key), block_size=n, **metrics)
                )
            sub = dict(
                formation=arm,
                selection=label,
                cells=len(key),
                test_sessions=10 * len(key),
                observed=np.mean([float(r["observed"]) for r in data]),
                max_ind=np.mean([float(r["max_ind"]) for r in data]),
                mean=x.mean(),
                miss=np.mean(x < 0.5),
                zeros=int((x == 0).sum()),
            )
            sub["lower_ratio"] = sub["observed"] / sub["max_ind"]
            for method in ["binomial", "beta_binomial", "empirical"]:
                scores = []
                for z, n in zip(key, sizes):
                    f = forecasts[z + (method,)]
                    y = base[z][10:, None] <= np.arange(n)
                    scores.append(((y - f) ** 2).mean(1))
                scores = np.mean(scores, 0)
                sub[method + "_rps"] = np.mean(scores)
                if arm == "coordinator":
                    selected = np.stack(
                        [base[(decision[z[1], z[2], method], *z[1:])][10:] for z in key]
                    )
                    sub[method + "_misses"] = int(np.sum(2 * selected < sizes[:, None]))
                    sub[method + "_total"] = int(np.sum(selected))
                if method == "binomial":
                    ref = scores
                else:
                    diff = scores - ref
                    sub[method + "_rps_diff"] = diff.mean()
                    sub[method + "_better_epochs"] = int((diff < 0).sum())
                    for i, d in enumerate(diff):
                        loss.append(
                            dict(
                                formation=arm,
                                selection=label,
                                method=method,
                                epoch=i + 11,
                                binomial=ref[i],
                                score=scores[i],
                                delta=d,
                            )
                        )
            subsets.append(sub)
    put("tables/epoch_assumptions.csv", results)
    put("tables/epoch_rps.csv", loss)
    put("tables/epoch_omissions.csv", subsets)
    save(
        "audit/epoch_checks.json",
        dict(
            synthetic_exact_cases=fixtures(),
            scope="all cells may be dependent within each independent block",
        ),
    )


if __name__ == "__main__":
    run()
