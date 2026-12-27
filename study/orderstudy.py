import math
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from study import split_trade as st
from study.files import put, read, save


def bound(sizes, minimum, gap=0):
    a = (F(gap) + 1) / 2
    assert F(1, 2) <= a <= 1
    return min(
        F(1),
        sum(
            count * (a**n + ((1 - a) ** n if gap else 0))
            for n, count in sizes.items()
            if n >= minimum
        ),
    )


def root(sizes, minimum):
    l, h = 0, 1000
    while h - l > 1:
        mid = (l + h) // 2
        if bound(sizes, minimum, F(mid, 1000)) <= F(1, 20):
            l = mid
        else:
            h = mid
    return l


def minimum_repairs(X, n):
    best = None
    for rank in permutations(range(len(X))):
        order = X[list(rank)]
        costs = np.stack(
            [(order[:i] == n).sum(0) + (order[i:] == 0).sum(0) for i in range(len(X) + 1)]
        )
        candidate = (int(costs.min(0).sum()), rank, tuple(int(c) for c in costs.argmin(0)))
        if best is None or candidate < best:
            best = candidate
    return best


def rows(models, labels, sizes, y):
    hits = []
    repairs = []
    bank = Counter(map(int, sizes))
    bank = {k: int(v * np.prod(y.shape[:2]) * y.shape[-1]) for k, v in bank.items()}
    assert sum(bank.values()) == 3840
    certified = []
    for minimum in sorted(bank):
        point = root(bank, minimum)
        certified.append(
            dict(
                min_size=minimum,
                rows_of_size=bank[minimum],
                rows_in_scan=sum(v for k, v in bank.items() if k >= minimum),
                union_at_zero=float(bound(bank, minimum)),
                exact=str(bound(bank, minimum)),
                gap_milli=point,
                union_at_gap=float(bound(bank, minimum, F(point, 1000))),
                union_next=float(bound(bank, minimum, F(point + 1, 1000))),
            )
        )
    for j, label in enumerate(labels):
        n = int(sizes[j])
        for f, form in enumerate(st.FORMS):
            X = y[:, f, j]
            cost, order, cut = minimum_repairs(X, n)
            repairs.append(
                dict(
                    board=label,
                    n=n,
                    form=form,
                    models=" ".join(models[i] for i in order),
                    minimum_discordant=cost,
                    cuts=" ".join(map(str, cut)),
                )
            )
            for a, b in combinations(range(X.shape[-1]), 2):
                for i in np.flatnonzero((X[:, a] == n) & (X[:, b] == 0)):
                    for z in np.flatnonzero((X[:, a] == 0) & (X[:, b] == n)):
                        hits.append(
                            dict(
                                board=label,
                                n=n,
                                form=form,
                                epoch_a=a + 1,
                                epoch_b=b + 1,
                                high_a=models[i],
                                high_b=models[z],
                                first_a=X[i, a],
                                first_b=X[i, b],
                                second_a=X[z, a],
                                second_b=X[z, b],
                                across_all=float(bound(bank, n)),
                            )
                        )
    return sorted(hits, key=lambda x: -x["n"]), repairs, certified


def decisions(models, labels, n, y):
    train_ids, test_ids = st.partitions()
    train = np.moveaxis(y[..., train_ids - 1], -2, 0)
    test = np.moveaxis(y[..., test_ids - 1], -2, 0)
    p, rho = st.fit(train, n)
    risks, _ = st.evaluate(p, rho, test, n)
    choice = risks[:, :, :, 0] - risks[:, :, :, 1] > st.TOL
    selected = np.where(choice[..., None], test[:, :, 1], test[:, :, 0])
    half = 2 * selected < n[:, None]
    zero = selected == 0
    rows = []
    allrecords = read("tables/split_trade_splits.csv")
    for k in range(257):
        a = allrecords[k]
        d = dict(split=k, train_epochs=a["train_epochs"])
        assert list(map(int, a["train_epochs"].split("|"))) == list(train_ids[k])
        for i, m in enumerate(st.METHODS):
            d[m + "_zero"] = int(zero[i, k].sum())
            d[m + "_misses"] = int(half[i, k].sum())
            d[m + "_delivered"] = int(selected[i, k].sum())
            d[m + "_exposed"] = int((half[i, k] * n[:, None]).sum())
            for metric in ("misses", "delivered"):
                assert d[m + "_" + metric] == int(a[m + "_" + metric])
        d.update(
            misses_saved=int(a["misses_saved"]),
            lost=int(a["requests_lost"]),
            extra_zeros=d["beta_binomial_zero"] - d["binomial_zero"],
        )
        rows.append(d)
    cells = []
    for i, m in enumerate(models):
        for j, s in enumerate(labels):
            d = dict(model=m, board=s, n=n[j])
            for k, v in enumerate(st.METHODS):
                d[v + "_choice"] = st.FORMS[int(choice[k, 0, i, j])]
                d[v + "_zero"] = int(zero[k, 0, i, j].sum())
                d[v + "_miss"] = int(half[k, 0, i, j].sum())
                d[v + "_served"] = int(selected[k, 0, i, j].sum())
            cells.append(d)
    for d in read("tables/clinic_forecast_decisions.csv"):
        if d["mode"] == "ten_shot" and d["method"] in st.METHODS:
            assert (
                next(z for z in cells if z["model"] == d["model"] and z["board"] == d["scenario"])[
                    d["method"] + "_choice"
                ]
                == d["chosen"]
            )
    groups = []
    for name, index in [
        ("both", np.arange(24)),
        ("assembled", np.arange(0, 24, 2)),
        ("scattered", np.arange(1, 24, 2)),
    ]:
        x = y[:, :, index]
        h = 2 * x < n[index, None]
        for i, m in enumerate(st.FORMS):
            ev = h[:, i]
            groups.append(
                dict(
                    variant=name,
                    form=m,
                    sessions=ev.size,
                    misses=int(ev.sum()),
                    exposed=int((ev * n[index, None]).sum()),
                    total=int(n[index].sum() * 80),
                    unserved=int((n[index, None] - x[:, i]).sum()),
                    unserved_in_miss=int(((n[index, None] - x[:, i]) * ev).sum()),
                )
            )
    sums = dict(
        delta_zero_model={
            m: int((zero[1, 0, i].sum() - zero[0, 0, i].sum())) for i, m in enumerate(models)
        },
        more=sum(r["extra_zeros"] > 0 for r in rows[1:]),
        tie=sum(r["extra_zeros"] == 0 for r in rows[1:]),
        fewer=sum(r["extra_zeros"] < 0 for r in rows[1:]),
        both=sum(r["extra_zeros"] > 0 and r["misses_saved"] > 0 for r in rows[1:]),
        misses_saved=sum(r["misses_saved"] > 0 for r in rows[1:]),
    )
    return rows, cells, groups, sums


def omissions():
    cells = [r for r in read("tables/cells.csv") if r["frame"] == "primary"]
    result = []
    for i, j in combinations(sorted({z["wid"] for z in cells}), 2):
        a = [z for z in cells if z["wid"] not in (i, j)]
        u = Counter(z["arm"] for z in a)
        assert len(u) == 5

        def w(z):
            return 1 / len(u) / u[z["arm"]]

        def mean(k):
            return math.fsum(float(z[k]) * w(z) for z in a)

        result.append(
            dict(
                first=i,
                second=j,
                cells=len(a),
                ratio=mean("V_obs") / mean("V_ind"),
                gap=mean("tail_gap"),
                delta=mean("delta"),
            )
        )
    return result


def zero_table(models, labels, n, y):
    totals = {}

    def add(mode, method, z):
        x = y[
            models.index(z["model"]), st.FORMS.index(z["chosen"]), labels.index(z["scenario"]), 10:
        ]
        size = n[labels.index(z["scenario"])]
        a = totals.setdefault((mode, method), Counter())
        a.update(
            cases=len(x),
            zero=int((x == 0).sum()),
            misses=int((2 * x < size).sum()),
            served=int(x.sum()),
        )

    for z in read("tables/clinic_forecast_decisions.csv"):
        add(z["mode"], z["method"], z)
    for z in read("tables/clinic_moment_choices.csv"):
        if z["rule"] == "local":
            add("ten_shot", "local", z)
    assert all(z["cases"] == 960 for z in totals.values())
    return [dict(mode=x, method=y, **a) for (x, y), a in totals.items()]


def intake():
    trials = {}
    for r in read("tables/tasks.csv"):
        if r["setting"] == "stream":
            trials.setdefault(r["trial_id"], []).append(r)
    output = []
    for eligible in (False, True):
        group = "credit_eligible" if eligible else "released"
        sub = []
        for z in read("tables/cells.csv"):
            if z["frame"] != "primary":
                continue
            keys = z["trials"].split("|")
            items = [
                {
                    t["logical_task_id"]: t
                    for t in trials[key]
                    if not eligible or t["eligible"] == "1"
                }
                for key in keys
            ]
            assert all(
                len(x) == (int(z["n"]) if eligible else 10) and set(x) == set(items[0])
                for x in items
            )
            assert all(t["released"] == "1" for x in items for t in x.values())
            mat = np.array([[int(row[k]["claimed"]) for k in sorted(row)] for row in items])
            m = mat.shape[1]
            a = float(mat.mean(axis=1).var(ddof=1))
            b = float(mat.var(axis=0, ddof=1).sum() / m**2)
            assert abs(a - np.cov(mat.T).sum() / m**2) < 1e-12
            sub.append(
                dict(
                    population=group,
                    arm=z["arm"],
                    wid=z["wid"],
                    weight=float(z["weight"]),
                    grades=mat.size,
                    A=a,
                    B=b,
                    delta=a - b,
                    ratio=a / b if b else "",
                )
            )
        a, b = [math.fsum(r[k] * r["weight"] for r in sub) for k in ("A", "B")]
        output.extend(sub)
        output.append(
            dict(
                population=group,
                arm="all",
                wid="all",
                weight=1,
                grades=sum(x["grades"] for x in sub),
                A=a,
                B=b,
                delta=a - b,
                ratio=a / b,
            )
        )
    return output


def feasible():
    y = {
        (r["model"], r["scenario"]): list(map(int, r["counts"].split()))
        for r in read("tables/clinic_cells.csv")
        if r["formation"] == "coordinator"
    }
    scores = []
    for r in read("tables/free_products.csv"):
        if r["formation"] != "coordinator":
            continue
        x = y[r["model"], r["scenario"]]
        n, k, a = [int(r[t]) for t in ("n", "uncertain", "deterministic_ones")]
        p = F(int(r["prob_numerator"]), int(r["prob_denominator"]))
        law = [F(0)] * (n + 1)
        for j in range(k + 1):
            law[a + j] = math.comb(k, j) * p**j * (1 - p) ** (k - j)
        assert sum(law) == 1

        def rps(cdf):
            return sum((cdf[j] - int(z <= j)) ** 2 for j in range(n) for z in x[10:]) / (10 * n)

        prod = rps([sum(law[: i + 1]) for i in range(n)])
        hist = rps([F(sum(t <= i for t in x[:10]), 10) for i in range(n)])
        assert prod == F(r["exact"])
        scores.append((r["scenario"].rsplit("_", 1)[0], prod, hist))
    assert len(scores) == 96
    out = []
    for name in ["none"] + sorted({r[0] for r in scores}):
        keep = [r for r in scores if r[0] != name]
        a, b = [sum(r[k] for r in keep) / len(keep) for k in (1, 2)]
        out.append(
            dict(
                omit=name,
                N=len(keep) * 10,
                product=float(a),
                histogram=float(b),
                product_minus_histogram=float(a - b),
                exact=str(a - b),
            )
        )
    return out


def run(dest=Path("tables")):
    dest = Path(dest)
    dest.mkdir(exist_ok=True)
    source = st.archive()
    put(dest / "order_claims.csv", intake())
    put(dest / "order_product.csv", feasible())
    put(dest / "order_aos_omit.csv", omissions())
    put(dest / "order_rules.csv", zero_table(*source))
    hits, repairs, cert = rows(*source)
    splits, cells, groups, sums = decisions(*source)
    for path, array in [
        ("reversals", hits),
        ("repairs", repairs),
        ("bounds", cert),
        ("zero_splits", splits),
        ("choices", cells),
        ("exposures", groups),
    ]:
        put(dest / ("order_" + path + ".csv"), array)
    save(dest / "order_summary.json", sums)
    assert [c["n"] for c in repairs if c["minimum_discordant"]] == [20, 16, 6]
    assert [sums[k] for k in ["more", "tie", "fewer", "both"]] == [217, 10, 29, 195]
    print("Matched calendar checks", len(hits), "whole-panel contrasts", sums)


if __name__ == "__main__":
    run()
