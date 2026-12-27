from collections import Counter
from fractions import Fraction as F
from math import fsum

import numpy as np

from .compute import pb, score, weights
from .files import put, read, save


def study_cells():
    cells = [r for r in read("tables/cells.csv") if r["frame"] == "primary"]
    records = {
        (x["trial_id"], x["workload_task_instance_id"]): x
        for x in read("tables/tasks.csv")
        if x["setting"] == "stream" and x["tier"] == "medium" and x["policy"] == "native"
    }
    out = []
    unclaimed = Counter()
    for r in cells:
        ids = r["trials"].split("|")
        slots = r["slots"].split("|")
        data = [[records[t, s] for s in slots] for t in ids]
        keys = [(x["logical_task_id"], x["instruction_sha256"]) for x in data[0]]
        assert all(
            [(x["logical_task_id"], x["instruction_sha256"]) for x in row] == keys for row in data
        )

        def y(k):
            return np.array([[int(z[k]) for z in row] for row in data])

        for row in data:
            for z in row:
                if z["claimed"] == "0" and z["full"] == "1":
                    unclaimed[z["logical_task_id"], z["instruction_sha256"]] += 1
        out.append(dict(arm=r["arm"], wid=r["wid"], keys=keys, full=y("full"), done=y("done")))
    return out, unclaimed


def one_subset(cells, kind, key="", drop=frozenset(), done=False):
    items = []
    columns = credits = 0
    for c in cells:
        if kind == "workload" and c["wid"] == key:
            continue
        pos = [i for i, k in enumerate(c["keys"]) if k not in drop]
        assert len(pos) >= 2
        y = c["full"][:, pos].copy()
        if done:
            y *= c["done"][:, pos]
        n = y.shape[1]
        columns += n
        credits += int(y.sum())
        row = score(y)
        f = pb(y.mean(0))
        row["tail60"] = float((5 * y.sum(1) < 3 * n).mean())
        row["ref60"] = float(f[5 * np.arange(n + 1) < 3 * n].sum())
        items.append(dict(arm=c["arm"], **row))
    w = weights(items)

    def avg(k):
        return fsum(float(q) * r[k] for r, q in zip(items, w))

    a, b = avg("V_obs"), avg("V_ind")
    return dict(
        kind=kind,
        omitted=key,
        cells=len(items),
        columns=columns,
        observations=columns * 3,
        credits=credits,
        V_obs=a,
        V_ind=b,
        delta=a - b,
        ratio=a / b,
        miss50=avg("tail"),
        ref50=avg("ref"),
        gap50=avg("tail") - avg("ref"),
        miss60=avg("tail60"),
        ref60=avg("ref60"),
        gap60=avg("tail60") - avg("ref60"),
    )


def run():
    cells, u = study_cells()
    variants = sorted({k for c in cells for k in c["keys"]})
    assert len(variants) == 29 and sum(u.values()) == 9
    put(
        "tables/unclaimed_credits.csv",
        [dict(slot=k[0], instruction_sha256=k[1], full=count) for k, count in sorted(u.items())],
    )
    checks = [
        one_subset(cells, "primary"),
        one_subset(
            cells, "variants_with_unclaimed_credit", "|".join(k[0] for k in sorted(u)), set(u)
        ),
        one_subset(cells, "require_done_as_well", done=True),
    ]
    for k in variants:
        checks.append(one_subset(cells, "variant", k[0], {k}) | dict(instruction_sha256=k[1]))
    for k in sorted({c["wid"] for c in cells}):
        checks.append(one_subset(cells, "workload", k))
    put("tables/composition.csv", checks)

    for z in read("tables/leave_out.csv"):
        if z["by"] != "wid":
            continue
        o = next(x for x in checks if x["kind"] == "workload" and x["omitted"] == z["omitted"])
        assert (
            abs(o["ratio"] - float(z["ratio"])) < 1e-12
            and abs(o["gap50"] - float(z["tail_gap"])) < 1e-12
        )
    p = [r for r in read("tables/cells.csv") if r["frame"] == "primary"]
    w = {(z["arm"], z["wid"]): float(z["weight"]) for z in p}
    mean = fsum(w[z["arm"], z["wid"]] * float(z["mean"]) for z in p)
    between = fsum(w[z["arm"], z["wid"]] * (float(z["mean"]) - mean) ** 2 for z in p)
    d = [z for z in read("tables/distributions.csv") if z["frame"] == "primary"]

    def mass(x, k):
        return w[x["arm"], x["wid"]] * float(x[k])

    mixture = dict(between=between, mean=mean)
    for name, key in [("observed_mass", "V_obs"), ("reference_mass", "V_ind")]:
        v = fsum(mass(x, name) * (float(x["fraction"]) - mean) ** 2 for x in d)
        assert abs(v - (between + 2 * checks[0][key] / 3)) < 1e-12
        mixture[name] = v
    mixture["mixture_ratio"] = mixture["observed_mass"] / mixture["reference_mass"]
    steps = []
    for den in sorted({int(x["n"]) for x in d}):
        for k in range(den + 1):
            if not (2 * k >= den and 5 * k < 3 * den):
                continue
            sub = [x for x in d if int(x["n"]) == den and int(x["k"]) == k]
            a = fsum(mass(x, "observed_mass") for x in sub)
            b = fsum(mass(x, "reference_mass") for x in sub)
            steps.append(
                dict(
                    n=den,
                    k=k,
                    fraction=str(F(k, den)),
                    cells=len(sub),
                    observed=a,
                    reference=b,
                    change=a - b,
                )
            )
    change = fsum(x["change"] for x in steps)
    assert abs(change - (checks[0]["gap60"] - checks[0]["gap50"])) < 1e-12
    for x in steps:
        x["share_of_change"] = x["change"] / change
    put("tables/floor_transition.csv", steps)
    save("tables/session_mixture.json", mixture)
