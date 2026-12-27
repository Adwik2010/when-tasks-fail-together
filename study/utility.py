from fractions import Fraction as F

import numpy as np

from .files import put, read


def run():
    fixed = [r for r in read("tables/arm_witness.csv") if r["cohort"] == "mitigations_e1_10"]
    data = {}
    thresholds = set()
    for c in fixed:
        n, h = int(c["n"]), int(c["h"])
        thresholds.add(F(h, n))
        k = c["model"], c["variant"], c["mechanism"], n
        e = [int(c["recorded"])]
        for f in ("mean", "moments", "with_zero"):
            ss = list(map(int, c[f + "_possible"].split()))
            e += ss[0], ss[-1]
            assert e[0] in ss
        data.setdefault(k, {})[c["arm"], h] = e
    keys = sorted(data)
    pairs = sorted({k[2] for k in keys})
    assert len(keys) == 48 and len(thresholds) == 132
    thresholds = sorted(thresholds)
    A = ["coordinator", "team", "s1", "s2", "s3"]
    schema = ["recorded", "mean", "moments", "with_zero"]
    array = np.array(
        [
            [
                [data[k][arm, -(-q.numerator * k[3] // q.denominator)] for q in thresholds]
                for k in keys
            ]
            for arm in A
        ],
        dtype=int,
    )
    groups = [("all", list(range(48)))]
    for b in [0, 1]:
        for v in sorted({k[b] for k in keys}):
            groups.append((v, [i for i, k in enumerate(keys) if k[b] == v]))
    for v in pairs:
        groups.append(("omit_" + v, [i for i, k in enumerate(keys) if k[2] != v]))

    rows = []
    mix = []
    sens = []
    B = np.random.default_rng(619042).multinomial(12, [1 / 12] * 12, 10000)

    def interval(x, y):
        lo, hi = F(0), F(1)
        for a, b in zip(map(int, x), map(int, y)):
            if a == b:
                if a <= 0:
                    return "empty"
            elif b > a:
                lo = max(lo, F(-a, b - a))
            else:
                hi = min(hi, F(a, a - b))
        if lo >= hi:
            return "empty"
        return (
            ("[" if lo == 0 and min(x) > 0 else "(")
            + str(lo)
            + ","
            + str(hi)
            + ("]" if hi == 1 and min(y) > 0 else ")")
        )

    for i in range(2, 5):
        for j in range(i):
            for l, (u, v) in enumerate([(0, 0), (2, 1), (4, 3), (6, 5)]):
                D = array[j, :, :, v] - array[i, :, :, u]
                base = dict(arm=A[i], reference=A[j], retained=schema[l])
                for group, index in groups:
                    s = D[index].sum(0)
                    k = int(np.argmin(s))
                    rows.append(
                        dict(
                            **base,
                            group=group,
                            sessions=len(index) * 10,
                            min_advantage=int(s[k]),
                            min_fraction=s[k] / (len(index) * 10),
                            attaining_right=str(thresholds[k]),
                            strict_intervals=int((s > 0).sum()),
                            tie_boundary=int((s == 0).sum()),
                            reverse_possible=int((s < 0).sum()),
                        )
                    )
                for cat in [0, 1]:
                    choices = sorted({k[cat] for k in keys})
                    x, y = [
                        D[[i for i, k in enumerate(keys) if k[cat] == choice]].sum(0)
                        for choice in choices
                    ]
                    mix.append(
                        dict(**base, left=choices[0], right=choices[1], right_weight=interval(x, y))
                    )
                bypair = np.stack(
                    [D[[i for i, k in enumerate(keys) if k[2] == p]].sum(0) for p in pairs]
                )
                w = (B @ bypair).min(axis=1)
                sens.append(
                    dict(
                        **base,
                        seed=619042,
                        draws=len(B),
                        strict=int(sum(w > 0)),
                        ties=int(sum(w == 0)),
                        negative=int(sum(w < 0)),
                        p025=np.quantile(w, 0.025),
                        p975=np.quantile(w, 0.975),
                    )
                )
    put("tables/utility_worst.csv", rows)
    put("tables/utility_mix.csv", mix)
    put("tables/utility_reweight.csv", sens)
    for r in rows:
        if r["group"] == "all" and r["retained"] == "moments":
            print(
                r["arm"],
                r["reference"],
                r["min_advantage"],
                r["attaining_right"],
                r["strict_intervals"],
            )
    assert all(
        z["min_advantage"] >= 12
        for z in rows
        if z["group"] == "all"
        and z["arm"] == "s3"
        and z["reference"] == "coordinator"
        and z["retained"] == "moments"
    )


if __name__ == "__main__":
    run()
