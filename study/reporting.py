from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement
from math import isqrt

from . import bounds
from . import diagnostics as diag
from .files import put, read, save


def summary(n, t):
    T = sum(t)
    Q = sum(z * z for z in t)
    mean = (200 * T + 3 * n) // (6 * n)
    sd = (1 + isqrt((40000 * (3 * Q - T * T)) // (6 * n * n))) // 2
    return mean, sd, int(3 * t[1] >= T)


@lru_cache(None)
def encode(n):
    if type(n) != int or not 1 <= n <= 100:
        raise ValueError("Expected integer n from 1 to 100")
    return {t: summary(n, t) for t in combinations_with_replacement(range(n + 1), 3)}


def decode(n, mu, sd=None, bit=None, columns=None):
    if bit not in [0, 1, None] or not 0 <= mu <= 100:
        raise ValueError("Invalid mean or bit")
    if columns is not None and (len(columns) != n or any(q not in range(4) for q in columns)):
        raise ValueError("Three-repeat integer success counts required")

    def allowed(t):
        if columns is None:
            return True

        return sum(t) == sum(columns) and t[0] >= columns.count(3) and t[2] <= n - columns.count(0)

    return [
        t
        for t, (a, b, c) in encode(n).items()
        if mu == a and (sd is None or sd == b) and (bit is None or c == bit) and allowed(t)
    ]


def universal():
    rows = []
    examples = []
    for n in range(1, 31):
        g = defaultdict(list)
        h = defaultdict(list)
        o = defaultdict(list)
        for t, y in encode(n).items():
            g[y[:2]].append(t)
            h[y].append(t)
            o[sum(t), sum(a * a for a in t)].append(t)

            mu, sd, bit = y
            assert 3 * n * (2 * mu - 1) <= 200 * sum(t) < 3 * n * (2 * mu + 1)
            assert max(0, 2 * sd - 1) ** 2 <= 40000 * bounds.variance(t, n) < (2 * sd + 1) ** 2
            assert bit == (t[1] - t[0] >= t[2] - t[1])
        for name, z in [("rounded", g), ("rounded_bit", h), ("exact", o)]:
            peak = max(map(len, z.values()))
            rows.append(
                dict(
                    n=n,
                    summary=name,
                    histograms=len(encode(n)),
                    groups=len(z),
                    ambiguous=sum(len(x) > 1 for x in z.values()),
                    largest_group=peak,
                    extra_bits=(peak - 1).bit_length(),
                )
            )
            if peak > 1:
                key, v = next((a, b) for a, b in z.items() if len(b) == peak)
                examples.append(dict(n=n, summary=name, report=key, histograms=v))
        assert n > 12 or all(len(v) == 1 for v in h.values())
    assert summary(13, (0, 2, 9)) == summary(13, (1, 1, 9))
    assert summary(4, (0, 3, 3))[:2] == summary(4, (1, 1, 4))[:2]
    put("tables/encoding.csv", rows)
    save("audit/encoding_collisions.json", examples)


def run():
    universal()
    groups = []
    detail = []
    policies = defaultdict(dict)
    tasks = {
        (t["trial_id"], t["workload_task_instance_id"]): int(t["full"])
        for t in read("tables/tasks.csv")
        if t["setting"] == "stream" and t["eligible"] == "1" and t["full"] in ("0", "1")
    }
    schemes = ["mean", "columns", "mean_sd", "columns_sd", "mean_sd_bit", "observed"]
    for row in read("audit/matrices.csv"):
        if row["strict"] != "True" or row["repair"] != "False":
            continue
        arm = row["arm"]
        policy = row["policy"]
        wid = row["wid"]
        if row["tier"] == "medium" and policy == "native":
            panel = "primary"
        elif (
            row["tier"] == "medium"
            and arm == "glm"
            and policy in ["fixed-k2", "guidance", "serial"]
        ):
            panel = "GLM_alternatives"
        elif row["tier"] == "heavy" and policy == "native":
            panel = "heavy"
        else:
            continue
        cols = [
            tuple(tasks[t, s] for t in row["trials"].split("|")) for s in row["slot_ids"].split("|")
        ]
        n = len(cols)
        m = list(map(sum, cols))
        hist = tuple(sorted(map(sum, zip(*cols))))
        mu, sd, bit = summary(n, hist)
        info = dict(arm=arm, wid=wid, policy=policy, panel=panel, n=n, mean=mu, sd=sd, bit=bit)
        sets = [
            decode(n, mu),
            decode(n, mu, columns=m),
            decode(n, mu, sd),
            decode(n, mu, sd, columns=m),
            decode(n, mu, sd, bit),
            [hist],
        ]
        assert len(hist) == 3 and all(hist in z for z in sets)
        assert set(sets[1]) == {tuple(sorted(q)) for q in bounds.attainable(cols)}
        st = dict(zip(schemes, sets))
        groups.append((info, st))
        if arm == "glm" and panel != "heavy":
            policies[policy][wid] = (info, st)
        for name, options in st.items():
            rates = list(bounds.miss(t, n) for t in options)
            detail.append(
                dict(
                    **info,
                    known=name,
                    possibilities=len(options),
                    low=float(min(rates)),
                    high=float(max(rates)),
                    counts="|".join(" ".join(map(str, t)) for t in options),
                )
            )
    put("tables/summary_identification_cells.csv", detail)
    pooled = []
    for panel in ["primary", "heavy", "GLM_alternatives", "GLM_all"]:
        sub = [
            (i, s)
            for i, s in groups
            if i["panel"] == panel
            or (panel == "GLM_all" and i["arm"] == "glm" and i["panel"] != "heavy")
        ]
        weights = diag.cell_weights([i for i, s in sub])
        for name in schemes:
            limits = [
                (w, [bounds.miss(t, i["n"]) for t in st[name]]) for w, (i, st) in zip(weights, sub)
            ]
            pooled.append(
                dict(
                    panel=panel,
                    known=name,
                    cells=len(sub),
                    unique=sum(len(st[name]) == 1 for i, st in sub),
                    half_identified=sum(min(v) == max(v) for w, v in limits),
                    low=float(sum(w * min(v) for w, v in limits)),
                    high=float(sum(w * max(v) for w, v in limits)),
                )
            )
    put("tables/summary_identification.csv", pooled)
    rows = []
    points = []
    for policy in ["fixed-k2", "guidance", "serial"]:
        use = sorted(set(policies["native"]) & set(policies[policy]))
        assert all(policies["native"][k][0]["n"] == policies[policy][k][0]["n"] for k in use)
        ns = [policies["native"][k][0]["n"] for k in use]
        grid = sorted({F(j, n) for n in ns for j in range(n + 1)} | {F(1, 2)})

        def limits(arm, f, name):
            rates = [
                [bounds.miss(t, n, f.numerator, f.denominator) for t in policies[arm][k][1][name]]
                for n, k in zip(ns, use)
            ]
            return sum(map(min, rates)) / len(use), sum(map(max, rates)) / len(use)

        for name in schemes:
            width = F(0)
            identified = F(0)
            half = None
            for left, right in zip(grid, grid[1:]):
                a, b = limits("native", right, name)
                h, j = limits(policy, right, name)
                lo = h - b
                hi = j - a
                fixed = int(lo > 0 or hi < 0 or lo == hi == 0)
                width += (right - left) * (hi - lo)
                identified += (right - left) * fixed
                points.append(
                    dict(
                        policy=policy,
                        known=name,
                        workloads=len(use),
                        left=str(left),
                        right=str(right),
                        lo=float(lo),
                        hi=float(hi),
                        sign_identified=fixed,
                    )
                )
                if right == F(1, 2):
                    half = (lo, hi)
            rows.append(
                dict(
                    policy=policy,
                    known=name,
                    workloads=len(use),
                    lo=float(half[0]),
                    hi=float(half[1]),
                    sign_identified_length=float(identified),
                    exact_length=str(identified),
                    mean_width=float(width),
                )
            )
    put("tables/summary_policy.csv", rows)
    put("tables/summary_policy_floors.csv", points)
    assert len(groups) == 70 and sum(len(x) for x in policies.values()) == 33


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Report compatibility, integer arithmetic. Only three repeats for this decoder.\nIssue the mean and the *sample* SD in whole percentage points, ties rounded up.\nOptional field states if the middle count is at least the arithmetic mean.\n"
    )
    for field in ["n", "mean", "sd", "bit"]:
        parser.add_argument("--" + field, type=int, required=field in ["n", "mean"])
    args = parser.parse_args()
    answer = decode(args.n, args.mean, args.sd, args.bit)
    print(json.dumps(dict(possibilities=len(answer), compatible_sorted_counts=answer)))
