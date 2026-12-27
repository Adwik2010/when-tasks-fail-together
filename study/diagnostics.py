from bisect import bisect_left
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import fsum, lcm, prod

import numpy as np

from .compute import score
from .files import put, read


def metric(k, n, m):
    a = F(sum((x - y) ** 2 for x, y in combinations(k, 2)), 6 * n * n)
    return a, a - F(m, 3 * n * n), F(sum(2 * x < n for x in k), 3)


def exact(columns, groups):
    states = Counter({(0, 0, 0): 1})
    for x, g in zip(columns, groups, strict=True):
        assignments = {
            tuple(x[j] for j in p)
            for p in permutations(range(3))
            if all(g[i] == g[j] for i, j in enumerate(p))
        }
        assert x in assignments
        more = Counter()
        for a, u in states.items():
            for b in assignments:
                more[tuple(v + w for v, w in zip(a, b))] += u
        states = more
    n = len(columns)
    m = sum(0 < sum(z) < 3 for z in columns)
    hist = Counter()
    for k, u in states.items():
        hist[metric(k, n, m)] += u
    assert sum(hist.values()) > 0
    return hist


def mass(hist, index):
    d = Counter()
    for key, w in hist.items():
        d[key[index]] += F(w, sum(hist.values()))
    assert sum(d.values()) == 1
    return d


def align(ds, w):
    events = defaultdict(F)
    for d, b in zip(ds, w, strict=True):
        q = old = F(0)
        for val, p in sorted(d.items(), reverse=True):
            events[q] += b * (val - old)
            old = val
            q += p
        assert q == 1
    edges = sorted(set(events) | {F(1)})
    dist = Counter()
    value = F(0)
    for lo, hi in zip(edges, edges[1:]):
        value += events[lo]
        dist[value] += hi - lo
    assert sum(dist.values()) == 1
    return dist


def cross_bound(ds, w, t):
    events = defaultdict(F)
    for distribution, b in zip(ds, w):
        old = F(0)
        q = F(0)
        for x, p in sorted(distribution.items(), reverse=True):
            events[q] += b * (x - old)
            old = x
            q += p
        assert q == 1
    events[F(1)] += 0
    slope = F(0)
    balance = F(0)
    start = F(0)
    aligned = F(0)
    for q, change in sorted(events.items()):
        if slope >= t:
            aligned += q - start
        if balance + (q - start) * (slope - t) < 0:
            limit = start + balance / (t - slope)
            assert 0 <= aligned <= limit <= 1
            return aligned, limit
        balance += (q - start) * (slope - t)
        slope += change
        start = q
    return aligned, F(1)


def cell_weights(xs):
    counts = Counter(x["arm"] for x in xs)
    return [F(1, len(counts) * counts[x["arm"]]) for x in xs]


def product_tail(ds, w, t):
    unit = lcm(t.denominator, *[(v * b).denominator for d, b in zip(ds, w) for v in d])
    groups = [{0: 1}, {0: 1}]
    for law, weight in sorted(zip(ds, w), key=lambda pair: len(pair[0]), reverse=True):
        g = int(len(groups[0]) > len(groups[1]))
        den = lcm(*(p.denominator for p in law.values()))
        step = [(int(v * weight * unit), int(p * den)) for v, p in law.items()]
        h = defaultdict(int)
        for x, y in groups[g].items():
            for dx, m in step:
                h[x + dx] += m * y
        assert sum(h.values()) == den * sum(groups[g].values())
        groups[g] = h
    a, b = groups
    support = sorted(b)
    prefix = [0]
    for x in support:
        prefix.append(prefix[-1] + b[x])
    cut = int(t * unit)
    numerator = sum(v * (prefix[-1] - prefix[bisect_left(support, cut - z)]) for z, v in a.items())
    return F(numerator, sum(a.values()) * prefix[-1])


def diagnostic_references(cells, lookup):
    out = []
    laws = []
    failure = []
    histrows = []
    partition = []
    for c in cells:
        tag = dict(arm=c["arm"], wid=c["wid"])
        ids = c["trials"].split("|")
        slots = c["slots"].split("|")

        def cols(key):
            return [tuple(int(lookup[tr, s][key]) for tr in ids) for s in slots]

        full = cols("full")
        cl = cols("claimed")
        done = cols("done")
        obs = metric(tuple(map(sum, zip(*full))), len(slots), sum(0 < sum(z) < 3 for z in full))
        assert (
            max(abs(float(x) - float(c[k])) for x, k in zip(obs, ["V_obs", "delta", "tail"]))
            < 1e-12
        )
        u = (1 - np.array(full).T) * (1 - np.array(cl).T)
        v = (1 - np.array(full).T) * np.array(cl).T
        du = score(u)["delta"]
        dv = score(v)["delta"]
        mixed = (
            sum(
                float(np.cov(u[:, i], v[:, j])[0, 1])
                for i in range(len(slots))
                for j in range(len(slots))
                if i != j
            )
            * 2
            / len(slots) ** 2
        )
        assert abs(du + dv + mixed - float(obs[1])) < 1e-12
        failure.append(dict(**tag, unclaimed=du, claimed=dv, mixed=mixed, total=float(obs[1])))
        types = ["always" if sum(x) == 3 else "sometimes" if sum(x) else "never" for x in cl]
        pairs = Counter()
        assoc = Counter()
        for i, j in combinations(range(len(slots)), 2):
            key = "_".join(sorted([types[i], types[j]]))
            pairs[key] += 1
            assoc[key] += float(np.cov(full[i], full[j])[0, 1]) * 2 / len(slots) ** 2
        assert abs(sum(assoc.values()) - float(obs[1])) < 1e-12
        partition.append(dict(**tag, counts=Counter(types), pairs=pairs, assoc=assoc))
        for label, sets in [
            ("original", [(0, 0, 0)] * len(slots)),
            ("job_day", [c["blocks"].split("|")] * len(slots)),
            ("claimed", cl),
            ("done", done),
        ]:
            h = exact(full, sets)
            d = mass(h, 1)
            e = mass(h, 2)
            ev = sum(k[0] * count for k, count in h.items()) / sum(h.values())
            et = sum(x * p for x, p in e.items())
            if label == "original":
                assert sum(x * p for x, p in d.items()) == 0
                assert abs(float(et) - float(c["ref"])) < 1e-12
            a, b, z = obs
            row = dict(
                **tag,
                reference=label,
                allocations=sum(h.values()),
                variable_variance=int(len(d) > 1),
                variable_misses=int(len(e) > 1),
                V_obs=float(a),
                expected_variance=float(ev),
                excess=float(a - ev),
                tail=float(z),
                expected_tail=float(et),
                tail_gap=float(z - et),
                exact_upper_delta=float(sum(p for x, p in d.items() if x >= b)),
                exact_upper_miss=float(sum(p for x, p in e.items() if x >= z)),
            )
            out.append(row)
            for (ax, dx, tx), count in sorted(h.items()):
                histrows.append(
                    dict(
                        **tag,
                        reference=label,
                        V_obs=float(ax),
                        delta=float(dx),
                        miss_rate=float(tx),
                        count=count,
                        denominator=sum(h.values()),
                    )
                )
            laws.append((row, d, e, b, z))
    put("tables/exact_cell_laws.csv", histrows)
    put("tables/intake_references_cells.csv", out)
    put("tables/failure_parts_cells.csv", failure)
    total = []
    bounds = []
    parts = []
    categories = []
    for panel, xx in [
        ("primary", cells),
        ("omit_leader", [c for c in cells if not c["wid"].endswith("6c4c1d2f")]),
        ("no_post", [c for c in cells if not int(c["post"])]),
        (
            "omit_leader_no_post",
            [c for c in cells if not int(c["post"]) and not c["wid"].endswith("6c4c1d2f")],
        ),
    ]:
        ids = {(c["arm"], c["wid"]) for c in xx}

        def keep(c):
            return (c["arm"], c["wid"]) in ids

        w = cell_weights(xx)
        f = [r for r in failure if keep(r)]

        def avg(q, k):
            return fsum(float(p) * r[k] for p, r in zip(w, q, strict=True))

        parts.append(
            dict(
                panel=panel,
                cells=len(xx),
                **{k: avg(f, k) for k in ["unclaimed", "claimed", "mixed", "total"]},
            )
        )
        f2 = [r for r in partition if keep(r)]
        counts = sum((x["counts"] for x in f2), Counter())
        for pair in sorted(
            {"_".join(sorted(a)) for a in product(["always", "sometimes", "never"], repeat=2)}
        ):
            categories.append(
                dict(
                    panel=panel,
                    cells=len(xx),
                    pair=pair,
                    **dict(counts),
                    pairs=sum(x["pairs"][pair] for x in f2),
                    contribution=fsum(float(b) * x["assoc"][pair] for b, x in zip(w, f2)),
                )
            )
        assert (
            abs(
                sum(z["contribution"] for z in categories if z["panel"] == panel)
                - parts[-1]["total"]
            )
            < 1e-12
        )
        for label in ["original", "job_day", "claimed", "done"]:
            sub = [z for z in laws if keep(z[0]) and z[0]["reference"] == label]
            q = [z[0] for z in sub]
            assert all(
                (c["arm"], c["wid"]) == (z["arm"], z["wid"]) for c, z in zip(xx, q, strict=True)
            )
            r = dict(
                panel=panel,
                cells=len(xx),
                reference=label,
                **{
                    k: avg(q, k)
                    for k in [
                        "V_obs",
                        "expected_variance",
                        "excess",
                        "tail",
                        "expected_tail",
                        "tail_gap",
                    ]
                },
                varying_A=sum(z["variable_variance"] for z in q),
                varying_miss=sum(z["variable_misses"] for z in q),
            )
            r["ratio"] = r["V_obs"] / r["expected_variance"]
            total.append(r)
            if label in ["original", "job_day"]:
                for j, name in [(1, "delta"), (2, "shortfall")]:
                    target = sum(p * z[j + 2] for p, z in zip(w, sub))
                    ds = [z[j] for z in sub]
                    aligned, limit = cross_bound(ds, w, target)
                    p = product_tail(ds, w, target)
                    assert aligned == sum(m for v, m in align(ds, w).items() if v >= target)
                    by_system = []
                    for arm in sorted(set(z["arm"] for z in xx)):
                        keep_ix = [i for i, z in enumerate(xx) if z["arm"] == arm]
                        by_system.append(align([ds[i] for i in keep_ix], [w[i] for i in keep_ix]))
                    by_system_p = product_tail(by_system, [F(1)] * len(by_system), target)
                    assert max(p, by_system_p) <= limit
                    bounds.append(
                        dict(
                            panel=panel,
                            reference=label,
                            statistic=name,
                            threshold=float(target),
                            product_tail=float(p),
                            product_fraction=str(p),
                            aligned_within_system=float(by_system_p),
                            system_fraction=str(by_system_p),
                            aligned_quantiles=float(aligned),
                            upper_bound=float(limit),
                            upper_fraction=str(limit),
                        )
                    )
    put("tables/intake_references.csv", total)
    put("tables/coupling_bounds.csv", bounds)
    put("tables/failure_parts.csv", parts)
    put("tables/intake_pair_components.csv", categories)


def floors(cells):
    rows = [x for x in read("tables/distributions.csv") if x["frame"] == "primary"]
    steps = sorted(set(F(int(x["k"]), int(x["n"])) for x in rows))
    out = []
    for arm in ["all"] + sorted({x["arm"] for x in cells}):
        cc = [x for x in cells if arm == "all" or x["arm"] == arm]
        w = {(c["arm"], c["wid"]): q for q, c in zip(cell_weights(cc), cc)}
        for a, b in zip(steps, steps[1:]):
            chosen = [
                x for x in rows if (x["arm"], x["wid"]) in w and F(int(x["k"]), int(x["n"])) < b
            ]

            def rate(key):
                return fsum(float(x[key]) * float(w[x["arm"], x["wid"]]) for x in chosen)

            obs = rate("observed_mass")
            ref = rate("reference_mass")
            out.append(
                dict(
                    arm=arm,
                    left_open=str(a),
                    right_inclusive=str(b),
                    upper_floor=float(b),
                    cells=len(cc),
                    trials=len(cc) * 3,
                    observed=obs,
                    reference=ref,
                    gap=obs - ref,
                    status="specified half" if b == F(1, 2) else "exploratory",
                )
            )
    p = next(x for x in out if x["arm"] == "all" and x["right_inclusive"] == "1/2")
    assert abs(p["observed"] - 0.2) < 1e-12 and abs(p["reference"] - 0.14543895747599456) < 1e-12
    put("tables/delivery_floors.csv", out)


def timing(lookup):
    grid = [
        r
        for r in read("audit/matrices.csv")
        if r["tier"] == "medium"
        and r["policy"] == "native"
        and r["repair"] == "False"
        and r["reconstruction"] == "True"
    ]
    choices = {}
    detail = []
    sums = []
    for c in grid:
        ids = c["trials"].split("|")
        slots = c["slot_ids"].split("|")
        rows = [[lookup[t, s] for s in slots] for t in ids]
        assert all(x["eligible"] == "1" for row in rows for x in row)
        y = np.array([[float(x["raw"]) == 1 for x in row] for row in rows], dtype=int)
        flags = [row[0]["unresolved_r2"] == "1" for row in rows]
        rev = [(i, j) for i, r in enumerate(y) if flags[i] for j, a in enumerate(r) if a]
        assert len(rev) <= 10 and len(ids) == 3
        options = []
        for bits in product((0, 1), repeat=len(rev)):
            for ij, b in zip(rev, bits):
                y[ij] = b
            z = score(y)
            options.append(
                [z[k] for k in ["V_obs", "V_ind", "delta", "tail_gap", "tail", "ref", "margin15"]]
            )
        arr = np.array(options)
        choices[c["arm"], c["wid"]] = arr
        detail.append(
            dict(
                arm=c["arm"],
                wid=c["wid"],
                same_service=c["same_service"],
                n=len(slots),
                flagged_trials=sum(flags),
                revocable=len(rev),
                matrices=len(options),
                delta_low=min(arr[:, 2]),
                delta_high=max(arr[:, 2]),
                gap_low=min(arr[:, 3]),
                gap_high=max(arr[:, 3]),
            )
        )
    comparison = {r["frame"]: r for r in read("tables/summary.csv")}
    for label, included, checks in [
        (
            "same_configuration",
            [c for c in grid if c["same_service"] == "True"],
            ["strict_config_nominal", "strict_config_raw"],
        ),
        (
            "service_relaxed",
            grid,
            [
                "release_" + t
                for t in (
                    "nominal",
                    "raw",
                    "scaled",
                    "conservative",
                    "scaled_conservative",
                    "whole",
                    "whole_conservative",
                )
            ],
        ),
    ]:
        a = [choices[c["arm"], c["wid"]] for c in included]
        w = list(map(float, cell_weights(included)))
        row = dict(
            support=label,
            cells=len(a),
            trials=3 * len(a),
            observations=sum(3 * int(c["n"]) for c in included),
            affected_cells=sum(len(z) > 1 for z in a),
            possible_patterns=prod(len(z) for z in a),
        )
        for mode, fun in [("low", min), ("high", max)]:
            for j, key in enumerate(
                ["V_obs", "V_ind", "delta", "tail_gap", "tail", "ref", "margin15"]
            ):
                row[key + "_" + mode] = fsum(b * fun(x[:, j]) for b, x in zip(w, a))
            assert row["V_ind_" + mode] > 0

            lo = 0.0
            hi = 11.0
            for _ in range(60):
                mid = (lo + hi) / 2
                v = fsum(b * fun(x[:, 0] - mid * x[:, 1]) for b, x in zip(w, a))
                if v >= 0:
                    lo = mid
                else:
                    hi = mid
            row["ratio_" + mode] = (lo + hi) / 2
            assert abs(v) < 1e-12
        for frame in checks:
            z = comparison[frame]
            assert int(z["cells"]) == len(a)
            for key in ["V_obs", "V_ind", "delta", "tail_gap", "tail", "ref", "margin15", "ratio"]:
                assert row[key + "_low"] - 1e-12 <= float(z[key]) <= row[key + "_high"] + 1e-12
        sums.append(row)
    put("tables/clock_envelope_cells.csv", detail)
    put("tables/clock_envelope.csv", sums)


def run():
    primary = [c for c in read("tables/cells.csv") if c["frame"] == "primary"]
    assert all(c["R"] == "3" for c in primary)
    lookup = {
        (x["trial_id"], x["workload_task_instance_id"]): x
        for x in read("tables/tasks.csv")
        if x["setting"] == "stream" and x["tier"] == "medium" and x["policy"] == "native"
    }

    coin = {F(0): F(1, 2), F(1): F(1, 2)}
    assert cross_bound([coin] * 2, [F(1, 2)] * 2, F(1, 2)) == (F(1, 2), F(1))
    assert cross_bound([coin] * 2, [F(1, 2)] * 2, F(1)) == (F(1, 2), F(1, 2))
    assert product_tail([coin] * 2, [F(1, 2)] * 2, F(1)) == F(1, 4)
    assert product_tail([coin] * 2, [F(1, 2)] * 2, F(1, 2)) == F(3, 4)
    times = {
        v["trial_id"]: float(v["elapsed"])
        for v in read("tables/trials.csv")
        if v["setting"] == "stream"
    }
    ids = {t for r in primary for t in r["trials"].split("|")}
    timing_rows = [
        dict(
            trial_id=x["trial"],
            elapsed=times[x["trial"]],
            nominal_span=5 * int(x["mem_stop"]),
            nominal_ratio=5 * int(x["mem_stop"]) / times[x["trial"]],
        )
        for x in read("audit/health.csv")
        if x["trial"] in ids
    ]
    assert len(timing_rows) == len(ids)
    put("audit/primary_clock_spans.csv", timing_rows)
    diagnostic_references(primary, lookup)
    floors(primary)
    timing(lookup)
    from .interpretation import run as composition_checks

    composition_checks()
