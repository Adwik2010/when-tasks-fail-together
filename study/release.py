import json
from collections import defaultdict
from itertools import combinations_with_replacement, permutations
from math import isqrt
from pathlib import Path

from .files import put, read, save


def check_inputs(counts, r, k):
    if (
        type(r) != int
        or r < 1
        or not counts
        or not all(type(a) == int and 0 <= a <= r for a in counts)
    ):
        raise ValueError("Require nonempty integer counts each in [0,runs]")
    if type(k) != int or not 1 <= k <= len(counts):
        raise ValueError("Required integer number of full credits must be in [1,n]")


def maximum_high(counts, r, k):
    lo, hi = 0, r + 1
    while hi - lo > 1:
        h = (lo + hi) // 2
        if sum(min(h, a) for a in counts) >= k * h:
            lo = h
        else:
            hi = h
    mat = [[0] * len(counts) for _ in range(r)]
    cursor = 0
    for j, a in enumerate(counts):
        for _ in range(min(a, lo)):
            mat[cursor % lo][j] = 1
            cursor += 1
        for i in range(lo, a):
            mat[i][j] = 1
    assert [sum(x) for x in zip(*mat)] == list(counts)
    assert sum(sum(x) >= k for x in mat) == lo
    return lo, mat


def interval(counts, r, k):
    counts = list(counts)
    check_inputs(counts, r, k)
    high, good = maximum_high(counts, r, k)
    low, bad = maximum_high([r - v for v in counts], r, len(counts) - k + 1)
    return dict(
        runs=r,
        n=len(counts),
        required=k,
        min_misses=r - high,
        max_misses=low,
        hypothetical_low=good,
        hypothetical_high=[[1 - x for x in row] for row in bad],
    )


def recover_three(total, q, minimum):
    if any(type(x) != int or x < 0 for x in (total, q, minimum)):
        raise ValueError("nonnegative integers required")
    s = total - minimum
    d = 2 * (q - minimum * minimum) - s * s
    if d < 0 or isqrt(d) ** 2 != d or (s - isqrt(d)) % 2:
        raise ValueError("inconsistent moments")
    triple = (minimum, (s - isqrt(d)) // 2, (s + isqrt(d)) // 2)
    if tuple(sorted(triple)) != triple:
        raise ValueError("inconsistent minimum")
    return triple


def states(y, pair):
    r = len(y)
    options = []
    used = set(pair)
    for block in ([pair] if pair else []) + [[i] for i in range(len(y[0])) if i not in used]:
        options.append(set(permutations(tuple(sum(row[j] for j in block) for row in y))))
    support = {(0,) * r}
    for values in options:
        support = {tuple(x + y for x, y in zip(a, b)) for a in support for b in values}
    return support


def test_general():
    n_checks = 0
    for r in range(1, 5):
        for n in range(1, 5):
            for counts in combinations_with_replacement(range(r + 1), n):
                y = [tuple(int(i < c) for c in counts) for i in range(r)]
                all_sums = states(y, [])
                for k in range(1, n + 1):
                    out = interval(counts, r, k)
                    miss = [sum(x < k for x in a) for a in all_sums]
                    assert (min(miss), max(miss)) == (out["min_misses"], out["max_misses"])
                    n_checks += 1
    assert recover_three(15, 81, 3) == (3, 6, 6)
    assert recover_three(15, 81, 4) == (4, 4, 7)
    return n_checks


def run():
    cases = test_general()
    cfg = json.loads(Path("config/locked.json").read_bytes())
    grid = [
        x
        for x in read("audit/matrices.csv")
        if x["tier"] == "medium"
        and x["arm"] == "glm"
        and x["strict"] == "True"
        and x["repair"] == "False"
        and x["policy"] in ("native", "serial", "guidance", "fixed-k2")
    ]
    tasks = {
        (z["trial_id"], z["workload_task_instance_id"]): z
        for z in read("tables/tasks.csv")
        if z["setting"] == "stream"
        and z["tier"] == "medium"
        and z["arm"] == "glm"
        and z["eligible"] == "1"
    }
    trials = {u["trial_id"]: u for u in read("tables/trials.csv")}

    def data(g):
        names = g["slot_ids"].split("|")
        ids = g["trials"].split("|")
        assert len(ids) == 3
        spec = [
            (
                trials[t]["checksum"],
                trials[t]["limit_s"],
                trials[t]["agent_cap"],
                tuple(
                    (s, tasks[t, s]["instruction_sha256"], tasks[t, s]["planned_release"])
                    for s in names
                ),
            )
            for t in ids
        ]
        assert len(set(spec)) == 1
        y = [[int(tasks[t, s]["full"]) for s in names] for t in ids]
        return spec[0], y, [j for j, s in enumerate(names) if s in cfg["conflict"]]

    def evaluate(y, pair):
        n = len(y[0])
        k = (n + 1) // 2
        possible = states(y, pair)
        misses = lambda rowtotals: sum(x < k for x in rowtotals)
        m = sorted({misses(v) for v in possible})
        observed = misses(list(map(sum, y)))
        assert observed in m
        if not pair:
            a = interval([sum(c) for c in zip(*y)], 3, k)
            assert (m[0], m[-1]) == (a["min_misses"], a["max_misses"])
        return m[0], observed, m[-1]

    details = []
    summary = []
    for policy in ["fixed-k2", "guidance", "serial"]:
        for rule in ["margins", "conflict_block"]:
            rows = []
            for g in grid:
                if g["policy"] != policy:
                    continue
                v = next(x for x in grid if x["policy"] == "native" and x["wid"] == g["wid"])
                spec, y, pair = data(g)
                spec0, y0, pair0 = data(v)
                assert spec == spec0 and pair == pair0 and len(pair) <= 2
                if rule == "margins":
                    pair = []
                a, b, c = evaluate(y, pair)
                d, e, f = evaluate(y0, pair)
                item = dict(
                    policy=policy,
                    restriction=rule,
                    wid=g["wid"],
                    n=len(y[0]),
                    native_min=d,
                    native_observed=e,
                    native_max=f,
                    other_min=a,
                    other_observed=b,
                    other_max=c,
                    low=a - f,
                    observed=b - e,
                    high=c - d,
                    mean_change=(sum(map(sum, y)) - sum(map(sum, y0))) / (3 * len(y[0])),
                )
                rows.append(item)
            details += rows
            t = len(rows)
            out = dict(
                policy=policy,
                restriction=rule,
                workloads=t,
                trials=6 * t,
                mean_change=sum(z["mean_change"] for z in rows) / t,
            )
            for key in ["low", "observed", "high", "native_observed", "other_observed"]:
                out[key] = sum(z[key] for z in rows) / (3 * t)
            assert out["low"] <= out["observed"] <= out["high"]
            summary.append(out)
    put("tables/policy_bounds.csv", summary)
    put("tables/policy_bounds_cells.csv", details)

    support = []
    d = defaultdict(list)
    for c in read("tables/primary_columns.csv"):
        d[c["arm"], c["wid"]].append(tuple(map(int, c["binary_ordered"])))
    for (arm, wid), cols in d.items():
        y = list(zip(*cols))
        s = sorted(map(sum, y))
        q = sum(t * t for t in s)
        n = len(cols)
        t = tuple(s)
        tot = sum(s)
        assert recover_three(tot, q, s[0]) == t
        feasible = {tuple(sorted(u)) for u in states(y, [])}
        same = sorted(x for x in feasible if sum(j * j for j in x) == q)
        assert t in same
        support.append(
            dict(
                arm=arm,
                wid=wid,
                n=n,
                total=tot,
                Q=q,
                minimum=t[0],
                sorted_counts=" ".join(map(str, t)),
                possibilities=len(feasible),
                with_Q=len(same),
                bits_if_Q=(len(same) - 1).bit_length(),
                possible_Q="|".join(" ".join(map(str, x)) for x in same),
            )
        )
    put("tables/compact_release.csv", support)
    save(
        "audit/release_tests.json",
        dict(
            exhaustive_general_cases=cases,
            verified_primary_triples=len(support),
            status="Bounds and integer reconstruction verified. Exhaustive tests use synthetic count vectors only.",
        ),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Finite compatibility check for a release of per-task success counts.\n\nUsage: python -m study.release --runs 3 --counts 1,2,2,1 --required 2\nInputs are counts of full successes per slot across the SAME R complete sessions.\nOutput witnesses are mathematical rearrangements, never additional observations.\n"
    )
    p.add_argument("--counts", required=True)
    p.add_argument("--runs", type=int, required=True)
    p.add_argument("--required", type=int, required=True)
    opt = p.parse_args()
    print(
        json.dumps(
            interval([int(v) for v in opt.counts.split(",")], opt.runs, opt.required), indent=2
        )
    )
