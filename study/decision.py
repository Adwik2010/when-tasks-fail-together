from collections import Counter
from fractions import Fraction as F
from itertools import permutations, product

from . import diagnostics as diag
from .bounds import attainable, miss, variance
from .files import put, read, readjs, save


def joined(columns, block):
    singles = [c for i, c in enumerate(columns) if i not in block]
    assert len(block) <= 2
    if block:
        singles.append(tuple(map(sum, zip(*(columns[i] for i in block)))))
    return singles


def product_miss(cols, n):
    pmf = Counter({0: 1})
    for c in cols:
        out = Counter()
        for k, m in pmf.items():
            for x in c:
                out[k + x] += m
        pmf = out
    assert sum(pmf.values()) == 3 ** len(cols)
    return F(sum(m for k, m in pmf.items() if 2 * k < n), sum(pmf.values()))


def enumerate_rows(cols, block, tags):
    def law(c):
        return set(
            tuple(c[j] for j in perm)
            for perm in permutations(range(3))
            if all(tags[i] == tags[j] for i, j in enumerate(perm))
        )

    def paired(c):
        return sorted((tags[r], *(c[j][r] for j in block)) for r in range(3))

    base = paired(cols)
    freq = Counter()
    for outcome in product(*(law(c) for c in cols)):
        if paired(outcome) == base:
            freq[tuple(map(sum, zip(*outcome)))] += 1
    return freq


def full_law(cols, block, tags):
    n = len(cols)
    reduced = joined(cols, block)
    dist = Counter({(0, 0, 0): 1})
    for c in reduced:
        nxt = Counter()
        options = {
            tuple(c[i] for i in a)
            for a in permutations(range(3))
            if all(tags[j] == tags[i] for j, i in enumerate(a))
        }
        for u, count in dist.items():
            for v in options:
                nxt[tuple(a + b for a, b in zip(u, v))] += count
        dist = nxt
    raw = enumerate_rows(cols, block, tags)
    assert set(dist) == set(raw)
    assert all(raw[t] * sum(dist.values()) == dist[t] * sum(raw.values()) for t in raw)
    laws = [Counter(), Counter()]
    for t, count in dist.items():
        for law, val in zip(laws, [variance(t, n), miss(t, n)]):
            law[val] += F(count, sum(dist.values()))
    if len(set(tags)) == 1:
        assert sum(x * p for x, p in laws[1].items()) == product_miss(reduced, n)
    return laws, sum(raw.values())


def coupling(cells, tasks, conflict):
    output = []
    laws = []
    tests = 0
    for day in [False, True]:
        pop = []
        for c in cells:
            slots = c["slots"].split("|")
            ids = c["trials"].split("|")
            cols = [tuple(int(tasks[id, s]["full"]) for id in ids) for s in slots]
            block = [j for j, k in enumerate(slots) if k in conflict]
            tags = c["blocks"].split("|") if day else [0] * 3
            d, count = full_law(cols, block, tags)
            t = list(map(sum, zip(*cols)))
            pop.append((c, d, [variance(t, len(slots)), miss(t, len(slots))]))
            tests += count
            for j, stat in enumerate(["variance", "shortfall"]):
                for x, p in sorted(d[j].items()):
                    laws.append(
                        dict(
                            arm=c["arm"],
                            wid=c["wid"],
                            day=day,
                            blocks=len(joined(cols, block)),
                            assignments=count,
                            statistic=stat,
                            value=str(x),
                            mass=str(p),
                        )
                    )
        for omit in ["none", "no_post", "omit_leader_no_post"] + sorted(
            set(c["wid"] for c in cells)
        ):
            sub = [
                q
                for q in pop
                if (not int(q[0]["post"]) if "no_post" in omit else q[0]["wid"] != omit)
                and (omit != "omit_leader_no_post" or not q[0]["wid"].endswith("6c4c1d2f"))
            ]
            w = diag.cell_weights([c for c, _, _ in sub])
            for j, stat in enumerate(["variance", "shortfall"]):
                ds = [d[j] for _, d, _ in sub]
                target = sum(b * v[j] for b, (_, _, v) in zip(w, sub))
                expected = sum(b * sum(x * p for x, p in d.items()) for b, d in zip(w, ds))
                low, high = diag.cross_bound(ds, w, target)
                witness = diag.align(ds, w)
                assert sum(m for x, m in witness.items() if x >= target) == low
                independent = diag.product_tail(ds, w, target)
                assert high >= independent
                if omit == "none" and not day:
                    chk = readjs("tables/row_moments.json")["output_pair_check"]
                    assert abs(float(expected) - chk[["sample_variance", "shortfall"][j]]) < 1e-12
                output.append(
                    dict(
                        day=day,
                        omitted=omit,
                        statistic=stat,
                        cells=len(sub),
                        variable=sum(len(d) > 1 for d in ds),
                        observed=float(target),
                        center=float(expected),
                        independent=float(independent),
                        witness=float(low),
                        upper=float(high),
                        exact_independent=str(independent),
                        exact_witness=str(low),
                        exact_upper=str(high),
                    )
                )
    put("tables/conflict_laws.csv", laws)
    put("tables/conflict_couplings.csv", output)
    return tests


def policy_set(rows, tasks, conflict, endpoint):
    wids = {}
    info = {}
    for row in rows:
        slots = row["slot_ids"].split("|")
        trials = row["trials"].split("|")
        assert len(trials) == 3 and len(slots) == int(row["n"])

        def field(key):
            return [tuple(int(tasks[t, s][key]) for t in trials) for s in slots]

        full = field("full")
        claimed = field("claimed")
        done = field("done")
        cols = (
            full
            if endpoint == "credit"
            else [tuple(x * y for x, y in zip(a, b)) for a, b in zip(full, done)]
        )
        block = [j for j, s in enumerate(slots) if s in conflict]
        n = len(slots)
        total = tuple(map(sum, zip(*cols)))
        obs = miss(total, n)
        record = dict(
            observed=obs,
            product=product_miss(cols, n),
            paired=product_miss(joined(cols, block), n),
            mean=F(sum(total), 3 * n),
        )
        for name, strata in [("block", None), ("claims", claimed), ("done", done)]:
            possible = attainable(cols, block, strata)
            rates = {miss(v, n) for v in possible}
            assert obs in rates and total in possible
            record[name + "_min"] = min(rates)
            record[name + "_max"] = max(rates)
        assert record["block_min"] <= record["paired"] <= record["block_max"]
        wids.setdefault(row["policy"], set()).add(row["wid"])
        info[row["policy"], row["wid"]] = record
    joint = set.intersection(*wids.values())
    out = []
    detail = []
    for policy in ["fixed-k2", "guidance", "serial"]:
        group = wids[policy] & wids["native"]
        base = next(
            v
            for v in read("tables/policy_bounds.csv")
            if v["policy"] == policy and v["restriction"] == "conflict_block"
        )
        assert int(base["workloads"]) == len(group)
        for support, ids in [("strict_pair", group), ("all_four", joint)] + [
            ("omit_" + wid, group - {wid}) for wid in sorted(group)
        ]:

            def mean(p, k):
                return sum(info[p, w][k] for w in ids) / len(ids)

            result = dict(
                policy=policy,
                endpoint=endpoint,
                support=support,
                workloads=len(ids),
                sessions_per_arm=3 * len(ids),
                ids="|".join(sorted(ids)),
            )
            for key in ["observed", "product", "paired", "mean"]:
                a = mean("native", key)
                b = mean(policy, key)
                result["native_" + key] = float(a)
                result["alt_" + key] = float(b)
                result[key] = float(b - a)
                result["exact_" + key] = str(b - a)
            for name in ["block", "claims", "done"]:
                lo = mean(policy, name + "_min") - mean("native", name + "_max")
                hi = mean(policy, name + "_max") - mean("native", name + "_min")
                result[name + "_lo"] = float(lo)
                result[name + "_hi"] = float(hi)
            if endpoint == "credit" and support == "strict_pair":
                for k, u in [
                    ("block_lo", "low"),
                    ("block_hi", "high"),
                    ("observed", "observed"),
                    ("mean", "mean_change"),
                ]:
                    assert abs(result[k] - float(base[u])) < 1e-12
            out.append(result)
        for wid in sorted(group):
            for arm in ("native", policy):
                detail.append(
                    dict(
                        policy=policy,
                        arm=arm,
                        wid=wid,
                        endpoint=endpoint,
                        **{k: str(v) for k, v in info[arm, wid].items()},
                    )
                )
    return out, detail


def run():
    conflict = set(readjs("config/locked.json")["conflict"])
    tasks = {
        (q["trial_id"], q["workload_task_instance_id"]): q
        for q in read("tables/tasks.csv")
        if q["tier"] == "medium" and q["setting"] == "stream" and q["eligible"] == "1"
    }
    cells = [q for q in read("tables/cells.csv") if q["frame"] == "primary"]
    grid = [
        q
        for q in read("audit/matrices.csv")
        if q["tier"] == "medium"
        and q["arm"] == "glm"
        and q["strict"] == "True"
        and q["repair"] == "False"
        and q["policy"] in ["native", "fixed-k2", "guidance", "serial"]
    ]
    count = coupling(cells, tasks, conflict)
    a, b = policy_set(grid, tasks, conflict, "credit")
    c, d = policy_set(grid, tasks, conflict, "credit_and_done")
    put("tables/policy_decision.csv", a + c)
    put("tables/policy_decision_cells.csv", b + d)
    loss = []
    for r in read("tables/alignment_bounds.csv"):
        if r["frame"] != "primary" or r["arm"] != "all":
            continue
        for score in ["half", "half_same_A", "sixty", "sixty_same_A"]:
            lo = float(r[score + "_lo"])
            hi = float(r[score + "_hi"])
            loss.append(
                dict(
                    scheme=r["scheme"],
                    score=score,
                    low=lo,
                    high=hi,
                    midpoint=(hi + lo) / 2,
                    minimax_error=(hi - lo) / 2,
                )
            )
    put("tables/release_loss.csv", loss)
    put(
        "tables/policy_regret.csv",
        [
            dict(
                policy=q["policy"],
                workloads=q["workloads"],
                support=q["support"],
                worst_if_native=max(0, -q["block_lo"]),
                worst_if_alternative=max(0, q["block_hi"]),
                minimax_deterministic=max(0, min(-q["block_lo"], q["block_hi"])),
            )
            for q in a
        ],
    )
    save(
        "audit/decision_checks.json",
        dict(
            verified_cell_laws=2 * len(cells),
            filtered_assignments=count,
            status="Direct filtered enumeration and block convolution agree for every ordered count probability. Strict observed and bounded policy differences agree with the earlier separate computation.",
        ),
    )


if __name__ == "__main__":
    run()
