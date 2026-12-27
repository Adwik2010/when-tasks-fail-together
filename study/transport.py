from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import lcm, prod

import numpy as np

from . import diagnostics as d
from .bounds import miss, variance
from .decision import full_law
from .files import put, read, readjs, save


def minimal(cuts, threshold):
    scale = lcm(threshold.denominator, *(x.denominator for line in cuts for x in line))
    target = int(threshold * scale)
    levels = [[int(x * scale) for x in line] for line in cuts]
    base = sum(x[0] for x in levels)
    active = [j for j, x in enumerate(levels) if len(x) > 1]
    suffix = [0] * (len(active) + 1)
    for i in range(len(active) - 1, -1, -1):
        row = levels[active[i]]
        suffix[i] = suffix[i + 1] + row[-1] - row[0]
    vector = [0] * len(levels)

    def visit(i, score, decrement):
        if score + suffix[i] < target or score - decrement >= target:
            return
        if score >= target:
            yield tuple(vector)
            return
        if i == len(active):
            return
        j = active[i]
        row = levels[j]
        for a, x in enumerate(row):
            vector[j] = a
            yield from visit(
                i + 1, score + x - row[0], min(decrement, x - row[a - 1]) if a else decrement
            )
        vector[j] = 0

    return list(visit(0, base, 1 + abs(target) + sum(max(row) for row in levels)))


def simplex(matrix, rhs):
    m, n = matrix.shape
    assert m == len(rhs) and n
    inv = [[F(int(i == j)) for j in range(m)] for i in range(m)]
    basis = list(range(n, n + m))
    b = rhs[:]

    def col(v):
        return matrix[:, v] if v < n else np.eye(m, dtype=np.int64)[:, v - n]

    for iteration in range(10000):
        dual = [sum((inv[j][k] for j, v in enumerate(basis) if v < n), F(0)) for k in range(m)]
        den = lcm(*(z.denominator for z in dual))
        num = [int(z * den) for z in dual]
        assert den + sum(map(abs, num)) < 2**62
        reduced = np.r_[
            den - np.asarray(num, dtype=np.int64) @ matrix, -np.array(num, dtype=np.int64)
        ]
        assert all(reduced[v] == 0 for v in basis)
        if max(reduced) <= 0:
            solution = {j: p for j, p in zip(basis, b) if p > 0 and j < n}
            assert sum(solution.values()) == sum(p * q for p, q in zip(rhs, dual))
            return solution, dual, iteration

        var = int(np.argmax(reduced > 0))
        chosen = [int(j) for j in np.flatnonzero(col(var))]
        delta = [sum((row[k] for k in chosen), F(0)) for row in inv]
        val, _, i = min((b[j] / x, basis[j], j) for j, x in enumerate(delta) if x > 0)
        inv[i] = [x / delta[i] for x in inv[i]]
        b[i] = val
        basis[i] = var
        for j, x in enumerate(delta):
            if j != i and x:
                inv[j] = [a - x * q for a, q in zip(inv[j], inv[i])]
                b[j] -= x * val
        assert min(b) >= 0
    raise RuntimeError("nontermination guard")


def solve(laws, w, t):
    aligned, U = d.cross_bound(laws, w, t)
    assert 0 < U <= 1
    cuts = []
    limits = []
    caps = [U]
    for i, (D, weight) in enumerate(zip(laws, w, strict=True)):
        total = F(0)
        keep = []
        for x, p in sorted(D.items(), reverse=True):
            keep.append(x * weight)
            total += p
            if total >= U:
                break
        cuts.append(sorted(keep))
        for j, x in enumerate(cuts[-1][1:], 1):
            limits.append((i, j))
            caps.append(sum(p for a, p in D.items() if a * weight >= x))
    states = minimal(cuts, t)
    A = np.array(
        [[1] * len(states)] + [[int(row[i] >= j) for row in states] for i, j in limits],
        dtype=np.int64,
    )
    sol, dual, it = simplex(A, caps)
    event = sum(sol.values())
    assert aligned <= event <= U
    cert = dict(
        threshold=str(t),
        common_rank=str(aligned),
        moment_ceiling=str(U),
        maximum=str(event),
        weights=list(map(str, w)),
        marginals=[{str(x): str(p) for x, p in sorted(D.items())} for D in laws],
        demands=[
            dict(mass=str(p), minimum=[str(cuts[i][j] / w[i]) for i, j in enumerate(states[a])])
            for a, p in sorted(sol.items())
        ],
        ceiling_price=str(dual[0]),
        prices=[
            dict(cell=i, cut=str(cuts[i][j] / w[i]), price=str(x))
            for (i, j), x in zip(limits, dual[1:])
            if x
        ],
    )
    from .verify_transport import check

    assert check(cert) == event
    return dict(
        witness=float(aligned),
        moment_bound=float(U),
        maximum=float(event),
        fraction=str(event),
        reduced_support=prod(map(len, cuts)),
        minimal_states=len(states),
        nonzero=len(sol),
        pivots=it,
    ), cert


def run():
    coin = {F(0): F(1, 2), F(1): F(1, 2)}
    assert solve([coin, coin], [F(1, 2)] * 2, F(1, 2))[0]["maximum"] == 1
    assert solve([coin, coin], [F(1, 2)] * 2, F(1))[0]["maximum"] == 0.5
    cells = [q for q in read("tables/cells.csv") if q["frame"] == "primary"]
    tasks = {
        (q["trial_id"], q["workload_task_instance_id"]): int(q["full"])
        for q in read("tables/tasks.csv")
        if q["tier"] == "medium"
        and q["setting"] == "stream"
        and q["eligible"] == "1"
        and q["policy"] == "native"
        and q["full"] in ["0", "1"]
    }
    conflict = set(readjs("config/locked.json")["conflict"])
    result = []
    proof = {}
    for rule in ["paired", "separate"]:
        for day in [False, True]:
            pop = []
            for c in cells:
                slots = c["slots"].split("|")
                cols = [tuple(tasks[t, s] for t in c["trials"].split("|")) for s in slots]
                block = [j for j, k in enumerate(slots) if rule == "paired" and k in conflict]
                tags = c["blocks"].split("|") if day else [0] * 3
                ds, _ = full_law(cols, block, tags)
                z = tuple(map(sum, zip(*cols)))
                pop.append((c, ds, [variance(z, len(slots)), miss(z, len(slots))]))
            for sample in (
                ["all", "omit_leader", "no_post", "omit_leader_no_post"]
                if rule == "paired"
                else ["all"]
            ):
                sub = [
                    v
                    for v in pop
                    if ("omit" not in sample or not v[0]["wid"].endswith("6c4c1d2f"))
                    and ("no_post" not in sample or not int(v[0]["post"]))
                ]
                w = d.cell_weights([c for c, _, _ in sub])
                for j, stat in enumerate(["variance", "shortfall"]):
                    t = sum(b * r[j] for b, (_, _, r) in zip(w, sub))
                    laws = [u[j] for _, u, _ in sub]
                    key = "_".join([rule, "day" if day else "free", sample, stat])
                    row, cert = solve(laws, w, t)
                    cert["cell_order"] = [c["arm"] + " " + c["wid"] for c, _, _ in sub]
                    proof[key] = cert
                    result.append(
                        dict(
                            id=key,
                            rule=rule,
                            day=day,
                            sample=sample,
                            statistic=stat,
                            cells=len(sub),
                            target=float(t),
                            **row,
                        )
                    )
    put("tables/worst_couplings.csv", result)
    save("audit/transport_certificates.json", proof)
    bottleneck(proof["paired_free_all_variance"], cells, conflict)


def bottleneck(c, cells, conflict):
    marg = [{F(x): F(p) for x, p in line.items()} for line in c["marginals"]]
    w = list(map(F, c["weights"]))
    ix = c["cell_order"].index("deepseek v1-medium-10-6c4c1d2f")
    assert w[ix] == F(1, 40)
    hist = Counter()
    for failures in product(range(3), repeat=7):
        totals = [7 - failures.count(j) for j in range(3)]
        hist[variance(totals, 9)] += F(1, 3**7)
    assert hist == marg[ix]
    cols = read("tables/primary_columns.csv")
    pairs = varies = 0
    for a in cells:
        use = [z for z in cols if (z["arm"], z["wid"]) == (a["arm"], a["wid"])]
        if a["arm"] == "deepseek" and a["wid"].endswith("6c4c1d2f"):
            assert Counter(z["binary_ordered"] for z in use) == {"110": 7, "000": 2}
        pair = [z for z in use if z["slot"] in conflict]
        if len(pair) == 2:
            pairs += 1
            assert all(int(x) + int(y) <= 1 for x, y in zip(*(q["binary_ordered"] for q in pair)))
            if all(0 < int(q["ones"]) < 3 for q in pair):
                varies += 1
                assert sum(int(q["ones"]) for q in pair) == 3
    assert (pairs, varies) == (15, 6)
    ceiling = sum(b * max(law) for b, law in zip(w, marg))
    target = F(c["threshold"])
    forbidden = ceiling - w[ix] * (max(hist) - F(19, 243))
    prob = sum(p for x, p in hist.items() if x >= F(31, 243))
    low = sum(
        b * max(x for x in law if sum(q for v, q in law.items() if v >= x) >= prob)
        for b, law in zip(w, marg)
    )
    assert forbidden < target <= low and prob == F(c["maximum"]) == F(5, 243)
    save(
        "tables/bottleneck.json",
        dict(
            cell=c["cell_order"][ix],
            weight=str(w[ix]),
            pair_cells=pairs,
            varying_pairs=varies,
            feasible_product_probability=str(F(1, 3**varies)),
            overall_max=float(ceiling),
            max_if_cell_at_most_19_243=float(forbidden),
            observed=float(target),
            min_on_shared_top_rank=float(low),
            worst_area=str(prob),
            exact_cell_law={str(x): str(p) for x, p in sorted(hist.items())},
        ),
    )


if __name__ == "__main__":
    run()
