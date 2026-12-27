import argparse
import csv
import json
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations_with_replacement, permutations, product
from math import isqrt, prod
from pathlib import Path


def _bits(matrix):
    cols = tuple(tuple(x) for x in matrix)
    if not cols or any(len(x) != 3 or any(b not in (0, 1, "0", "1") for b in x) for x in cols):
        raise ValueError("Expected at least one binary column of length three")
    return tuple(tuple(map(int, x)) for x in cols)


def _totals(cols):
    return tuple(map(sum, zip(*cols)))


def attainable(columns, block=(), claims=None):
    cols = _bits(columns)
    tags = _bits(claims) if claims is not None else ((0, 0, 0),) * len(cols)
    block = tuple(block)
    if (
        len(tags) != len(cols)
        or len(set(block)) != len(block)
        or any(type(j) is not int or not 0 <= j < len(cols) for j in block)
    ):
        raise ValueError("Check claim dimensions and distinct zero-based block indices")
    groups = ([block] if block else []) + [(j,) for j in range(len(cols)) if j not in block]

    states = {(0, 0, 0): (0, cols)}
    for group in groups:
        options = {}
        for p in permutations(range(3)):
            moved = tuple(tuple(cols[j][t] for t in p) for j in group)

            if any(
                sum((u - v) * b for u, v, b in zip(x, cols[j], tags[j]))
                for j, x in zip(group, moved)
            ):
                continue
            options[moved] = _totals(moved)
        more = {}
        for k, (cost, prior) in states.items():
            for moved, added in options.items():
                key = tuple(x + y for x, y in zip(k, added))
                value = list(prior)
                for j, x in zip(group, moved):
                    value[j] = x
                changed = sum(cols[j] != x for j, x in zip(group, moved))
                candidate = (cost + changed, tuple(value))
                if key not in more or candidate < more[key]:
                    more[key] = candidate
        states = more
    return {k: v for k, (_, v) in states.items()}


def variance(k, n):
    if len(k) != 3 or n < 1 or not all(0 <= x <= n for x in k):
        raise ValueError("Expected three counts in [0,n] and n > 0")
    return F(3 * sum(x * x for x in k) - sum(k) ** 2, 6 * n * n)


def miss(k, n, numerator=1, denominator=2):
    if not 0 <= numerator <= denominator or denominator <= 0 or n < 1 or len(k) != 3:
        raise ValueError("Expected three rows, n > 0 and a floor in [0,1]")
    return F(sum(denominator * x < numerator * n for x in k), 3)


def reconstruct(total, A, minimum, n):
    if any(type(x) is not int for x in (total, minimum, n)) or n < 1:
        raise ValueError("Use integer counts and positive n")
    rest = total - minimum
    squares = 2 * n * n * F(A) + F(total * total, 3)
    gap2 = 2 * (squares - minimum**2) - rest**2
    if gap2.denominator != 1 or gap2 < 0:
        raise ValueError("Incompatible summary")
    gap = isqrt(gap2.numerator)
    y, z = (rest - gap) // 2, (rest + gap) // 2
    if gap * gap != gap2 or y + z != rest or not 0 <= minimum <= y <= z <= n:
        raise ValueError("Incompatible summary")
    return minimum, y, z


def sharp_bounds(columns, block=(), claims=None):
    cols = _bits(columns)
    n = len(cols)
    states = attainable(cols, block, claims)
    observed = _totals(cols)
    assert observed in states
    triples = sorted({tuple(sorted(k)) for k in states})
    values = {k: (variance(k, n), miss(k, n), miss(k, n, 3, 5)) for k in triples}
    obs = values[tuple(sorted(observed))]
    same = tuple(k for k in triples if values[k][0] == obs[0])
    out = dict(
        ordered_triples=len(states),
        sorted_triples=len(triples),
        sorted_same_A=len(same),
        ambiguous_same_A=int(len(same) > 1),
    )
    examples = {}
    for name, idx, support in [
        ("A", 0, triples),
        ("half", 1, triples),
        ("sixty", 2, triples),
        ("half_same_A", 1, same),
        ("sixty_same_A", 2, same),
    ]:
        lo = min(values[k][idx] for k in support)
        hi = max(values[k][idx] for k in support)
        out.update(
            {
                name + "_obs": obs[idx],
                name + "_lo": lo,
                name + "_hi": hi,
                name + "_varying": int(lo != hi),
            }
        )
        if idx == 1:
            for suffix, limit in [("_lo", lo), ("_hi", hi)]:
                choices = {k for k in support if values[k][idx] == limit}
                options = (y for k, y in states.items() if tuple(sorted(k)) in choices)
                examples[name + suffix] = min(
                    options, key=lambda y: (sum(a != b for a, b in zip(cols, y)), _totals(y), y)
                )
    for k in triples:
        assert sum(k) == sum(observed)
        assert reconstruct(sum(k), values[k][0], k[0], n) == k
    return out, same, examples


def _brute(cols, block, claims):
    def patterns(y):
        return sorted(zip(*(y[j] for j in block)))

    def pairs(y):
        return [sorted(zip(x, t)) for x, t in zip(y, claims)] if claims else []

    return {
        _totals(y)
        for y in product(*(set(permutations(x)) for x in cols))
        if patterns(y) == patterns(cols) and pairs(y) == pairs(cols)
    }


def self_test():
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    assert miss((3, 4, 5), 8) == miss((2, 3, 5), 5, 3, 5) == F(1, 3)
    fixed, _, _ = sharp_bounds(["111", "000"])
    assert fixed["A_hi"] == fixed["half_hi"] == 0 and fixed["sixty_lo"] == 1
    assert sharp_bounds(["110", "001"], block=(0, 1))[0]["A_hi"] == 0
    assert sharp_bounds(["110", "001"])[0]["A_hi"] == F(1, 4)
    assert sharp_bounds(["110", "001"], claims=["110", "001"])[0]["A_hi"] == 0
    for n in range(1, 21):
        for k in combinations_with_replacement(range(n + 1), 3):
            assert reconstruct(sum(k), variance(k, n), k[0], n) == k
    for bad in [
        lambda: attainable(["101", "1"]),
        lambda: attainable(["012"]),
        lambda: attainable(["101"], block=(0, 0)),
        lambda: reconstruct(4, 0, 0, 5),
    ]:
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("Bad input accepted")
    for pair in product(product((0, 1), repeat=3), repeat=2):
        cols = pair + ((1, 1, 0),)
        for block in [(), (0, 1)]:
            for tags in [None, _bits(["101", "011", "110"])]:
                assert set(attainable(cols, block, tags)) == _brute(cols, block, tags)

    a, b = (3, 6, 6), (4, 4, 7)
    assert variance(a, 9) == variance(b, 9) == F(1, 27)
    assert miss(a, 9) == F(1, 3) and miss(b, 9) == F(2, 3)


def _csv(path):
    with path.open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({key: float(v) if isinstance(v, F) else v for key, v in r.items()})


def _aggregate(rows):
    for arm in ["all"] + sorted({r["arm"] for r in rows}):
        part = [r for r in rows if arm in ("all", r["arm"])]
        sizes = Counter(r["arm"] for r in part)
        weights = [F(1, len(sizes) * sizes[r["arm"]]) for r in part]
        assert sum(weights) == 1
        if arm == "all":
            assert all(abs(r["weight"] - float(w)) < 1e-12 for r, w in zip(part, weights))
        result = dict(
            frame=part[0]["frame"],
            scoring=part[0]["scoring"],
            scheme=part[0]["scheme"],
            arm=arm,
            cells=len(part),
            joint_same_A=prod(r["sorted_same_A"] for r in part),
        )
        for key in part[0]:
            if key.endswith(("_obs", "_lo", "_hi")):
                result[key] = sum(w * r[key] for w, r in zip(weights, part))
            elif key.endswith("_varying") or key in (
                "ordered_triples",
                "sorted_triples",
                "sorted_same_A",
                "ambiguous_same_A",
            ):
                result[key] = sum(r[key] for r in part)
        yield result


def _strings(cols):
    return ["".join(map(str, x)) for x in cols]


def _witnesses(c, scheme, cols, block, claims, bounds, examples):
    rows = {}
    for name, y in examples.items():
        assert len(cols) == len(y)
        assert list(map(sum, cols)) == list(map(sum, y))
        assert sorted(zip(*(cols[j] for j in block))) == sorted(zip(*(y[j] for j in block)))
        if claims is not None:
            for x, z, t in zip(cols, y, claims):
                assert sorted(zip(x, t)) == sorted(zip(z, t))
        k = _totals(y)
        A = variance(k, len(cols))
        if "same_A" in name:
            assert A == bounds["A_obs"]
        assert miss(k, len(cols)) == bounds[name]
        rows[name] = dict(
            binary_ordered=_strings(y),
            totals=k,
            A=str(A),
            half=str(miss(k, len(cols))),
            sixty=str(miss(k, len(cols), 3, 5)),
        )
    return dict(
        status="hypothetical allocations, never measured as such",
        arm=c["arm"],
        wid=c["wid"],
        scheme=scheme,
        slots=c["slots"].split("|"),
        block=block,
        claim_strata=_strings(claims) if claims is not None else None,
        hypothetical=rows,
    )


def run(input_dir=".", output_dir=None):
    self_test()
    src = Path(input_dir)
    dest = Path(output_dir) if output_dir is not None else src
    config = json.loads((src / "config/locked.json").read_bytes())
    frames = {"primary", "heavy_strict", "heavy_strict_family"}
    frames.update(
        f"policy_{tier}_{p}_nominal" for tier, ps in config["policies"].items() for p in ps
    )
    cells = [r for r in _csv(src / "tables/cells.csv") if r["frame"] in frames]
    assert {c["frame"] for c in cells} == frames
    assert len({(c["frame"], c["arm"], c["wid"]) for c in cells}) == len(cells)
    ids = {t for c in cells for t in c["trials"].split("|")}
    lookup = {}
    for x in _csv(src / "tables/tasks.csv"):
        if x["trial_id"] in ids:
            key = (x["trial_id"], x["logical_task_id"])
            assert key not in lookup
            lookup[key] = x
    primary = list(_csv(src / "tables/primary_columns.csv"))
    margins = {(x["arm"], x["wid"], x["slot"]): x for x in primary}
    assert len(primary) == len(margins)
    groups = defaultdict(list)
    witnesses = []
    for c in cells:
        frame, metric = c["frame"], c["metric"]
        main = frame == "primary"
        nominal = frame.startswith("policy_")
        assert c["binary"] == "True" and c["R"] == "3"
        assert (nominal and metric == "nominal" and c["arm"] == "glm") or (
            not nominal and metric == "official_reward" and c["policy"] == "native"
        )
        ids, slots = c["trials"].split("|"), c["slots"].split("|")
        assert len(set(ids)) == len(ids) == 3 and len(set(slots)) == len(slots) == int(c["n"])
        records = [[lookup[t, s] for t in ids] for s in slots]
        assert all(
            x["eligible"] == "1"
            and x["arm"] == c["arm"]
            and x["workload_id"] == c["wid"]
            and x["policy"] == c["policy"]
            and 0 <= float(x[metric]) <= 1
            for record in records
            for x in record
        )
        cols = tuple(tuple(int(float(x[metric]) == 1) for x in record) for record in records)
        schemes = [("margins", (), None)]
        if main:
            assert c["tier"] == "medium"
            for s, record, bits in zip(slots, records, cols):
                x = margins.pop((c["arm"], c["wid"], s))
                assert x["repeats"] == "3" and int(x["ones"]) == sum(bits)
                assert x["binary_ordered"] == _strings([bits])[0]
                assert all(t["instruction_sha256"] == x["instruction_sha256"] for t in record)
            block = tuple(i for i, s in enumerate(slots) if s in config["conflict"])
            tags = tuple(tuple(int(x["claimed"]) for x in record) for record in records)
            schemes += [("conflict", block, None), ("conflict_claims", block, tags)]
        for scheme, block, tags in schemes:
            result, same, examples = sharp_bounds(cols, block, tags)
            assert abs(float(result["A_obs"]) - float(c["V_obs"])) < 1e-12
            assert abs(float(result["half_obs"]) - float(c["tail"])) < 1e-12
            assert abs(sum(map(sum, cols)) / (3 * len(cols)) - float(c["mean"])) < 1e-12
            k = _totals(cols)
            assert reconstruct(sum(k), result["A_obs"], min(k), len(cols)) == tuple(sorted(k))
            row = dict(
                frame=frame,
                scoring="nominal reconstruction" if nominal else "strict",
                scheme=scheme,
                arm=c["arm"],
                wid=c["wid"],
                n=len(cols),
                weight=float(c["weight"]),
                observed_counts=json.dumps(k),
                A_fraction=str(result["A_obs"]),
                sorted_counts_same_A=json.dumps(same),
                **result,
            )
            groups[frame, scheme].append(row)
            if main:
                assert set(attainable(cols, block, tags)) == _brute(cols, block, tags)
                witnesses.append(_witnesses(c, scheme, cols, block, tags, result, examples))
    assert not margins
    summaries = [s for rows in groups.values() for s in _aggregate(rows)]
    _write(dest / "tables/alignment_bounds.csv", summaries)
    _write(
        dest / "tables/alignment_bounds_cells.csv", [r for rows in groups.values() for r in rows]
    )
    path = dest / "audit/alignment_witnesses.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"".join((json.dumps(w, separators=(",", ":")) + "\n").encode() for w in witnesses)
    )
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Post-lock finite alignment audit. Python standard library only, R = 3.\n\nPublic helpers take columns in slot order. Each is a binary string like '101'\nor a sequence of three bits in repeat order. No randomization or fitted model.\n"
    )
    parser.add_argument("--input-dir", default=".")
    parser.add_argument("--output-dir")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("Alignment fixtures passed")
    else:
        for row in run(args.input_dir, args.output_dir):
            if row["arm"] == "all":
                print(
                    row["frame"],
                    row["scheme"],
                    row["cells"],
                    "cells, half bounds",
                    row["half_lo"],
                    row["half_hi"],
                    "with A",
                    row["half_same_A_lo"],
                    row["half_same_A_hi"],
                )
