import argparse
import json
from collections import defaultdict
from fractions import Fraction as F

from .files import put, read
from .recovery import compatible, grid


def calculate(rows):
    groups = defaultdict(list)
    arms = []
    weights = defaultdict(F)
    targets = set()
    keys = set()
    for row in rows:
        label = row["arm"]
        ident = row["cell"]
        if label not in arms:
            arms.append(label)
        n, r, t, q = [int(row[k]) for k in ["n", "R", "T", "Q"]]
        z = row.get("zero", "")
        take = z != "" and z is not None
        z = int(z) if take else 0
        wt = F(row["weight"]) if row.get("weight") not in ("", None) else F(1)
        if (
            not ident
            or not label
            or (label, ident) in keys
            or n < 1
            or r < 1
            or not 0 <= z <= r
            or not 0 <= t <= n * (r - z)
            or not 0 <= q <= t * n
            or t * t > r * q
            or (q - t) % 2
            or wt <= 0
        ):
            raise ValueError("Check exact integer moments, positive weights and unique IDs")
        keys.add((label, ident))
        groups[n, r].append((label, ident, t, q, z, take, wt))
        weights[label] += wt
        targets.update(F(k, n) for k in range(1, n + 1))
    if len(arms) != 2:
        raise ValueError("Supply exactly two arms, proposed arm first")
    funcs = defaultdict(dict)
    attain = {}
    for (n, r), cells in groups.items():
        for h, lo, pos, hi in grid(n, r):
            for label, ident, t, q, z, take, wt in cells:
                try:
                    hits, x, y = compatible(n, h, r, t, q, pos if take else lo, hi, z, take)
                except AssertionError:
                    raise ValueError(f"No compatible count history for {label}/{ident}")
                assert min(hits) == sum(i < h for i in x) and max(hits) == sum(i < h for i in y)
                if take:
                    assert x.count(0) == y.count(0) == z
                unit = wt / weights[label] / r
                funcs[label, ident, n][h] = (unit * min(hits), unit * max(hits))
                attain[label, ident, n, h] = (x, y)
    intervals = []
    last = F(0)
    for t in sorted(targets):
        gaps = [F(0), F(0)]
        for (lab, ident, n), tab in funcs.items():
            lo, hi = tab[-(-t.numerator * n // t.denominator)]
            a, b = (-hi, -lo) if lab == arms[0] else (lo, hi)
            gaps[0] += a
            gaps[1] += b
        intervals.append(
            dict(
                left_open=str(last),
                right_inclusive=str(t),
                min_advantage=str(gaps[0]),
                max_advantage=str(gaps[1]),
            )
        )
        last = t
    k = min(range(len(intervals)), key=lambda i: F(intervals[i]["min_advantage"]))
    worst = intervals[k]
    t = F(worst["right_inclusive"])
    result = dict(
        left=arms[0],
        right=arms[1],
        cells=len(rows),
        worst=worst,
        advantage=float(F(worst["min_advantage"])),
        witness=[
            dict(
                arm=lab,
                cell=ident,
                n=n,
                counts=attain[lab, ident, n, -(-t.numerator * n // t.denominator)][
                    int(lab == arms[0])
                ],
            )
            for lab, ident, n in funcs
        ],
        intervals=intervals,
    )
    return result


def example():
    return [
        dict(arm=a, cell=r["model"] + "/" + r["scenario"], n=r["n"], R=r["R"], T=r["T"], Q=r["Q"])
        for a in ["s3", "coordinator"]
        for r in read("tables/arm_cells.csv")
        if r["cohort"] == "mitigations_e1_10" and r["arm"] == a
    ]


def run():
    rows = example()
    put("tables/compare_example.csv", rows)
    result = calculate(rows)
    assert result["worst"]["min_advantage"] == "1/40"
    from .files import save

    save("tables/compare_example.json", result)
    reference = [
        r
        for r in read("tables/arm_comparisons.csv")
        if r["cohort"] == "mitigations_e1_10"
        and r["model"] == r["variant"] == "both"
        and r["arm"] == "s3"
        and r["reference"] == "coordinator"
    ]
    assert len(reference) == 132
    for a, b in zip(result["intervals"], reference, strict=True):
        assert a["right_inclusive"] == b["right_closed"]
        assert F(a["min_advantage"]) == -F(b["moments_hi"]) / 480
        assert F(a["max_advantage"]) == -F(b["moments_lo"]) / 480


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--example", action="store_true")
    g.add_argument("--csv")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    result = calculate(example() if args.example else read(args.csv))
    if not args.full:
        result.pop("intervals")
        result.pop("witness")
    print(json.dumps(result, indent=2))
