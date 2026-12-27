import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

MODELS = ("claude-opus-5", "claude-sonnet-5")
CORE, MIT, SIL = "corpus_of_record", "mitigations_e1_10", "silent_e1_5"
ARMS = ("coordinator", "team", "s1", "s2", "s3")
COHORTS = ((MIT, 10, ARMS), (SIL, 5, ("coordinator", "team", "silent")))
VARIANT = {"plain": "assembled", "split": "scattered"}
SCHEMAS = ("mean", "moments", "with_zero")
ANCHORS = {"zero": F(1, 30), "half": F(1, 2), "p80": F(4, 5), "p100": F(1)}
DIGESTS = {
    "episodes_of_record.csv.gz": "f2e30ae61d603a9d5c11b4602a09dd48137a4ac98878b3cbfc70a4248b63ad3d",
    "reference.json": "aa5bfbdc1796186af943471745e759b88f94c209db173dae48d29620b552b744",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def joined(items):
    return " ".join(map(str, items))


def arm_name(row):
    if row["mitigation"] != "none":
        require(row["formation"] == "team", "mitigation formation")
        return row["mitigation"]
    return "silent" if row["formation"] == "team_silent" else row["formation"]


def verify_reference(ref, cohort, arms, R, data):
    def rows(kind):
        for x in ref[kind]:
            if x["instrument"] == cohort and x["model"] in MODELS:
                yield x

    def check(row, vals):
        require(
            (row["episodes"], row["n"], row["joint"], row["met"])
            == (len(vals), *(sum(x[f] for x in vals) for f in ("n_contests", "joint", "met"))),
            "reference count mismatch",
        )

    checked_cells, checked_pools = set(), set()
    for x in rows("cells"):
        key = arm_name(x), x["model"], x["scenario"]
        vals = data[key]
        require(key not in checked_cells and x["epochs"] == f"1-{R}", "reference support")
        require(
            Counter(v["instrument"] for v in vals) == x["sim_instruments"], "reference instrument"
        )
        check(x, vals)
        checked_cells.add(key)
    expected = {k for k in data if cohort == MIT or k[0] == "silent"}
    require(checked_cells == expected, "reference cell mismatch")
    for x in rows("pooled"):
        a, m, v = arm_name(x), x["model"], x["condition"]
        blocks = [
            data[k]
            for k in sorted(expected)
            if k[:2] == (a, m) and v in ("both", VARIANT[k[2].rsplit("_", 1)[1]])
        ]
        require((a, m, v) not in checked_pools and len(blocks) == x["n_scenarios"], "pool support")
        vals = [r for block in blocks for r in block]
        check(x, vals)
        for field in ("joint", "met"):
            pct = 100 * sum(F(r[field], r["n_contests"]) for r in vals) / len(vals)
            require(abs(pct - F(str(x[field + "_pct"]))) <= F(1, 200), "pooled percentage")
            label = " | ".join((cohort, m, x["formation"], x["mitigation"], v))
            if field == "joint" and label in ref["anchors"]:
                require(abs(pct - F(str(ref["anchors"][label]))) <= F(1, 20), "printed anchor")
        checked_pools.add((a, m, v))
    expected_arms = arms if cohort == MIT else ("silent",)
    require(
        checked_pools == set(product(expected_arms, MODELS, ("assembled", "scattered", "both"))),
        "reference pools incomplete",
    )


def matched(raw, ref, cohort, R, arms):
    data, dimensions = defaultdict(list), {}
    for x in raw:
        if x["model"] not in MODELS:
            continue
        if x["set"] != cohort and not (x["set"] == CORE and x["epoch"] <= R):
            continue
        a, s, n = arm_name(x), x["scenario"], x["n_contests"]
        expected_set = CORE if a in ("team", "coordinator") else cohort
        require(a in arms and x["set"] == expected_set, "unexpected arm")
        require(n > 0 and dimensions.setdefault(s, n) == n, "unstable denominator")
        require(0 <= x["joint"] <= x["met"] <= n and x["plan_extra"] in (0, 1), "count support")
        require(x["instrument"] == ("hero" if a == "coordinator" else "standard"), "instrument")
        sources = {
            "coordinator": ("original_keep",),
            "team": ("standard_replace", "rerun_replace"),
            "silent": ("all24_e5",),
        }.get(a, ("all24",))
        require(x["source"] in sources, "unexpected source")
        data[a, x["model"], s].append(x)
    mechanisms = {s.rsplit("_", 1)[0] for s in dimensions}
    require(
        len(mechanisms) == 12
        and set(dimensions) == {f"{m}_{v}" for m in mechanisms for v in VARIANT},
        "board pairing",
    )
    require(
        all(dimensions[m + "_plain"] == dimensions[m + "_split"] for m in mechanisms), "pair size"
    )
    require(max(dimensions.values()) == 30, "nonzero anchor")
    require(set(data) == set(product(arms, MODELS, dimensions)), "unmatched boards")
    for vals in data.values():
        vals.sort(key=lambda x: x["epoch"])
        require([x["epoch"] for x in vals] == list(range(1, R + 1)), "epoch coverage")
    verify_reference(ref, cohort, arms, R, data)
    return dict(data)


def read(root):
    folder = root / "inputs" / "clinic"
    for name, expected in DIGESTS.items():
        require(sha256((folder / name).read_bytes()).hexdigest() == expected, name + " changed")
    ref = json.loads((folder / "reference.json").read_text(encoding="utf8"))
    require(ref["metric"].startswith("joint_success_upper"), "score definition")
    with gzip.open(folder / "episodes_of_record.csv.gz", "rt", encoding="utf8", newline="") as f:
        raw = list(csv.DictReader(f))
    require(Counter(x["set"] for x in raw) == {CORE: 4388, MIT: 1440, SIL: 600}, "archive support")
    for x in raw:
        for k in ("n_contests", "joint", "met", "epoch", "plan_extra"):
            x[k] = int(x[k])
    return raw, ref


def variance(n, k):
    r = len(k)
    t = sum(k)
    q, u = divmod(t, n)
    d = r * (r - 1) * n * n
    A = F(r * sum(y * y for y in k) - t * t, d)
    lo = F(sum(abs(x - y) for x, y in combinations(k, 2)), d)
    hi = F((n - u) * q * (r - q) + u * (q + 1) * (r - q - 1), d)
    require(0 <= lo <= hi and A >= 0, "variance components")
    return A, lo, hi


def components(A, lo, hi):
    return dict(
        A=A,
        B_lo=lo,
        B_hi=hi,
        delta_lo=A - hi,
        delta_hi=A - lo,
        ratio_lo=A / hi if hi else None,
        ratio_hi=A / lo if lo else (F(0) if hi else None),
    )


def encode_parts(r, vals, ceiling=None):
    table = [{0: 1}]
    for j in range(1, r + 1):
        level = {}
        for value in vals:
            step = value**2 if ceiling is None else ceiling**2 - value**2
            for t, bits in table[-1].items():
                level[t + value] = level.get(t + value, 0) | (bits << step)
        table.append(level)
    return table


def recover(table, count, total, square, vals, ceiling=None):
    out = []
    for j in range(count, 0, -1):
        for v in vals:
            step = v * v if ceiling is None else ceiling * ceiling - v * v
            if square >= step and (table[j - 1].get(total - v, 0) >> (square - step)) & 1:
                total -= v
                square -= step
                out.append(v)
                break
        else:
            raise ValueError("no witness")
    require(total == square == 0, "witness remainder")
    return out


def attainable(n, r, h, t, q, z, low, high, schema, witnesses=True):
    fixed = schema == "with_zero"
    z = z if fixed else 0
    hits = {}
    for d in range(z, r + 1):
        j = r - d
        i = d - z
        if schema == "mean":
            if j * h <= t <= j * n + i * (h - 1):
                hits[d] = None
            continue
        offset = j * n * n - q
        for a, bits in low[i].items():
            rev = high[j].get(t - a, 0)
            if rev:
                overlap = bits & (rev >> offset if offset >= 0 else rev << (-offset))
                if overlap:
                    hits[d] = a, (overlap & -overlap).bit_length() - 1
                    break
    require(hits, "empty identified set")

    def witness(d):
        if schema == "mean":
            k = [0] * d + [h] * (r - d)
            rem = t - sum(k)
            for i in range(r):
                take = min(rem, (h - 1 if i < d else n) - k[i])
                k[i] += take
                rem -= take
        else:
            a, b = hits[d]
            k = [0] * z + recover(low, d - z, a, b, range(int(fixed), h))
            k += recover(high, r - d, t - a, (r - d) * n * n - q + b, range(h, n + 1), n)
            require(
                sum(v * v for v in k) == q and (not fixed or k.count(0) == z), "witness moments"
            )
        require(len(k) == r and sum(k) == t and sum(v < h for v in k) == d, "witness count")
        return joined(sorted(k))

    return (
        tuple(hits),
        witness(min(hits)) if witnesses else "",
        witness(max(hits)) if witnesses else "",
    )


def describe(cohort, data, R, tables):
    cells, curves, lookup = {}, defaultdict(dict), defaultdict(list)
    for key in sorted(data):
        a, model, s = key
        rows = data[key]
        n = rows[0]["n_contests"]
        k = [x["joint"] for x in rows]
        t, q = sum(k), sum(v * v for v in k)
        mechanism, variant = s.rsplit("_", 1)
        meta = dict(
            cohort=cohort, arm=a, model=model, scenario=s, mechanism=mechanism, variant=variant
        )
        info = dict(
            **meta,
            n=n,
            R=R,
            T=t,
            Q=q,
            counts=joined(k),
            mean=F(t, n * R),
            zero=k.count(0),
            half=sum(2 * v < n for v in k),
            p80=sum(5 * v < 4 * n for v in k),
            p100=sum(v < n for v in k),
            **components(*variance(n, k)),
        )
        for f in ("set", "formation", "mitigation", "instrument"):
            info[f] = rows[0][f]
        info["sources_by_epoch"] = joined(x["source"] for x in rows)
        info["extra_epochs"] = joined(x["epoch"] for x in rows if x["plan_extra"])
        info["plan_extra"] = sum(x["plan_extra"] for x in rows)
        cells[key] = info
        tables["cells"].append(info)
        lookup[n].append((key, k, meta, t, q))
    for n, group in sorted(lookup.items()):
        for h in range(1, n + 1):
            high = encode_parts(R, range(h, n + 1), n)
            low = encode_parts(R, range(h))
            positive = encode_parts(R, range(1, h))
            for key, k, meta, t, q in group:
                obs = sum(v < h for v in k)
                row = dict(**meta, n=n, R=R, h=h, T=t, Q=q, zero=k.count(0), recorded=obs)
                bounds = {}
                for schema in SCHEMAS:
                    hits, wl, wh = attainable(
                        n,
                        R,
                        h,
                        t,
                        q,
                        k.count(0),
                        positive if schema == "with_zero" else low,
                        high,
                        schema,
                    )
                    require(obs in hits, "recorded miss outside identified set")
                    row.update(
                        {
                            schema + "_possible": joined(hits),
                            schema + "_witness_lo": wl,
                            schema + "_witness_hi": wh,
                        }
                    )
                    bounds[schema] = hits
                require(
                    set(bounds["with_zero"]) <= set(bounds["moments"]) <= set(bounds["mean"]),
                    "schema nesting",
                )
                curves[key][h] = (obs, bounds)
                tables["witness"].append(row)
    return cells, curves


def add_hits(groups):
    bits = 1
    for hits in groups:
        total = 0
        for h in hits:
            total |= bits << h
        bits = total
    return [i for i in range(bits.bit_length()) if bits >> i & 1]


def direction(low, high):
    if high < 0:
        return "fewer"
    if low > 0:
        return "more"
    if low == high == 0:
        return "equal"
    if high == 0:
        return "fewer_or_equal"
    if low == 0:
        return "more_or_equal"
    return "either"


def cutoff(t, n):
    return -(-t.numerator * n // t.denominator)


def summarize(meta, cells, curves, grid, tables):
    c = list(cells.values())
    L, R = len(c), c[0]["R"]
    means = {f: sum(r[f] for r in c) / L for f in ("mean", "A", "B_lo", "B_hi")}
    summary = dict(
        **meta,
        cells=L,
        mornings=R * L,
        slots=R * sum(r["n"] for r in c),
        joint=sum(r["T"] for r in c),
        plan_extra=sum(r["plan_extra"] for r in c),
        mean=means["mean"],
        **components(means["A"], means["B_lo"], means["B_hi"]),
    )
    floors = {}
    for left, t in zip(grid, grid[1:]):
        block = [curves[key][cutoff(t, cell["n"])] for key, cell in cells.items()]
        rec = sum(obs for obs, _ in block)
        row = dict(**meta, left_open=str(left), right_closed=str(t), mornings=L * R, recorded=rec)
        label = next((label for label, anchor in ANCHORS.items() if t == anchor), None)
        if label:
            require(rec == sum(x[label] for x in c), "anchor mismatch")
            summary[label] = rec
            summary[label + "_rate"] = F(rec, R * L)
        for schema in SCHEMAS:
            opts = [bounds[schema] for _, bounds in block]
            lo, hi = sum(o[0] for o in opts), sum(o[-1] for o in opts)
            row[schema + "_lo"], row[schema + "_hi"] = lo, hi
            if label:
                exact = add_hits(opts)
                require(
                    exact[0] == lo and exact[-1] == hi and rec in exact, "convolution endpoints"
                )
                summary[label + "_" + schema + "_lo"] = lo
                summary[label + "_" + schema + "_hi"] = hi
                tables["attainable"].append(
                    dict(
                        **meta,
                        target=label,
                        schema=schema,
                        mornings=L * R,
                        recorded=rec,
                        lo=lo,
                        hi=hi,
                        attainable=joined(exact),
                        identified_cells=sum(len(v) == 1 for v in opts),
                    )
                )
        floors[t] = row
        tables["floors"].append(row)
    require(
        sum((t - left) * floors[t]["recorded"] for left, t in zip(grid, grid[1:]))
        == (1 - summary["mean"]) * R * L,
        "integrated shortfall",
    )
    tables["summary"].append(summary)
    return summary, floors


def compare(meta, a, b, matched_counts, summaries, floors, grid, tables):
    sa, sb = summaries[a], summaries[b]
    dm = sa["mean"] - sb["mean"]
    base = dict(**meta, arm=a, reference=b)
    result = dict(
        **base,
        mornings=sa["mornings"],
        mean_diff=dm,
        A_diff=sa["A"] - sb["A"],
        ratio_diff_lo=sa["ratio_lo"] - sb["ratio_hi"],
        ratio_diff_hi=sa["ratio_hi"] - sb["ratio_lo"],
    )
    blocks = defaultdict(list)
    for left, t in zip(grid, grid[1:]):
        x, y = floors[a][t], floors[b][t]
        gap = x["recorded"] - y["recorded"]
        row = dict(
            **base,
            left_open=str(left),
            right_closed=str(t),
            arm_misses=x["recorded"],
            reference_misses=y["recorded"],
            gap=gap,
            mean_diff=dm,
            higher_mean_more_misses=int(dm * gap > 0),
        )
        for schema in ("recorded", *SCHEMAS):
            lo, hi = (
                (gap, gap)
                if schema == "recorded"
                else (x[schema + "_lo"] - y[schema + "_hi"], x[schema + "_hi"] - y[schema + "_lo"])
            )
            require(lo <= gap <= hi, "paired bounds")
            label = direction(lo, hi)
            row[schema + "_ordering"] = label
            if schema != "recorded":
                row[schema + "_lo"], row[schema + "_hi"] = lo, hi
            runs = blocks[schema]
            if runs and runs[-1]["ordering"] == label:
                runs[-1]["right_closed"] = str(t)
            else:
                runs.append(
                    dict(
                        **base,
                        schema=schema,
                        left_open=str(left),
                        right_closed=str(t),
                        ordering=label,
                        mean_diff=dm,
                        recorded_reversal=int(dm * gap > 0) if schema == "recorded" else None,
                    )
                )
        tables["comparisons"].append(row)
        for anchor, f in ANCHORS.items():
            if f != t:
                continue
            ra, rb = matched_counts[a], matched_counts[b]
            both = sum(u < f and v < f for u, v in zip(ra, rb, strict=True))
            one, other = x["recorded"] - both, y["recorded"] - both
            neither = len(ra) - both - one - other
            require(min(both, one, other, neither) >= 0, "pair support")
            result[anchor + "_gap"] = gap
            result[anchor + "_reversal"] = int(dm * gap > 0)
            result[anchor + "_both"] = both
            result[anchor + "_arm_only"] = one
            result[anchor + "_reference_only"] = other
            result[anchor + "_neither"] = neither
            for schema in SCHEMAS:
                for suffix in ("lo", "hi"):
                    result[f"{anchor}_{schema}_{suffix}"] = row[f"{schema}_{suffix}"]
    for runs in blocks.values():
        tables["intervals"].extend(runs)
    tables["pairs"].append(result)


def build(root):
    raw, ref = read(root)
    tables = defaultdict(list)
    for cohort, R, arms in COHORTS:
        data = matched(raw, ref, cohort, R, arms)
        sources = Counter(
            (key[0], key[1], x["set"], x["instrument"], x["source"], x["plan_extra"])
            for key, vals in data.items()
            for x in vals
        )
        for (a, m, source_set, instrument, source, extra), count in sorted(sources.items()):
            tables["sources"].append(
                dict(
                    cohort=cohort,
                    arm=a,
                    model=m,
                    source_set=source_set,
                    instrument=instrument,
                    source=source,
                    plan_extra=extra,
                    mornings=count,
                )
            )
        cells, curves = describe(cohort, data, R, tables)
        sizes = set(c["n"] for c in cells.values())
        grid = sorted({F(h, n) for n in sizes for h in range(n + 1)})
        require(len(grid) == 133 and set(ANCHORS.values()) <= set(grid), "target support")
        for model, variant in product(("both", *MODELS), ("both", *VARIANT)):
            meta = dict(cohort=cohort, model=model, variant=variant)
            summaries, floors, aligned = {}, {}, {}
            for a in arms:
                group = {
                    k: c
                    for k, c in cells.items()
                    if k[0] == a and model in ("both", k[1]) and variant in ("both", c["variant"])
                }
                aligned[a] = [
                    F(x["joint"], x["n_contests"]) for k in sorted(group) for x in data[k]
                ]
                summaries[a], floors[a] = summarize(
                    dict(**meta, arm=a), group, curves, grid, tables
                )
            for reference, a in combinations(arms, 2):
                compare(meta, a, reference, aligned, summaries, floors, grid, tables)
    return tables


def write(tables, out):
    dest = out / "tables"
    dest.mkdir(exist_ok=True, parents=True)
    for label, rows in tables.items():
        with (dest / ("arm_" + label + ".csv")).open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: float(v) if isinstance(v, F) else v for k, v in row.items()})
    print("Historical arm audit", {k: len(v) for k, v in tables.items()})


def run(root: Path):
    write(build(root), root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Historical team-arm audit. Read the frozen aggregate archive, never the simulator."
    )
    parser.add_argument("root", type=Path, nargs="?", default=Path("."))
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    write(build(args.root), args.output_root or args.root)
