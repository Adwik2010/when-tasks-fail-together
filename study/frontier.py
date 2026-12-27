import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, groupby, product
from math import lcm
from pathlib import Path

import numpy as np

MODELS = ("claude-opus-5", "claude-sonnet-5", "gpt-5.6-sol", "gpt-5.6-terra")
FORMS = ("coordinator", "team")
VARIANTS = ("plain", "split")
MECHANISMS = {
    "amiodarone_qt": 22,
    "azathioprine_allopurinol": 20,
    "carbamazepine_fluconazole": 18,
    "clozapine_infection": 25,
    "digoxin_clarithro": 12,
    "gliclazide_fluconazole": 28,
    "insulin_steroids": 14,
    "lithium_dehydration": 10,
    "mtx_trimethoprim": 8,
    "phenytoin_toxicity": 30,
    "theophylline_cipro": 16,
    "warfarin_inr": 6,
}
BOARDS = {f"{m}_{v}": n for m, n in MECHANISMS.items() for v in VARIANTS}
EXTRA = ("gpt-5.6-sol", "clozapine_infection_split")
RETRY = ("claude-opus-5", "gliclazide_fluconazole_split")
SEED, DRAWS = 26100584, 10_000
PIN = "f2e30ae61d603a9d5c11b4602a09dd48137a4ac98878b3cbfc70a4248b63ad3d"
REF_PIN = "aa5bfbdc1796186af943471745e759b88f94c209db173dae48d29620b552b744"
EPOCHS = tuple(range(1, 21))
BLOCKS = {"all": EPOCHS, "first10": EPOCHS[:10], "last10": EPOCHS[10:]}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def archive(folder):
    path, ref = folder / "episodes_of_record.csv.gz", folder / "reference.json"
    check(hashlib.sha256(path.read_bytes()).hexdigest() == PIN, "Episode archive changed")
    check(hashlib.sha256(ref.read_bytes()).hexdigest() == REF_PIN, "Reference changed")
    rows, extras, sources = {}, set(), Counter()
    with gzip.open(path, "rt", encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            m, s, f = (row[k] for k in ("model", "scenario", "formation"))
            if row["set"] != "corpus_of_record" or m == "qwen3.8-max":
                continue
            e, n, k, met, extra = map(
                int, (row[k] for k in ("epoch", "n_contests", "joint", "met", "plan_extra"))
            )
            key = m, s, f, e
            check(key not in rows and row["mitigation"] == "none", key)
            check(n == BOARDS.get(s) and 0 <= k <= met <= n and extra in (0, 1), key)
            check(row["instrument"] == ("hero" if f == FORMS[0] else "standard"), key)
            sources[f, row["source"]] += 1
            if extra:
                extras.add(key)
            rows[key] = {"joint": k, "met": met}
    check(set(rows) == set(product(MODELS, BOARDS, FORMS, EPOCHS)), "Incomplete matched panel")
    check(extras == {(*EXTRA, "team", e) for e in (8, 11, 19)}, "Unexpected plan extras")
    check(
        sources
        == {
            ("coordinator", "original_keep"): 1920,
            ("team", "rerun_replace"): 1568,
            ("team", "standard_replace"): 349,
            ("team", "rerun_completion"): 3,
        },
        sources,
    )
    verified = set()
    for cell in json.loads(ref.read_bytes())["cells"]:
        m, s, f = key = tuple(cell[k] for k in ("model", "scenario", "formation"))
        if cell["instrument"] != "corpus_of_record" or m == "qwen3.8-max":
            continue
        check(key not in verified and cell["mitigation"] == "none", key)
        check(cell["episodes"] == 20 and cell["n"] == BOARDS[s] * 20, key)
        for score in ("joint", "met"):
            check(sum(rows[m, s, f, e][score] for e in EPOCHS) == cell[score], key)
        verified.add(key)
    check(verified == set(product(MODELS, BOARDS, FORMS)), "Bad reference support")
    return rows


def moments(n, counts):
    r = len(counts)
    if n < 1 or r < 2 or not all(isinstance(k, int) and 0 <= k <= n for k in counts):
        raise ValueError("Need at least two valid integer counts")
    d = r * (r - 1) * n * n
    q, u = divmod(sum(counts), n)
    a = F(sum((i - j) ** 2 for i, j in combinations(counts, 2)), d)
    low = F(sum(abs(i - j) for i, j in combinations(counts, 2)), d)
    high = F((n - u) * q * (r - q) + u * (q + 1) * (r - q - 1), d)
    return a, low, high


def endpoints(a, low, high):
    return dict(
        A=a,
        B_min=low,
        B_max=high,
        delta_lo=a - high,
        delta_hi=a - low,
        ratio_lo=a / high if high else None,
        ratio_hi=a / low if low else (F(0) if high else None),
    )


def groups():
    keys = list(product(MODELS, BOARDS))
    yield "all", keys
    for model in MODELS:
        yield "only_" + model, [k for k in keys if k[0] == model]
        yield "omit_" + model, [k for k in keys if k[0] != model]
    for a, b in combinations(MODELS, 2):
        yield f"omit_{a}+{b}", [k for k in keys if k[0] not in (a, b)]
    for v in VARIANTS:
        yield v, [k for k in keys if k[1].endswith("_" + v)]
    for h in MECHANISMS:
        yield "only_" + h, [k for k in keys if k[1].rsplit("_", 1)[0] == h]
        yield "omit_" + h, [k for k in keys if k[1].rsplit("_", 1)[0] != h]
    yield "omit_extra", [k for k in keys if k != EXTRA]
    yield "omit_retry", [k for k in keys if k != RETRY]
    yield "omit_extra_and_retry", [k for k in keys if k not in (EXTRA, RETRY)]


def weights(keys):
    counts = Counter(k[0] for k in keys)
    unit = lcm(*counts.values())
    return np.array([unit // counts[k[0]] for k in keys], dtype=np.int64)


def assemble(rows, score, epochs):
    result = {}
    for m, s in product(MODELS, BOARDS):
        vectors = tuple(tuple(rows[m, s, f, e][score] for e in epochs) for f in FORMS)
        result[m, s] = (vectors, tuple(moments(BOARDS[s], v) for v in vectors))
    return result


def cell_rows(panel, score, block):
    for (m, s), (vectors, moments_by_form) in panel.items():
        n = BOARDS[s]
        for f, k, abc in zip(FORMS, vectors, moments_by_form):
            yield dict(
                score=score,
                block=block,
                model=m,
                scenario=s,
                formation=f,
                n=n,
                R=len(k),
                counts=" ".join(map(str, k)),
                mean=F(sum(k), n * len(k)),
                zeros=k.count(0),
                below_half=sum(2 * y < n for y in k),
                **endpoints(*abc),
            )


def event(misses, w):
    c, t = misses[:, 0], misses[:, 1]
    n = int(w.sum()) * c.shape[1]
    c_miss, t_miss = int(w @ c.sum(1)), int(w @ t.sum(1))
    return dict(
        c_count=int(c.sum()),
        t_count=int(t.sum()),
        both=int((c & t).sum()),
        c_only=int((c & ~t).sum()),
        t_only=int((~c & t).sum()),
        c_rate=F(c_miss, n),
        t_rate=F(t_miss, n),
        gap=F(c_miss - t_miss, n),
    )


def rates(meta, keys, k, n, w):
    r = k.shape[2]
    diff = k[:, 0] - k[:, 1]
    z = dict(
        **meta,
        cells=len(keys),
        sessions=len(keys) * r,
        slots=int(n.sum()) * r,
        c_higher=int((diff > 0).sum()),
        equal=int((diff == 0).sum()),
        t_higher=int((diff < 0).sum()),
    )
    for i, prefix in enumerate(("c_", "t_")):
        z[prefix + "mean"] = sum(
            F(int(weight) * int(total), int(size))
            for weight, total, size in zip(w, k[:, i].sum(1), n.ravel())
        ) / (int(w.sum()) * r)
    z["mean_gap"] = z["c_mean"] - z["t_mean"]
    for label, events in (
        ("zero", k == 0),
        ("half", 2 * k < n),
        ("positive_half", (2 * k < n) & (k > 0)),
    ):
        z.update({label + "_" + name: x for name, x in event(events, w).items()})
    check(z["zero_gap"] + z["positive_half_gap"] == z["half_gap"], "Miss decomposition")
    z["reversal"] = int(z["zero_gap"] > 0 > z["half_gap"])
    return z


def intervals(meta, k, n, w):
    jumps = Counter({F(0): 0, F(1): 0})
    for v, size, weight in zip(k, n.ravel(), w):
        for sign, counts in zip((1, -1), v):
            for count, times in Counter(counts.tolist()).items():
                jumps[F(count, int(size))] += sign * int(weight) * times
    grid = sorted(jumps)
    d, cumulative, spans = int(w.sum()) * k.shape[2], 0, []
    for left, right in zip(grid, grid[1:]):
        cumulative += jumps[left]
        spans.append((left, right, F(cumulative, d)))
    check(cumulative + jumps[F(1)] == 0, "Unbalanced masses")
    for sign, run in groupby(spans, key=lambda x: (x[2] > 0) - (x[2] < 0)):
        parts = list(run)
        left, right = parts[0][0], parts[-1][1]
        yield dict(
            **meta,
            left_open=str(left),
            right_closed=str(right),
            sign=sign,
            min_gap=min(x[2] for x in parts),
            max_gap=max(x[2] for x in parts),
            area=sum((b - a) * v for a, b, v in parts),
        )


def analyze(panel, keys, meta, tables):
    k = np.array([panel[key][0] for key in keys], dtype=np.int64)
    n = np.array([BOARDS[s] for _, s in keys], dtype=np.int64)[:, None, None]
    w = weights(keys)
    z = rates(meta, keys, k, n, w)
    for i, prefix in enumerate(("c_", "t_")):
        components = [
            sum(int(weight) * panel[key][1][i][j] for weight, key in zip(w, keys)) / int(w.sum())
            for j in range(3)
        ]
        z.update({prefix + name: value for name, value in endpoints(*components).items()})
    for metric in ("ratio", "delta"):
        z[metric + "_gap_lo"] = z["c_" + metric + "_lo"] - z["t_" + metric + "_hi"]
        z[metric + "_gap_hi"] = z["c_" + metric + "_hi"] - z["t_" + metric + "_lo"]
        z[metric + "_separated"] = int(z[metric + "_gap_lo"] > 0)
    tables["summary"].append(z)
    spans = list(intervals(meta, k, n, w))
    check(sum(r["area"] for r in spans) == -z["mean_gap"], "Tail area identity")
    tables["intervals"].extend(spans)
    curve = []
    for p in range(101):
        events = k == 0 if p == 0 else 100 * k < p * n
        curve.append(dict(**meta, target_pct=p or "nonzero", **event(events, w)))
    check(curve[0]["gap"] == z["zero_gap"] and curve[50]["gap"] == z["half_gap"], meta)
    tables["thresholds"].extend(curve)
    if meta["group"] == "all" and meta["block"] == "all":
        for i, epoch in enumerate(EPOCHS):
            tables["epochs"].append(
                rates(dict(score=meta["score"], epoch=epoch), keys, k[:, :, i : i + 1], n, w)
            )
    return z, curve


def reweight(meta, multiplicities, by_group):
    summaries, curves = zip(*(by_group["only_" + h] for h in sorted(MECHANISMS)))
    top, grid = by_group["all"]
    result = {}
    for p in ("c_", "t_"):
        for col in ("A", "B_min", "B_max", "mean"):
            result[p + col] = multiplicities @ np.array([float(s[p + col]) for s in summaries]) / 12
        for end, bound in (("lo", "max"), ("hi", "min")):
            b = result[p + "B_" + bound]
            check(np.all(b > 0), "Zero denominator in reweighting")
            result[p + "ratio_" + end] = result[p + "A"] / b
            result[p + "delta_" + end] = result[p + "A"] - b
    for metric in ("delta", "ratio"):
        result[metric + "_gap_lo"] = result["c_" + metric + "_lo"] - result["t_" + metric + "_hi"]
        result[metric + "_gap_hi"] = result["c_" + metric + "_hi"] - result["t_" + metric + "_lo"]
    result["mean_gap"] = result["c_mean"] - result["t_mean"]

    for event_type in ("zero", "half", "positive_half"):
        for label in ("c", "t"):
            key = f"{event_type}_{label}"
            result[key + "_rate"] = (
                multiplicities @ np.array([s[key + "_count"] for s in summaries]) / top["sessions"]
            )
        delta = [s[event_type + "_c_count"] - s[event_type + "_t_count"] for s in summaries]
        result[event_type + "_gap"] = multiplicities @ np.array(delta) / top["sessions"]
    result["reversal"] = (result["zero_gap"] > 0) & (result["half_gap"] < 0)
    for metric in ("ratio", "delta"):
        result[metric + "_separated"] = result[metric + "_gap_lo"] > 0
    result["reversal_and_ratio_separated"] = result["reversal"] & result["ratio_separated"]
    point = dict(top, reversal_and_ratio_separated=top["reversal"] * top["ratio_separated"])

    def describe(name, values, estimate, target=""):
        lo, hi = np.quantile(values.astype(float), [0.025, 0.975], method="linear")
        return dict(
            **meta,
            metric=name,
            target_pct=target,
            estimate=estimate,
            p025=lo,
            p975=hi,
            negative=int((values < 0).sum()),
            ties=int((values == 0).sum()),
            positive=int((values > 0).sum()),
            draws=DRAWS,
            seed=SEED,
        )

    for name, values in result.items():
        yield describe(name, values, point[name])
    change = np.array([[r["c_count"] - r["t_count"] for r in curve] for curve in curves])
    gaps = multiplicities @ change / top["sessions"]
    for j, g in enumerate(grid):
        yield describe("miss_gap", gaps[:, j], g["gap"], g["target_pct"])


def write(folder, name, rows):
    path = folder / ("clinic_frontier_" + name + ".csv")
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for item in rows:
            writer.writerow({k: float(v) if isinstance(v, F) else v for k, v in item.items()})


def build(root, output_root):
    rows = archive(Path(root) / "inputs" / "clinic")
    tables = defaultdict(list)
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(0, 12, size=(DRAWS, 12))
    mult = np.stack([(draws == j).sum(1) for j in range(12)], axis=1)
    for score, (block, epochs) in product(("joint", "met"), BLOCKS.items()):
        panel = assemble(rows, score, epochs)
        tables["cells"].extend(cell_rows(panel, score, block))
        meta = dict(score=score, block=block)
        by_group = {
            label: analyze(panel, keys, dict(**meta, group=label), tables)
            for label, keys in groups()
        }
        tables["reweight"].extend(reweight(meta, mult, by_group))
    folder = Path(output_root) / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in tables.items():
        write(folder, name, data)
    return {name: len(data) for name, data in tables.items()}


def run(root: Path = Path(".")):
    return build(root, root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Exploratory matched clinic comparison. Offline, count-only, fixed systems.\n\nFrom a study root, run python -m study.frontier or call run(Path(".")).\nFor a separate output tree use --output-root PATH. See FRONTIER.md.\n'
    )
    parser.add_argument("root", nargs="?", type=Path, default=Path("."))
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    print(build(args.root, args.output_root or args.root))
