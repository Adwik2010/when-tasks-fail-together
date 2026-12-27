import argparse
import gzip
import json
from collections import Counter, defaultdict
from datetime import datetime
from math import fsum, isclose
from pathlib import Path

from . import prediction as p

NEW = ("block", "smooth_product", "smooth_session", "smooth_pool")
PAIRS = (
    ("block", "product"),
    ("session", "block"),
    ("smooth_session", "smooth_product"),
    ("smooth_pool", "smooth_product"),
    ("smooth_pool", "smooth_session"),
) + tuple(("smooth_" + x, x) for x in p.MODELS)
FIELDS = (
    ["p_miss_" + x for x in NEW]
    + [f"{s}_{x}" for s in p.SCORES for x in NEW]
    + [f"{s}_{x}_minus_{y}" for s in p.SCORES for x, y in PAIRS]
)
DIAGNOSTICS = (
    ("session", "product"),
    ("session", "block"),
    ("block", "product"),
    ("smooth_session", "smooth_product"),
)


def convolve(a, b):
    c = [0.0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            c[i + j] += x * y
    return c


def product(probabilities):
    law = [1.0]
    for prob in probabilities:
        law = convolve(law, [1 - prob, prob])
    return law


def average(a, b):
    return [(x + y) / 2 for x, y in zip(a, b)]


def predict(a, b, pair=()):
    n = len(a)
    p.require(n == len(b) and n >= 2 and all(x in (0, 1) for x in (*a, *b)), "bad labels")
    p.require(len(set(pair)) == len(pair) <= 2 and set(pair) <= set(range(n)), "bad pair")

    block = [0.0] * (len(pair) + 1)
    for row in (a, b):
        block[sum(row[i] for i in pair)] += 0.5
    other = product((a[i] + b[i]) / 2 for i in range(n) if i not in pair)
    raw_block = convolve(block, other)
    sm_prod = product((1 + x + y) / 4 for x, y in zip(a, b))
    sm_sess = average(*(product(0.25 + x / 2 for x in row) for row in (a, b)))
    laws = dict(
        block=raw_block,
        smooth_product=sm_prod,
        smooth_session=sm_sess,
        smooth_pool=average(sm_prod, sm_sess),
    )
    for name, law in laws.items():
        target = (sum(a) + sum(b)) / 2 if name == "block" else (n + sum(a) + sum(b)) / 4
        p.require(len(law) == n + 1 and min(law) >= 0 and isclose(fsum(law), 1), "bad pmf")
        p.require(isclose(fsum(k * q for k, q in enumerate(law)), target), "bad mean")
    return laws


def clocks(root, trials):
    out = {}
    with gzip.open(root / "inputs/records.jsonl.gz", "rt", encoding="utf-8") as src:
        for record in map(json.loads, src):
            tid = record["trial"]
            if tid not in trials:
                continue
            t = trials[tid]
            p.require(
                tid not in out
                and t["workload_id"] == record["task_name"]
                and all(
                    t[k] == record[k]
                    for k in ("start", "end", "checksum", "arm", "setting", "config_id")
                ),
                f"record mismatch {tid}",
            )
            stamps = [
                datetime.fromisoformat(record[k])
                for k in ("setup_start", "start", "end", "trial_end")
            ]
            p.require(
                all(x.utcoffset() is not None for x in stamps) and stamps == sorted(stamps),
                f"bad clock {tid}",
            )
            out[tid] = (record["setup_start"], record["trial_end"])
    p.require(out.keys() == trials.keys(), "missing clocks")
    return out


def extend(row, ys, slots, conflict, times):
    a, b = row["train_a"], row["train_b"]
    pair = tuple(i for i, s in enumerate(slots) if s in conflict)
    out = dict(
        row,
        conflict_slots="|".join(slots[i] for i in pair),
        setup_start=times[row["trial_id"]][0],
        trial_end=times[row["trial_id"]][1],
        train_a_trial_end=times[a][1],
        train_b_trial_end=times[b][1],
    )
    for time in ("start", "setup_start"):
        out["trial_ends_after_" + time] = sum(
            datetime.fromisoformat(times[t][1]) > datetime.fromisoformat(out[time]) for t in (a, b)
        )
    n, k = row["n"], row["count"]
    for model, law in predict(ys[a], ys[b], pair).items():
        cdf = [fsum(law[: j + 1]) for j in range(n)]
        prob = cdf[(n - 1) // 2]
        out["pmf_" + model] = "|".join(map(str, law))
        out["p_miss_" + model] = prob
        out["brier_" + model] = (prob - row["miss"]) ** 2
        out["rps_" + model] = fsum((v - (k <= j)) ** 2 for j, v in enumerate(cdf)) / n
    for score in p.SCORES:
        for x, y in PAIRS:
            out[f"{score}_{x}_minus_{y}"] = out[score + "_" + x] - out[score + "_" + y]
    return out


def aggregate(rows):
    base = p.aggregate(rows)
    base["with_later_trial_end"] = sum(r["trial_ends_after_start"] > 0 for r in rows)
    base["with_trial_end_after_setup"] = sum(r["trial_ends_after_setup_start"] > 0 for r in rows)
    base["with_pair"] = sum("|" in r["conflict_slots"] for r in rows)
    for x, y in DIAGNOSTICS:
        for field in ("pmf", "p_miss"):
            base[f"differ_{field}_{x}_vs_{y}"] = sum(
                r[field + "_" + x] != r[field + "_" + y] for r in rows
            )
    groups = defaultdict(Counter)
    for r in rows:
        groups[r["arm"]][r["wid"]] += 1
    weights = [1 / (len(groups) * len(groups[r["arm"]]) * groups[r["arm"]][r["wid"]]) for r in rows]
    for field in FIELDS:
        base[field] = fsum(w * r[field] for w, r in zip(weights, rows)) if rows else None
    return base


def summarize(records):
    summary, leave = [], []
    for panel in p.PANELS:
        full = [r for r in records if r["panel"] == panel]
        arms = sorted({r["arm"] for r in full})
        windows = {"all": full}
        for i, name in enumerate(("first", "second", "last"), 1):
            windows[name] = [r for r in full if r["fold"] == i]
        for name, flag in (
            ("last_completed", "train_ends_after_start"),
            ("last_trial_end", "trial_ends_after_start"),
            ("last_before_setup", "trial_ends_after_setup_start"),
        ):
            windows[name] = [r for r in windows["last"] if not r[flag]]
        for window, subset in windows.items():
            for arm in ["all"] + arms:
                rows = [r for r in subset if arm == "all" or r["arm"] == arm]
                meta = dict(panel=panel, window=window, arm=arm)
                summary.append(dict(**meta, **aggregate(rows)))
                ids = {r["arm"] for r in rows}
                for wid in sorted({r["wid"] for r in rows}):
                    remaining = [r for r in rows if r["wid"] != wid]
                    lost = ids - {r["arm"] for r in remaining}
                    leave.append(
                        dict(
                            **meta,
                            omitted=wid,
                            lost_arms="|".join(sorted(lost)),
                            **aggregate(remaining),
                        )
                    )
    return summary, leave


def run(root=".", output_dir=None):
    root = Path(root)
    dest = Path(output_dir) if output_dir is not None else root / "tables"
    conflict = set(json.loads((root / "config/locked.json").read_bytes())["conflict"])
    groups, _ = p.support(root)
    trials, tasks = p.load_records(root, groups)
    times = clocks(root, trials)
    records = []
    for panel, matrix in groups:
        rows, ys = p.triplet(matrix, trials, tasks)
        slots = matrix["slot_ids"].split("|")
        records.extend(
            extend(r, ys, slots, conflict, times) for r in p.folds(panel, matrix, rows, ys)
        )
    summary, leave = summarize(records)
    dest.mkdir(parents=True, exist_ok=True)
    for label, rows in (("folds", records), ("summary", summary), ("leave_out", leave)):
        p.write_csv(dest / f"smoothing_{label}.csv", rows)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Exploratory, retrospective checks. Run python -m study.smoothing from project root."
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    run(args.root, args.output_dir)
