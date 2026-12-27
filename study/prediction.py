import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime
from itertools import permutations
from math import comb, fsum, isclose
from pathlib import Path

PANELS = {
    "primary": ("primary", 34),
    "heavy_strict": ("heavy_strict", 13),
    "heavy_repair_strict": ("heavy_repair", 2),
    "glm_fixed-k2": ("policy_medium_fixed-k2_nominal", 8),
    "glm_guidance": ("policy_medium_guidance_nominal", 8),
    "glm_serial": ("policy_medium_serial_nominal", 7),
}
MODELS = ("product", "session", "pool")
PAIRS = (("session", "product"), ("pool", "product"), ("pool", "session"))
SCORES = ("rps", "brier")
MEASURES = (
    ["miss"]
    + ["p_miss_" + model for model in MODELS]
    + [f"{s}_{m}" for s in SCORES for m in MODELS]
    + [f"{s}_{a}_minus_{b}" for s in SCORES for a, b in PAIRS]
)


def require(condition, why):
    if not condition:
        raise ValueError(why)


def predict(a, b):
    n = len(a)
    require(n == len(b) and n >= 2, "unequal or too short training rows")
    require(all(x in (0, 1) for row in (a, b) for x in row), "nonbinary label")

    common = sum(x * y for x, y in zip(a, b))
    return count_laws(n, sum(a), sum(b), common)


def count_laws(n, a, b, common):
    coins = a + b - 2 * common
    product = [0.0] * (n + 1)
    for d in range(coins + 1):
        product[common + d] = comb(coins, d) / (2**coins)
    session = [0.0] * (n + 1)
    for total in (a, b):
        session[total] += 0.5
    pool = [(p + q) / 2 for p, q in zip(product, session)]
    laws = dict(product=product, session=session, pool=pool)
    for law in laws.values():
        require(fsum(law) == 1 and min(law) >= 0, "invalid mass")
        mean = fsum(k * p for k, p in enumerate(law))
        require(mean == (a + b) / 2, "inconsistent means")
    return laws


def score(laws, k):
    n = len(laws["product"]) - 1
    require(0 <= k <= n, "held-out count outside support")
    result = {"miss": int(2 * k < n)}
    for name in MODELS:
        pmf = laws[name]
        require(len(pmf) == n + 1, "different scoring supports")
        cdf = [fsum(pmf[: j + 1]) for j in range(n)]
        prob = cdf[(n - 1) // 2]
        result["p_miss_" + name] = prob
        result["rps_" + name] = fsum((p - (k <= j)) ** 2 for j, p in enumerate(cdf)) / n
        result["brier_" + name] = (prob - result["miss"]) ** 2
    for s in SCORES:
        for a, b in PAIRS:
            result[f"{s}_{a}_minus_{b}"] = result[f"{s}_{a}"] - result[f"{s}_{b}"]
    return result


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        yield from csv.DictReader(src)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def panel_of(m):
    if m["tier"] == "medium" and m["policy"] == "native":
        return "primary"
    if m["tier"] == "medium" and m["arm"] == "glm":
        return "glm_" + m["policy"]
    if m["tier"] == "heavy" and m["policy"] == "native":
        return "heavy_repair_strict" if m["repair"] == "True" else "heavy_strict"
    return None


def support(root):
    cells = {}
    for c in read_csv(root / "tables/cells.csv"):
        key = (c["frame"], c["arm"], c["wid"])
        require(key not in cells, f"duplicate table cell {key}")
        cells[key] = c
    groups, flow = [], []
    for m in read_csv(root / "audit/matrices.csv"):
        panel = panel_of(m)
        if not panel:
            continue
        frame, _ = PANELS[panel]
        keep = m["strict"] == "True"
        require((m["primary"] == "True") == (keep and panel == "primary"), m["wid"])
        flow.append(
            dict(
                panel=panel,
                arm=m["arm"],
                wid=m["wid"],
                repair=m["repair"],
                R=m["R"],
                n=m["n"],
                included=int(keep),
                reason=m["reason"],
                checksums=m["checksums"],
                config_count=m["config_count"],
                trials=m["trials"],
            )
        )
        if keep:
            key = (frame, m["arm"], m["wid"])
            c = cells[key]
            require(
                all(m[f] == c[f] for f in ("R", "n", "tier", "policy"))
                and c["slots"] == m["slot_ids"]
                and set(c["trials"].split("|")) == set(m["trials"].split("|")),
                f"inconsistent cell {key}",
            )
            require(
                m["R"] == m["expected_R"] == "3"
                and int(m["n"]) >= 2
                and m["same_service"] == "True"
                and m["config_count"] == "1"
                and m["technical_or_absent"] == m["overruns"] == m["incomplete"] == "0"
                and not m["reason"],
                f"strict audit failed {key}",
            )
            groups.append((panel, m))
    require(
        Counter(p for p, _ in groups) == {p: size for p, (_, size) in PANELS.items()},
        "unexpected strict support",
    )
    return groups, flow


def load_records(root, groups):
    listed = [tid for _, m in groups for tid in m["trials"].split("|")]
    ids = set(listed)
    require(len(ids) == len(listed) == 3 * len(groups), "duplicate or missing trials")
    trials, tasks = {}, defaultdict(list)
    for t in read_csv(root / "tables/trials.csv"):
        tid = t["trial_id"]
        if tid in ids:
            require(tid not in trials, f"repeated trial {tid}")
            trials[tid] = t
    for q in read_csv(root / "tables/tasks.csv"):
        tid = q["trial_id"]
        if tid in ids:
            tasks[tid].append(q)
    require(set(trials) == set(tasks) == ids, "trial or task rows missing")
    return trials, tasks


def triplet(m, trials, tasks):
    n = int(m["n"])
    slots = m["slot_ids"].split("|")
    require(len(set(slots)) == len(slots) == n, "invalid slot list")
    rows = [trials[tid] for tid in m["trials"].split("|")]
    for f in ("config_id", "design_id", "system", "harness_version", "limit_s", "agent_cap"):
        require(rows[0][f] and len({r[f] for r in rows}) == 1, f"mixed {f} in {m['wid']}")
    layouts, ys = set(), {}
    for t in rows:
        tid = t["trial_id"]
        records = sorted(tasks[tid], key=lambda q: int(q["ordinal"]))
        width = int(m["full_n"])
        require(
            t["valid_mask"] == "1"
            and t["mem_complete"] == "True"
            and t["overrun"] == "0"
            and t["expected"] == t["observed"] == m["full_n"]
            and t["eligible"] == m["n"]
            and len(records) == width
            and t["checksum"],
            f"trial gate {tid}",
        )
        for q in [t] + records:
            require(
                q["setting"] == "stream"
                and q["workload_id"] == m["wid"]
                and q["checksum"] == m["checksums"]
                and q["system"] == t["system"]
                and all(q[f] == m[f] for f in ("arm", "tier", "policy", "repair")),
                f"changed condition {tid}",
            )
        layout = tuple(
            (
                q["workload_task_instance_id"],
                q["instruction_sha256"],
                q["planned_release"],
                q["eligible"],
            )
            for q in records
        )
        require(
            len({s[0] for s in layout}) == width
            and all(s[1] and s[2] for s in layout)
            and [int(q["ordinal"]) for q in records] == list(range(1, width + 1))
            and [s[0] for s in layout if s[3] == "1"] == slots,
            f"slot mismatch {tid}",
        )
        layouts.add(layout)
        selected = [q for q in records if q["eligible"] == "1"]
        require(
            all(
                q["full"] in ("0", "1")
                and q["unresolved_r2"] == "0"
                and int(q["full"]) == (float(q["official_reward"]) == 1)
                for q in selected
            ),
            f"invalid full credit {tid}",
        )
        ys[tid] = tuple(int(q["full"]) for q in selected)
        require(
            datetime.fromisoformat(t["start"]) < datetime.fromisoformat(t["end"]),
            f"time order {tid}",
        )
    require(len(layouts) == 1, f"mixed schedule, variants or eligibility {m['wid']}")
    return sorted(rows, key=lambda t: (datetime.fromisoformat(t["start"]), t["trial_id"])), ys


def folds(panel, m, rows, ys):
    for i, test in enumerate(rows):
        train = rows[:i] + rows[i + 1 :]
        a, b = (r["trial_id"] for r in train)
        laws = predict(ys[a], ys[b])
        tid = test["trial_id"]
        k = sum(ys[tid])
        start = datetime.fromisoformat(test["start"])
        unfinished = [r for r in train if datetime.fromisoformat(r["end"]) > start]
        prior = [r for r in unfinished if datetime.fromisoformat(r["start"]) < start]
        record = dict(
            panel=panel,
            arm=m["arm"],
            wid=m["wid"],
            n=int(m["n"]),
            fold=i + 1,
            trial_id=tid,
            start=test["start"],
            end=test["end"],
            train_a=a,
            train_b=b,
            train_a_end=train[0]["end"],
            train_b_end=train[1]["end"],
            train_ends_after_start=len(unfinished),
            earlier_overlaps=len(prior),
            train_a_count=sum(ys[a]),
            train_b_count=sum(ys[b]),
            count=k,
        )
        record.update(score(laws, k))
        for name, pmf in laws.items():
            record["pmf_" + name] = "|".join(map(str, pmf))
        yield record


def aggregate(rows):
    by_arm = defaultdict(Counter)
    for r in rows:
        by_arm[r["arm"]][r["wid"]] += 1
    result = dict(
        systems=len(by_arm),
        workloads=len({r["wid"] for r in rows}),
        cells=sum(map(len, by_arm.values())),
        folds=len(rows),
        with_unfinished_train=sum(r["train_ends_after_start"] > 0 for r in rows),
        with_earlier_overlap=sum(r["earlier_overlaps"] > 0 for r in rows),
    )
    if not rows:
        return {**result, **dict.fromkeys(MEASURES)}
    weights = []
    for r in rows:
        counts = by_arm[r["arm"]]
        weights.append(1 / (len(by_arm) * len(counts) * counts[r["wid"]]))
    require(isclose(fsum(weights), 1, abs_tol=1e-14), "invalid weights")
    for field in MEASURES:
        result[field] = fsum(r[field] * w for r, w in zip(rows, weights))
    return result


def summarize(records):
    summary, leave = [], []
    for panel in PANELS:
        all_rows = [r for r in records if r["panel"] == panel]
        arms = sorted({r["arm"] for r in all_rows})
        windows = {"all": all_rows}
        for index, name in enumerate(("first", "second", "last"), 1):
            windows[name] = [r for r in all_rows if r["fold"] == index]
        windows["last_completed"] = [r for r in windows["last"] if not r["train_ends_after_start"]]
        for window, subset in windows.items():
            for arm in ["all"] + arms:
                rows = [r for r in subset if arm == "all" or r["arm"] == arm]
                ids = {r["arm"] for r in rows}
                meta = dict(panel=panel, window=window, arm=arm)
                summary.append({**meta, **aggregate(rows)})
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


def control_cell(vectors):
    n = len(vectors[0])
    require(len(vectors) == 3 and all(len(v) == n for v in vectors), "bad triplet")
    states = Counter({(0, 0, 0, 0): 1})
    variable = 0
    for column in zip(*vectors):
        choices = sorted(set(permutations(column)))
        variable += len(choices) > 1
        nxt = Counter()
        for (a, b, common, k), mass in states.items():
            for x, y, z in choices:
                nxt[a + x, b + y, common + x * y, k + z] += mass
        states = nxt
    total = 3**variable
    require(sum(states.values()) == total, "lost permutation multiplicity")
    values = [
        (mass, score(count_laws(n, a, b, common), k)) for (a, b, common, k), mass in states.items()
    ]
    out = dict(variable=variable, allocations=total, states=len(states))
    for field in MEASURES:
        out[field] = fsum(mass * scores[field] for mass, scores in values) / total
    return out


def control_summary(records, cells):
    centers = {(c["arm"], c["wid"]): c for c in cells}
    primary = [r for r in records if r["panel"] == "primary"]
    last = [r for r in primary if r["fold"] == 3]
    completed = [r for r in last if not r["train_ends_after_start"]]
    rows = []
    for window, subset in (("all", primary), ("last", last), ("last_completed", completed)):
        for omit in ("", "v1-medium-10-6c4c1d2f"):
            kept = [r for r in subset if r["wid"] != omit]
            obs = aggregate(kept)
            null = aggregate([{**r, **centers[r["arm"], r["wid"]]} for r in kept])
            result = dict(
                panel="primary",
                window=window,
                omitted=omit,
                **{k: v for k, v in obs.items() if k not in MEASURES},
            )
            for key in MEASURES:
                if key.startswith(("rps_", "brier_")):
                    result["observed_" + key] = obs[key]
                    result["expected_" + key] = null[key]
                    result["observed_minus_expected_" + key] = obs[key] - null[key]
            rows.append(result)
    return rows


def run(root=".", output_dir=None):
    root = Path(root)
    dest = Path(output_dir) if output_dir is not None else root / "tables"
    groups, flow = support(root)
    trials, tasks = load_records(root, groups)
    records, centers = [], []
    for panel, m in groups:
        rows, ys = triplet(m, trials, tasks)
        records.extend(folds(panel, m, rows, ys))
        if panel == "primary":
            centers.append(
                dict(arm=m["arm"], wid=m["wid"], n=int(m["n"]), **control_cell(list(ys.values())))
            )
    summary, leave = summarize(records)
    control = control_summary(records, centers)
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in (
        ("support", flow),
        ("folds", records),
        ("summary", summary),
        ("leave_out", leave),
        ("control_cells", centers),
        ("control", control),
    ):
        write_csv(dest / f"prediction_{name}.csv", data)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Post-lock, retrospective leave-one-repeat-out scores on fixed AOS triplets.\n\nFrom the project root run python -m study.prediction. Only standard library.\n"
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    run(args.root, args.output_dir)
