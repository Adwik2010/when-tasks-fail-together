import csv
import gzip
import hashlib
import json
import re
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from itertools import combinations, product
from math import prod
from pathlib import Path
from statistics import variance


def _require(test, detail):
    if not test:
        raise ValueError(detail)


def _unique(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs), "Repeated JSON key")
    return obj


def _digest(value):
    _require(re.fullmatch(r"[0-9a-f]{64}", value), "Malformed SHA-256 digest")
    return value


def _native(row):
    return (row["setting"], row["tier"], row["policy"]) == ("stream", "medium", "native")


def _inputs():
    manifest = {}
    with open("inputs/manifest.jsonl", encoding="utf-8-sig") as src:
        for item in map(json.loads, src):
            if _native(item):
                trial = item["trial"]
                _require(trial not in manifest, f"Duplicate manifest trial {trial}")
                manifest[trial] = item

    schedule = defaultdict(dict)
    workload_hash = {}
    with open("inputs/tasks.csv", encoding="utf-8-sig", newline="") as src:
        for t in csv.DictReader(src):
            if t["tier"] != "medium":
                continue
            wid, slot = t["wid"], t["slot"]
            h = _digest(t["workload_sha256"])
            _require(workload_hash.setdefault(wid, h) == h, f"Workload hash differs for {wid}")
            _require(int(t["ordinal"]) == len(schedule[wid]) + 1, f"Order differs for {wid}")
            _require(slot not in schedule[wid], f"Duplicate slot in {wid}")
            schedule[wid][slot] = (int(t["release"]), _digest(t["instruction_sha256"]))

    screen = {}
    with open("inputs/zero_screen.csv", encoding="utf-8-sig", newline="") as src:
        for z in csv.DictReader(src):
            if z["setting"] == "stream" and z["trial"] in manifest:
                key = z["trial"], z["slot"]
                flag = z["no_test_evidence"]
                _require(key not in screen and flag in ("True", "False"), f"Bad screen {key}")
                screen[key] = flag == "True"
    return manifest, schedule, screen


def _read_groups(lock):
    manifest, schedule, screen = _inputs()
    groups = defaultdict(list)
    checksums = {}
    omitted = set(lock["excluded"])
    _require(len(omitted) == 11, "Appendix C exclusion count changed")
    with gzip.open("inputs/records.jsonl.gz", "rt", encoding="utf-8") as src:
        for line in src:
            row = json.loads(line, object_pairs_hook=_unique)
            if not _native(row):
                continue
            trial, wid, arm = row["trial"], row["task_name"], row["arm"]
            entry = manifest.pop(trial, None)
            _require(
                entry and all(row[k] == v for k, v in entry.items()), f"Manifest mismatch {trial}"
            )
            _require(arm in lock["arms"] and trial.startswith(wid + "__"), f"Identity {trial}")
            _require(
                row["result_agrees"] and row["exception"] in (None, "AgentTimeoutError"),
                f"Unresolved result {trial}",
            )

            h = _digest(row["checksum"])
            _require(checksums.setdefault(wid, h) == h, f"Trial checksum differs for {wid}")
            plan = schedule[wid]
            observed = [(t["task_id"], t["at_sec"]) for t in row["tasks"]]
            _require(plan and observed == [(s, p[0]) for s, p in plan.items()], f"Schedule {trial}")
            raw = row["raw_json"]
            _require(
                hashlib.sha256(raw.encode()).hexdigest() == row["score_sha256"],
                f"Reward hash mismatch {trial}",
            )
            rewards = json.loads(
                raw, parse_float=Decimal, parse_int=Decimal, object_pairs_hook=_unique
            )
            _require(list(rewards) == list(plan), f"Reward keys or order {trial}")
            scores = {}
            for slot, reward in rewards.items():
                _require(
                    isinstance(reward, Decimal) and reward.is_finite() and 0 <= reward <= 1,
                    f"Invalid reward {trial} {slot}",
                )
                failed = reward == 0 and screen.pop((trial, slot))
                if slot not in omitted and not failed:
                    scores[slot, plan[slot][1]] = int(reward == 1)
            reliable = (
                row["mem_complete"] is True
                and row["mem_first"] is None
                and len(scores) == len(set(plan) - omitted)
            )
            groups[arm, wid, _digest(row["config_id"])].append((reliable, scores))
    _require(not manifest and not screen, "Incomplete records or unmatched screen entries")
    return groups


def _cell(columns):
    n, r = len(columns), len(columns[0])
    counts = [sum(column) for column in columns]
    totals = list(map(sum, zip(*columns)))
    observed = variance(Fraction(k, n) for k in totals)
    independent = Fraction(sum(c * (r - c) for c in counts), r * (r - 1) * n * n)

    centered = [[r * x - c for x in col] for col, c in zip(columns, counts)]
    crosses = sum(sum(x * y for x, y in zip(a, b)) for a, b in combinations(centered, 2))
    delta = Fraction(2 * crosses, r * r * (r - 1) * n * n)
    _require(observed == independent + delta, "Exact covariance identity failed")

    short = total = moment = 0
    for pattern in product((0, 1), repeat=n):
        mass = prod(c if bit else r - c for c, bit in zip(counts, pattern))
        k = sum(pattern)
        total += mass
        moment += k * mass
        if 2 * k < n:
            short += mass
    _require(total == r**n and moment * r == total * sum(counts), "Enumeration failed")
    return {
        "V_obs": observed,
        "V_ind": independent,
        "delta": delta,
        "mean": Fraction(sum(totals), n * r),
        "tail": Fraction(sum(2 * k < n for k in totals), r),
        "ref": Fraction(short, total),
    }


def _complete_columns(group):
    if not group or not all(valid for valid, _ in group):
        return None
    rows = [scores for _, scores in group]
    if any(list(row) != list(rows[0]) for row in rows[1:]):
        return None
    return [[row[key] for row in rows] for key in rows[0]]


def verify():
    lock = json.loads(Path("config/locked.json").read_text(encoding="utf-8-sig"))

    good = (True, {"a": 1, "b": 0, "c": 1})
    gap = (True, {"a": 1, "b": 0})
    _require(_complete_columns([good, gap, good]) is None, "Incomplete triplet admitted")
    _require(
        _complete_columns([good, good, good]) == [[1] * 3, [0] * 3, [1] * 3],
        "Complete triplet lost",
    )
    by_system = defaultdict(dict)
    trials = slots = observations = 0
    for (arm, wid, _), group in _read_groups(lock).items():
        r = len(group)
        columns = _complete_columns(group)
        if r < lock["minimum_R"] or columns is None:
            continue
        n = len(columns)
        if n < lock["minimum_n"]:
            continue
        _require(wid not in by_system[arm], f"Multiple eligible configurations {arm} {wid}")
        by_system[arm][wid] = _cell(columns)
        trials += r
        slots += n
        observations += n * r

    _require(by_system, "No strict cells")
    pooled = defaultdict(Fraction)
    for cells in by_system.values():
        for values in cells.values():
            for key, value in values.items():
                pooled[key] += value / (len(by_system) * len(cells))
    result = {key: float(value) for key, value in pooled.items()}
    result.update(
        ratio=float(pooled["V_obs"] / pooled["V_ind"]) if pooled["V_ind"] else None,
        N_cells=sum(map(len, by_system.values())),
        N_trials=trials,
        N_slots=slots,
        N_observations=observations,
    )
    return result


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True))
