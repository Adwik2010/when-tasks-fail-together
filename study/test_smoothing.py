import csv
import gzip
import json
import os
import unittest
from collections import Counter, defaultdict
from datetime import datetime
from math import comb, fsum
from pathlib import Path

from . import smoothing as s

ROOT = Path(os.environ.get("PREDICTION_ROOT", "."))
TABLES = Path(os.environ.get("SMOOTHING_TABLES", ROOT / "tables"))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def grouped(q):
    law = Counter({0: 1})
    for num, size in Counter(q).items():
        nxt = Counter()
        for k in range(size + 1):
            weight = comb(size, k) * num**k * (4 - num) ** (size - k)
            for i, value in law.items():
                nxt[i + k] += value * weight
        law = nxt
    return [law[j] / 4 ** len(q) for j in range(len(q) + 1)]


def reference(a, b, pair):
    prod = grouped([1 + x + y for x, y in zip(a, b)])
    left, right = (grouped([1 + 2 * x for x in row]) for row in (a, b))
    sess = [(x + y) / 2 for x, y in zip(left, right)]
    block = [0.0] * (len(a) + 1)
    outside = [(x, y) for i, (x, y) in enumerate(zip(a, b)) if i not in pair]
    d = sum(x != y for x, y in outside)
    c = sum(x * y for x, y in outside)
    for row in (a, b):
        shift = c + sum(row[i] for i in pair)
        for k in range(d + 1):
            block[k + shift] += comb(d, k) / 2 ** (d + 1)
    return dict(
        block=block,
        smooth_product=prod,
        smooth_session=sess,
        smooth_pool=[(x + y) / 2 for x, y in zip(prod, sess)],
    )


def weighted(rows, key):
    data = defaultdict(lambda: defaultdict(list))
    for r in rows:
        data[r["arm"]][r["wid"]].append(float(r[key]))

    def mean(x):
        return fsum(x) / len(x)

    return mean([mean([mean(v) for v in arm.values()]) for arm in data.values()])


class Basic(unittest.TestCase):
    def test_pair_keeps_slots(self):
        laws = s.predict((1, 0), (0, 1), (0, 1))
        self.assertEqual(laws["block"], [0, 1, 0])
        self.assertEqual(laws["smooth_product"], [0.25, 0.5, 0.25])
        self.assertEqual(laws["smooth_session"], [3 / 16, 10 / 16, 3 / 16])
        with self.assertRaises(ValueError):
            s.predict((1, 0), (0, 1), (0, 0))
        with self.assertRaises(ValueError):
            s.predict((1, 0), (0, None))


class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read(TABLES / "smoothing_folds.csv")
        cls.summary = read(TABLES / "smoothing_summary.csv")
        cls.leave = read(TABLES / "smoothing_leave_out.csv")

    def test_laws_and_scores(self):
        conflict = set(json.loads((ROOT / "config/locked.json").read_bytes())["conflict"])
        ids = {r["trial_id"] for r in self.rows}
        t = defaultdict(dict)
        for r in read(ROOT / "tables/tasks.csv"):
            if r["trial_id"] in ids and r["eligible"] == "1":
                t[r["trial_id"]][r["workload_task_instance_id"]] = int(r["full"])
        self.assertEqual(len(self.rows), 216)
        self.assertEqual(len(set(r["trial_id"] for r in self.rows)), 216)
        for r in self.rows:
            tid, a, b = (r[k] for k in ("trial_id", "train_a", "train_b"))
            self.assertEqual(len({tid, a, b}), 3)
            slots = sorted(t[tid])
            n, k = len(slots), sum(t[tid].values())
            self.assertEqual((n, k), (int(r["n"]), int(r["count"])))
            pair = [i for i, task in enumerate(slots) if task in conflict]
            laws = reference(*([t[z][task] for task in slots] for z in (a, b)), pair)
            for name, law in laws.items():
                self.assertEqual(law, list(map(float, r["pmf_" + name].split("|"))))
                prob = sum(v for i, v in enumerate(law) if 2 * i < n)
                self.assertEqual(prob, float(r["p_miss_" + name]))
                self.assertEqual((prob - (2 * k < n)) ** 2, float(r["brier_" + name]))

                loss = fsum(x * abs(i - k) for i, x in enumerate(law))
                spread = fsum(
                    x * y * abs(i - j) for i, x in enumerate(law) for j, y in enumerate(law)
                )
                self.assertAlmostEqual((loss - spread / 2) / n, float(r["rps_" + name]), places=14)

    def test_timing(self):
        with gzip.open(ROOT / "inputs/records.jsonl.gz", "rt", encoding="utf-8") as src:
            data = {v["trial"]: v for v in map(json.loads, src) if v["setting"] == "stream"}
        for row in self.rows:
            last = datetime.fromisoformat(data[row["trial_id"]]["start"])
            setup = datetime.fromisoformat(data[row["trial_id"]]["setup_start"])
            ends = [
                datetime.fromisoformat(data[row[k]]["trial_end"]) for k in ("train_a", "train_b")
            ]
            self.assertEqual(sum(t > last for t in ends), int(row["trial_ends_after_start"]))
            self.assertEqual(sum(t > setup for t in ends), int(row["trial_ends_after_setup_start"]))

    def test_all_summaries_and_omissions(self):
        self.assertEqual((len(self.summary), len(self.leave)), (147, 663))
        for r in self.summary + self.leave:
            w = r["window"]
            indices = {"all": (1, 2, 3), "first": (1,), "second": (2,)}.get(w, (3,))
            flag = {
                "last_completed": "train_ends_after_start",
                "last_trial_end": "trial_ends_after_start",
                "last_before_setup": "trial_ends_after_setup_start",
            }.get(w)
            eligible = [
                v
                for v in self.rows
                if v["panel"] == r["panel"]
                and r["arm"] in ("all", v["arm"])
                and int(v["fold"]) in indices
                and (not flag or v[flag] == "0")
            ]
            subset = [v for v in eligible if v["wid"] != r.get("omitted")]
            self.assertEqual(len(subset), int(r["folds"]))
            if "omitted" in r:
                lost = {v["arm"] for v in eligible} - {v["arm"] for v in subset}
                self.assertEqual(r["lost_arms"], "|".join(sorted(lost)))
            for key in s.FIELDS:
                if subset:
                    self.assertAlmostEqual(weighted(subset, key), float(r[key]), places=14)
                else:
                    self.assertEqual(r[key], "")
            for score in s.p.SCORES:
                for x, y in s.PAIRS:
                    if subset:
                        diff = weighted(subset, score + "_" + x) - weighted(subset, score + "_" + y)
                        self.assertAlmostEqual(diff, float(r[f"{score}_{x}_minus_{y}"]), places=14)

    def test_legacy_identical(self):
        for name, rows in (
            ("folds", self.rows),
            ("summary", self.summary),
            ("leave_out", self.leave),
        ):
            old = read(ROOT / f"tables/prediction_{name}.csv")
            new = [
                r for r in rows if r.get("window") not in ("last_trial_end", "last_before_setup")
            ]
            self.assertEqual(old, [{k: r[k] for k in old[0]} for r in new])


if __name__ == "__main__":
    unittest.main()
