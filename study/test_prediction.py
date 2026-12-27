import csv
import itertools
import os
import unittest
from collections import Counter, defaultdict
from fractions import Fraction
from math import fsum
from pathlib import Path

if __package__:
    from . import prediction as p
else:
    import prediction as p


ROOT = Path(os.environ.get("PREDICTION_ROOT", "."))
TABLES = Path(os.environ.get("PREDICTION_TABLES", ROOT / "tables"))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        yield from csv.DictReader(src)


def independent_laws(a, b):
    coeff = [1]
    for x, y in zip(a, b):
        new = [0] * (len(coeff) + 1)
        for i, c in enumerate(coeff):
            new[i] += c * (2 - x - y)
            new[i + 1] += c * (x + y)
        coeff = new
    prod = [v / sum(coeff) for v in coeff]
    sess = [((sum(a) == i) + (sum(b) == i)) * 0.5 for i in range(len(prod))]
    return {"product": prod, "session": sess, "pool": [(x + y) / 2 for x, y in zip(prod, sess)]}


def independent_scores(law, k):
    n = len(law) - 1
    dist = sum(x * abs(i - k) for i, x in enumerate(law))
    spread = sum(x * y * abs(i - j) for i, x in enumerate(law) for j, y in enumerate(law))
    miss = sum(x for i, x in enumerate(law) if 2 * i < n)
    return (dist - spread / 2) / n, (miss - int(2 * k < n)) ** 2


class Basic(unittest.TestCase):
    def test_boundary_and_duplicate(self):
        laws = p.predict((1, 0), (0, 1))
        self.assertEqual(laws["session"], [0, 1, 0])
        self.assertEqual(laws["product"], [0.25, 0.5, 0.25])
        s = p.score(laws, 1)
        self.assertEqual((s["miss"], s["brier_session"], s["rps_product"]), (0, 0, 1 / 16))
        self.assertEqual(p.score(p.predict((0, 1, 1), (1, 1, 1)), 1)["miss"], 1)
        with self.assertRaises(ValueError):
            p.predict([1, 0], [1])
        with self.assertRaises(ValueError):
            p.predict([1, 0], [1, None])

    def test_target_does_not_inform_fit(self):
        rows = [
            dict(trial_id=i, start=f"2026-01-0{i}T01:00:00Z", end=f"2026-01-0{i}T02:00:00Z")
            for i in (1, 2, 3)
        ]
        m = dict(n=3, arm="x", wid="toy")
        folds = [
            list(p.folds("toy", m, rows, {1: (1, 0, 1), 2: (0, 1, 1), 3: held}))[-1]
            for held in ((0, 0, 0), (1, 1, 1))
        ]
        self.assertNotEqual(folds[0]["miss"], folds[1]["miss"])
        for model in p.MODELS:
            self.assertEqual(folds[0]["pmf_" + model], folds[1]["pmf_" + model])


class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folds = list(read(TABLES / "prediction_folds.csv"))
        cls.summary = list(read(TABLES / "prediction_summary.csv"))
        cls.trials = {t["trial_id"]: t for t in read(ROOT / "tables/trials.csv")}
        cls.tasks = defaultdict(dict)
        for q in read(ROOT / "tables/tasks.csv"):
            if q["setting"] == "stream" and q["eligible"] == "1":
                cls.tasks[q["trial_id"]][q["workload_task_instance_id"]] = q["full"]
        cls.primary = [c for c in read(ROOT / "tables/cells.csv") if c["frame"] == "primary"]

    def test_every_fold(self):
        self.assertEqual(len({f["trial_id"] for f in self.folds}), 216)
        self.assertEqual(len(self.folds), 216)
        for r in self.folds:
            t, a, b = (r[k] for k in ("trial_id", "train_a", "train_b"))
            self.assertEqual(len({a, b, t}), 3)
            for col in ("arm", "workload_id", "tier", "policy", "config_id", "checksum", "repair"):
                self.assertEqual(len({self.trials[z][col] for z in (t, a, b)}), 1)
            slots = sorted(self.tasks[t])
            self.assertEqual(len(slots), int(r["n"]))
            x, y, held = ([int(self.tasks[z][s]) for s in slots] for z in (a, b, t))
            self.assertEqual(sum(held), int(r["count"]))
            for name, law in independent_laws(x, y).items():
                self.assertEqual(law, list(map(float, r["pmf_" + name].split("|"))))
                for metric, value in zip(("rps", "brier"), independent_scores(law, sum(held))):
                    self.assertAlmostEqual(float(r[metric + "_" + name]), value, places=14)

    def test_incompatible_metadata_rejected(self):
        groups, _ = p.support(ROOT)
        group = next(g for g in groups if g[0] == "primary")
        trials, tasks = p.load_records(ROOT, [group])
        m = group[1]
        p.triplet(m, trials, tasks)
        tid = next(iter(trials))
        for field, value in (
            ("config_id", "changed"),
            ("checksum", "changed"),
            ("valid_mask", "0"),
            ("mem_complete", "False"),
        ):
            broken = {**trials, tid: {**trials[tid], field: value}}
            with self.assertRaises(ValueError):
                p.triplet(m, broken, tasks)
        for field, value in (
            ("instruction_sha256", "changed"),
            ("planned_release", "111111"),
            ("workload_task_instance_id", tasks[tid][1]["workload_task_instance_id"]),
        ):
            copy = [dict(q) for q in tasks[tid]]
            copy[0][field] = value
            with self.assertRaises(ValueError):
                p.triplet(m, trials, {**tasks, tid: copy})

    def test_three_fold_identity(self):
        by_cell = defaultdict(list)
        for row in self.folds:
            by_cell[row["panel"], row["arm"], row["wid"]].append(row)
        for rows in by_cell.values():
            self.assertEqual(len(rows), 3)
            counts = [int(row["count"]) for row in rows]
            n = int(rows[0]["n"])
            self.assertAlmostEqual(
                sum(float(row["rps_session"]) for row in rows) / 3,
                (max(counts) - min(counts)) / (2 * n),
            )
            self.assertAlmostEqual(
                sum(float(row["brier_session"]) for row in rows) / 3,
                0.5 * (2 * min(counts) < n <= 2 * max(counts)),
            )

    def test_exact_primary(self):
        results = Counter()
        arms = Counter(c["arm"] for c in self.primary)
        for c in self.primary:
            tids, slots = c["trials"].split("|"), c["slots"].split("|")
            n = len(slots)
            for test in tids:
                k = sum(int(self.tasks[test][s]) for s in slots)
                train = [t for t in tids if t != test]
                counts = Counter(
                    sum(int(self.tasks[t][s]) for t, s in zip(z, slots))
                    for z in itertools.product(train, repeat=n)
                )
                whole = [sum(int(self.tasks[t][s]) for s in slots) for t in train]
                for j in range(n):
                    a = Fraction(sum(v for u, v in counts.items() if u <= j), 2**n)
                    b = Fraction(sum(u <= j for u in whole), 2)
                    for model, pred in zip(p.MODELS, (a, b, (a + b) / 2)):
                        err = (pred - (k <= j)) ** 2 / (3 * len(arms) * arms[c["arm"]])
                        results["rps_" + model] += err / n
                        if j == (n - 1) // 2:
                            results["brier_" + model] += err
        full = next(
            r
            for r in self.summary
            if (r["panel"], r["arm"], r["window"]) == ("primary", "all", "all")
        )
        for key, expected in results.items():
            self.assertAlmostEqual(float(full[key]), float(expected), places=14)

    def test_exact_control(self):
        saved = {(c["arm"], c["wid"]): c for c in read(TABLES / "prediction_control_cells.csv")}
        self.assertEqual(len(saved), 34)
        for c in self.primary:
            original = saved[c["arm"], c["wid"]]
            columns = [
                tuple(int(self.tasks[t][s]) for t in c["trials"].split("|"))
                for s in c["slots"].split("|")
            ]
            options = [set(itertools.permutations(values)) for values in columns]
            values = defaultdict(list)
            for assignment in itertools.product(*options):
                x, y, test = zip(*assignment)
                for model, law in independent_laws(x, y).items():
                    rps, brier = independent_scores(law, sum(test))
                    values["rps_" + model].append(rps)
                    values["brier_" + model].append(brier)
            for key, losses in values.items():
                self.assertEqual(len(losses), int(original["allocations"]))
                self.assertAlmostEqual(float(original[key]), fsum(losses) / len(losses), places=14)
            for score in ("rps", "brier"):
                delta = float(original[score + "_session_minus_product"])
                self.assertGreaterEqual(delta, -1e-14)
                self.assertAlmostEqual(float(original[score + "_pool_minus_product"]), delta / 4)

    def test_clock_and_omission(self):
        last = [r for r in self.folds if r["panel"] == "primary" and r["fold"] == "3"]
        complete = [
            r
            for r in last
            if all(self.trials[r[t]]["end"] <= r["start"] for t in ("train_a", "train_b"))
        ]
        self.assertEqual((len(last), len(complete)), (34, 23))
        subset = [r for r in complete if not r["wid"].endswith("6c4c1d2f")]
        self.assertEqual(len(subset), 19)
        by_arm = defaultdict(list)
        for r in subset:
            by_arm[r["arm"]].append(float(r["brier_session"]) - float(r["brier_product"]))
        expected = sum(sum(seq) / len(seq) for seq in by_arm.values()) / len(by_arm)
        control = next(
            r
            for r in read(TABLES / "prediction_control.csv")
            if r["window"] == "last_completed" and r["omitted"]
        )
        self.assertAlmostEqual(float(control["observed_brier_session_minus_product"]), expected)
        self.assertAlmostEqual(expected, -0.00044642857142857)


if __name__ == "__main__":
    unittest.main()
