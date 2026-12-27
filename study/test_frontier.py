import csv
import gzip
import math
import os
import unittest
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from . import frontier as f
else:
    import frontier as f

SOURCE = Path(os.environ.get("FRONTIER_SOURCE", "."))
OUTPUT = Path(os.environ.get("FRONTIER_OUTPUT", "."))


def read(name, root=OUTPUT):
    with (root / "tables" / ("clinic_" + name + ".csv")).open(encoding="utf8", newline="") as fp:
        return list(csv.DictReader(fp))


class Formulas(unittest.TestCase):
    def test_exhaustive_binary_matrices(self):
        for r, n in ((2, 2), (3, 3), (4, 3)):
            found = defaultdict(set)
            for x in product(product((0, 1), repeat=n), repeat=r):
                counts = tuple(map(sum, x))
                cols = tuple(map(sum, zip(*x)))
                b = sum(F(j * (r - j), r * (r - 1) * n * n) for j in cols)
                found[counts].add(b)
            self.assertEqual(len(found), (n + 1) ** r)
            for k, values in found.items():
                avg = F(sum(k), r)
                a = sum((x - avg) ** 2 for x in k) / ((r - 1) * n * n)
                self.assertEqual(f.moments(n, k), (a, min(values), max(values)))

    def test_degenerate_ratios(self):
        for counts, expected in [((0, 0), None), ((3, 3), None), ((1, 1), F(0)), ((0, 3), F(3))]:
            out = f.endpoints(*f.moments(3, counts))
            self.assertEqual((out["ratio_lo"], out["ratio_hi"]), (expected, expected))
        for x in [(0,), (4, 2), (-1, 1), (1.5, 0)]:
            with self.assertRaises(ValueError):
                f.moments(3, x)

    def test_integer_weights(self):
        a = f.weights([("m1", "a"), ("m1", "b"), ("m2", "a")])
        np.testing.assert_array_equal(a, [1, 1, 2])

        k = np.array([[[0, 3], [1, 2]]])
        r = list(f.intervals({}, k, np.array([[[3]]]), np.ones(1, dtype=int)))
        self.assertEqual(
            [(s["left_open"], s["right_closed"], s["sign"]) for s in r],
            [("0", "1/3", 1), ("1/3", "2/3", 0), ("2/3", "1", -1)],
        )


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = defaultdict(dict)
        with gzip.open(
            SOURCE / "inputs" / "clinic" / "episodes_of_record.csv.gz",
            "rt",
            encoding="utf8",
            newline="",
        ) as fp:
            for r in csv.DictReader(fp):
                if r["set"] != "corpus_of_record" or r["model"].startswith("qwen"):
                    continue
                key = r["model"], r["scenario"], r["formation"]
                cls.raw[key][int(r["epoch"])] = {
                    field: int(r[field]) for field in ("joint", "met", "n_contests")
                }
        cls.cells = read("frontier_cells")
        cls.summary = {(r["score"], r["block"], r["group"]): r for r in read("frontier_summary")}
        cls.grid = defaultdict(dict)
        for r in read("frontier_thresholds"):
            cls.grid[r["score"], r["block"], r["group"]][r["target_pct"]] = r
        cls.intervals = defaultdict(list)
        for r in read("frontier_intervals"):
            cls.intervals[r["score"], r["block"], r["group"]].append(r)

    def test_all_vectors_and_variance_witnesses(self):
        self.assertEqual((len(self.raw), len(self.cells)), (192, 1152))
        runs = {"all": range(1, 21), "first10": range(1, 11), "last10": range(11, 21)}
        for row in self.cells:
            source = self.raw[row["model"], row["scenario"], row["formation"]]
            n = int(row["n"])
            k = [source[e][row["score"]] for e in runs[row["block"]]]
            self.assertEqual(k, list(map(int, row["counts"].split())))
            self.assertEqual(int(row["zeros"]), k.count(0))
            self.assertEqual(int(row["below_half"]), sum(v < math.ceil(n / 2) for v in k))
            self.assertAlmostEqual(float(row["A"]), np.var(np.array(k) / n, ddof=1), places=13)
            for endpoint in ("B_min", "B_max"):
                x = np.zeros((len(k), n), int)
                pos = 0
                for i, length in enumerate(k):
                    x[i, (pos + np.arange(length)) % n] = 1
                    if endpoint == "B_max":
                        pos += length
                self.assertTrue(np.array_equal(x.sum(1), k))
                self.assertAlmostEqual(
                    float(row[endpoint]), np.var(x, axis=0, ddof=1).sum() / n**2, places=13
                )

    def test_existing_audit(self):
        lookup = {
            (r["model"], r["scenario"], r["formation"]): r
            for r in self.cells
            if r["score"] == "joint" and r["block"] == "all"
        }
        for row in read("cells", SOURCE):
            cell = lookup.pop((row["model"], row["scenario"], row["formation"]))
            self.assertEqual(row["counts"], cell["counts"])
            for old, new in [
                ("mean", "mean"),
                ("observed", "A"),
                ("min_ind", "B_min"),
                ("max_ind", "B_max"),
                ("misses", "below_half"),
            ]:
                self.assertAlmostEqual(float(row[old]), float(cell[new]), places=13)
        self.assertFalse(lookup)
        for row in read("summary", SOURCE):
            form, _, label = row["group"].partition(" ")
            if form not in ("coordinator", "team") or "extra" in label:
                continue
            block = {"epochs 1-10": "first10", "epochs 11-20": "last10"}.get(label, "all")
            group = (
                "all"
                if block != "all" or not label
                else label
                if label in ("plain", "split")
                else label.replace("excluding ", "omit_")
                if label.startswith("excluding ")
                else "only_" + label
            )
            group = {"omit_plain": "split", "omit_split": "plain"}.get(group, group)
            current = self.summary["joint", block, group]
            for old, new in [
                ("mean", "mean"),
                ("observed", "A"),
                ("min_ind", "B_min"),
                ("max_ind", "B_max"),
                ("ratio_lower", "ratio_lo"),
            ]:
                self.assertAlmostEqual(
                    float(row[old]), float(current[form[0] + "_" + new]), places=12
                )
            self.assertAlmostEqual(float(row["miss"]), float(current["half_" + form[0] + "_rate"]))

    def test_all_thresholds_and_crossings(self):
        self.assertEqual(len(self.summary), 264)
        self.assertEqual(set(self.summary), set(self.intervals))
        self.assertEqual(set(self.summary), set(self.grid))
        for key, summary in self.summary.items():
            steps = self.intervals[key]
            self.assertEqual(steps[0]["left_open"], "0")
            self.assertEqual(steps[-1]["right_closed"], "1")
            self.assertAlmostEqual(
                sum(float(r["area"]) for r in steps), -float(summary["mean_gap"])
            )
            for before, after in zip(steps, steps[1:]):
                self.assertEqual(before["right_closed"], after["left_open"])
                self.assertNotEqual(before["sign"], after["sign"])
            curve = self.grid[key]
            self.assertEqual(len(curve), 101)
            self.assertAlmostEqual(float(curve["nonzero"]["gap"]), float(summary["zero_gap"]))
            self.assertAlmostEqual(float(curve["50"]["gap"]), float(summary["half_gap"]))
            for p in range(1, 101):
                row = curve[str(p)]
                sign = next(int(s["sign"]) for s in steps if F(s["right_closed"]) >= F(p, 100))
                self.assertEqual(int(np.sign(float(row["gap"]))), sign)
                self.assertEqual(int(row["both"]) + int(row["c_only"]), int(row["c_count"]))
                self.assertEqual(int(row["both"]) + int(row["t_only"]), int(row["t_count"]))
        for score in ("joint", "met"):
            steps = self.intervals[score, "all", "all"]
            self.assertEqual(
                [(r["right_closed"], r["sign"]) for r in steps], [("4/15", "1"), ("1", "-1")]
            )

            for form in ("coordinator", "team"):
                pairs = [
                    (r[score], r["n_contests"])
                    for k, rows in self.raw.items()
                    if k[2] == form
                    for r in rows.values()
                ]
                for p in range(1, 101):
                    miss = sum(k < (p * n + 99) // 100 for k, n in pairs)
                    self.assertEqual(
                        miss, int(self.grid[score, "all", "all"][str(p)][form[0] + "_count"])
                    )

    def test_same_epoch_pairing(self):
        epochs = read("frontier_epochs")
        self.assertEqual(len(epochs), 40)
        for row in epochs:
            e, score = int(row["epoch"]), row["score"]
            pairs = [
                (v[e][score], self.raw[m, s, "team"][e][score], v[e]["n_contests"])
                for (m, s, form), v in self.raw.items()
                if form == "coordinator"
            ]
            self.assertEqual(len(pairs), 96)
            for label, func in (("zero", lambda x, n: x == 0), ("half", lambda x, n: x < n / 2)):
                self.assertEqual(
                    int(row[label + "_both"]), sum(func(a, n) and func(b, n) for a, b, n in pairs)
                )
            self.assertEqual(row["reversal"], "1")
            self.assertAlmostEqual(
                sum((a - b) / n for a, b, n in pairs) / 96, float(row["mean_gap"])
            )

    def test_nonrectangular_deletion(self):
        models = sorted({k[0] for k in self.raw})
        for form in ("coordinator", "team"):
            values = [
                [
                    x["joint"] / x["n_contests"]
                    for (m, s, arm), v in self.raw.items()
                    if arm == form
                    and m == model
                    and (m, s) != ("gpt-5.6-sol", "clozapine_infection_split")
                    for x in v.values()
                ]
                for model in models
            ]
            row = self.summary["joint", "all", "omit_extra"]
            self.assertEqual(int(row["sessions"]), 1900)
            self.assertAlmostEqual(
                float(row[form[0] + "_mean"]), np.mean([np.mean(x) for x in values])
            )
            self.assertAlmostEqual(
                float(row["zero_" + form[0] + "_rate"]),
                np.mean([x.count(0) / len(x) for x in values]),
            )

    def test_common_mechanism_reweighting(self):
        rows = {
            (r["metric"], r["target_pct"]): r
            for r in read("frontier_reweight")
            if r["score"] == "joint" and r["block"] == "all"
        }

        groups = defaultdict(lambda: defaultdict(list))
        for x in read("cells", SOURCE):
            groups[x["formation"]][x["mechanism"]].append(x)
        index = np.random.default_rng(26100584).integers(0, 12, size=(10_000, 12))

        def draws(form, field):
            v = groups[form]
            values = [
                np.mean(
                    [
                        float(x[field]) if field != "zeros" else x["counts"].split().count("0") / 20
                        for x in v[m]
                    ]
                )
                for m in sorted(v)
            ]
            return np.array(values)[index].mean(1)

        c, t = "coordinator", "team"
        gap = draws(c, "observed") / draws(c, "max_ind") - draws(t, "observed") / draws(
            t, "min_ind"
        )
        z, h = (draws(c, k) - draws(t, k) for k in ("zeros", "miss"))
        for field, vector in (("ratio_gap_lo", gap), ("zero_gap", z), ("half_gap", h)):
            row = rows[field, ""]
            np.testing.assert_allclose(
                np.percentile(vector, [2.5, 97.5]),
                [float(row["p025"]), float(row["p975"])],
                atol=2e-14,
                rtol=0,
            )
        self.assertEqual(
            int(rows["reversal_and_ratio_separated", ""]["positive"]),
            ((gap > 0) & (z > 0) & (h < 0)).sum(),
        )
        self.assertEqual(rows["miss_gap", "50"]["p025"], rows["half_gap", ""]["p025"])
        for old in read("mechanism_bootstrap", SOURCE):
            if old["metric"] in ("mean", "observed", "min_ind", "max_ind", "ratio_lower"):
                name = {
                    "observed": "A",
                    "min_ind": "B_min",
                    "max_ind": "B_max",
                    "ratio_lower": "ratio_lo",
                    "mean": "mean",
                }[old["metric"]]
                new = rows[old["group"][0] + "_" + name, ""]
                for col in ("estimate", "p025", "p975"):
                    self.assertAlmostEqual(float(old[col]), float(new[col]), places=12)


if __name__ == "__main__":
    unittest.main()
