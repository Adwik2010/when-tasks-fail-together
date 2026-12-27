import csv
import os
import unittest
from collections import defaultdict
from fractions import Fraction as F
from itertools import accumulate, product
from math import fsum
from pathlib import Path

if __package__:
    from . import replacement_scores as rs
else:
    import replacement_scores as rs


SOURCE = Path(os.environ.get("REPLACEMENT_SOURCE", "."))


def read(name, source=Path(".")):
    with (source / "tables" / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def direct(pmf):
    cdf = list(accumulate(pmf))[:-1]
    return [
        sum((z - int(k >= y)) ** 2 for k, z in enumerate(cdf)) / len(cdf) for y in range(len(pmf))
    ]


def tag(r):
    return tuple(r[k] for k in ("formation", "mode", "method", "comparator"))


class ExactTests(unittest.TestCase):
    def test_local_law(self):
        self.assertEqual(rs.local_law(2, [0, 0, 1, 2, 2]), (F(2, 3), [F(5, 12), F(1, 6), F(5, 12)]))
        self.assertEqual(rs.local_law(2, [0, 2]), (1, [F(1, 2), 0, F(1, 2)]))
        self.assertEqual(rs.local_law(2, [1, 1]), (0, [F(1, 4), F(1, 2), F(1, 4)]))
        self.assertEqual(rs.local_law(1, [1, 0]), (0, [F(1, 2), F(1, 2)]))
        self.assertEqual(rs.local_law(2, [0, 0]), (0, [1, 0, 0]))
        self.assertEqual(rs.local_law(2, [2, 2]), (0, [0, 0, 1]))

    def test_rps_curve(self):
        for law in ([F(2, 9), F(1, 3), F(4, 9)], [F(0), F(0), F(0), F(1)]):
            self.assertEqual(rs.rps_curve(law), direct(law))

    def test_zero_bounds_and_minimal_reversal_by_enumeration(self):
        key = "m", "team", "s"
        for old in ([0, 0, 0, 2], [0, 2, 2, 2], [1, 1, 1, 1], [0, 0, 1, 2]):
            panel = {key: (2, [0, 2], old)}
            laws = {rs.HIST: [F(1, 2), 0, F(1, 2)], rs.BIN: [F(1, 4), F(1, 2), F(1, 4)]}
            curves = {(key, "ten_shot", k): direct(v) for k, v in laws.items()}
            for a, b in ((rs.HIST, rs.BIN), (rs.BIN, rs.HIST)):
                row, _, _ = rs.compare(panel, curves, {key: 1}, "team", "ten_shot", a, b)

                def score(y):
                    return sum(
                        curves[key, "ten_shot", a][k] - curves[key, "ten_shot", b][k] for k in y
                    ) / len(old)

                base = score(old)
                for subset in ("any", "zeros"):
                    space = [range(3) if subset == "any" or x == 0 else [x] for x in old]
                    trials = [
                        (score(y), sum(i != j for i, j in zip(y, old))) for y in product(*space)
                    ]
                    budget = min((k for d, k in trials if base * d < 0), default=None)
                    self.assertEqual(row[subset + "_min_reverse"], budget)
                    if subset == "zeros":
                        self.assertEqual(row["zeros_min_delta"], min(trials)[0])
                        self.assertEqual(row["zeros_max_delta"], max(trials)[0])
                if old == [0, 0, 0, 2]:
                    self.assertEqual(row["any_min_reverse"], 2)
                    self.assertEqual(row["any_delta_before"], 0)

    def test_strict_floor(self):
        self.assertEqual(rs.binomial_gap(2, 10, 20), F(1, 4))
        self.assertEqual(rs.binomial_gap(3, 15, 30), F(1, 2))
        for n in range(1, 8):
            for z in range(10 * n):
                self.assertGreater(rs.binomial_gap(n, z, z + 1), 0)
        self.assertTrue(0 < rs.binomial_gap(25, 249, 250) < rs.TOL)


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = rs.archive(SOURCE)
        cls.scores = {}
        for r in read("clinic_forecast_cells", SOURCE):
            if r["method"] in (rs.BIN, rs.BETA, rs.HIST):
                k = r["model"], r["formation"], r["scenario"]
                cls.scores[k, r["mode"], r["method"]] = direct(
                    list(map(float, r["pmf_0_through_n"].split("|")))
                )
        for k, (n, train, _) in cls.panel.items():
            _, law = rs.local_law(n, train)
            cls.scores[k, "ten_shot", rs.LOCAL] = direct(list(map(float, law)))
        cls.rows = {tag(r): r for r in read("replacement_scores")}

    def test_all_bounds(self):
        self.assertEqual(len(self.rows), 18)
        cells = read("replacement_scores_cells")
        self.assertEqual(len(cells), 18 * 96)
        for (form, mode, a, b), row in self.rows.items():
            lo, hi, observed = [], [], []
            for key, (n, _, test) in self.panel.items():
                if key[1] != form:
                    continue
                d = [x - y for x, y in zip(self.scores[key, mode, a], self.scores[key, mode, b])]
                for y in test:
                    observed.append(d[y])
                    lo.append(d[y] if y else min(d))
                    hi.append(d[y] if y else max(d))
            self.assertEqual(len(observed), 960)
            self.assertEqual(int(row["test_zeros"]), 75 if form == "coordinator" else 13)
            for k, x in (("zeros_min_delta", lo), ("zeros_max_delta", hi), ("rps_delta", observed)):
                self.assertAlmostEqual(float(row[k]), fsum(x) / 960, places=13)
            if form == "team":
                self.assertGreater(fsum(lo) * fsum(hi), 0)
            matching = [c for c in cells if tag(c) == tag(row)]
            self.assertEqual(len(matching), 96)
            for side in ("min", "max"):
                value = fsum(
                    float(c["delta_sum"])
                    + int(c["test_zeros"]) * (float(c["delta_" + side]) - float(c["delta_at_zero"]))
                    for c in matching
                )
                self.assertAlmostEqual(
                    value / 960, float(row["zeros_" + side + "_delta"]), places=13
                )

    def test_known_ordered_results(self):
        for a, b, zeros, any_count, upper in (
            (rs.BETA, rs.BIN, "41", "32", 0.00071171346019383),
            (rs.HIST, rs.BIN, "", "41", -0.00051123692396942),
            (rs.HIST, rs.BETA, "", "31", -0.00031919649875147),
            (rs.LOCAL, rs.BIN, "45", "38", 0.00035813912502135),
            (rs.LOCAL, rs.BETA, "42", "28", 0.00030278161307126),
            (rs.HIST, rs.LOCAL, "47", "6", 0.00000114664396910),
        ):
            row = self.rows["coordinator", "ten_shot", a, b]
            self.assertEqual(row["zeros_min_reverse"], zeros)
            self.assertEqual(row["any_min_reverse"], any_count)
            self.assertAlmostEqual(float(row["zeros_max_delta"]), upper, places=13)

    def test_reversal_witnesses(self):
        paths = defaultdict(list)
        for r in read("replacement_scores_witnesses"):
            paths[tag(r), r["eligible"]].append(r)
        for k, row in self.rows.items():
            form, mode, a, b = k
            for subset in ("any", "zeros"):
                path = paths[k, subset]
                self.assertEqual(len(path), int(row[subset + "_min_reverse"] or 0))
                base = value = float(row["rps_delta"])
                seen, prev = set(), 1.0
                if not path:
                    self.assertEqual(subset, "zeros")
                    self.assertGreater(
                        float(row["zeros_min_delta"]) * float(row["zeros_max_delta"]), 0
                    )
                    continue
                for rank, w in enumerate(path, 1):
                    key = w["model"], form, w["scenario"]
                    epoch, old, new = [int(w[f]) for f in ("epoch", "old_count", "new_count")]
                    self.assertNotIn((key, epoch), seen)
                    seen.add((key, epoch))
                    self.assertEqual(int(w["rank"]), rank)
                    self.assertEqual(old, self.panel[key][2][epoch - 11])
                    self.assertNotEqual(old, new)
                    if subset == "zeros":
                        self.assertEqual(old, 0)
                    ca, cb = self.scores[key, mode, a], self.scores[key, mode, b]
                    change = (ca[new] - cb[new] - ca[old] + cb[old]) / 960
                    self.assertAlmostEqual(change, float(w["delta_change"]), places=14)
                    self.assertLessEqual(abs(change), prev + 1e-15)
                    prev = abs(change)
                    before, value = value, value + change
                self.assertGreaterEqual(before * base, 0)
                self.assertLess(value * base, 0)
                self.assertAlmostEqual(before, float(row[subset + "_delta_before"]), places=13)
                self.assertAlmostEqual(value, float(row[subset + "_delta_after"]), places=13)

    def test_precision(self):
        baseline = {(r["model"], r["scenario"]): r for r in read("split_trade_cells", SOURCE)}
        decisions = read("replacement_scores_decisions")
        self.assertEqual(len(decisions), 96)
        for r in decisions:
            original = baseline[r["model"], r["scenario"]]
            for label, method in (("tolerant", rs.BIN), ("beta", rs.BETA)):
                for field in ("choice", "tie", "misses", "delivered"):
                    self.assertEqual(r[label + "_" + field], original[method + "_" + field])
        self.assertEqual(
            sorted(int(r["delivered_change"]) for r in decisions if int(r["changed"])), [-3, 6]
        )
        policy = read("replacement_scores_policy")
        self.assertEqual(
            [
                (int(p["team_choices"]), int(p["ties"]), int(p["misses"]), int(p["delivered"]))
                for p in policy
            ],
            [(18, 3, 95, 13861), (20, 0, 95, 13864), (37, 0, 86, 13616)],
        )


if __name__ == "__main__":
    unittest.main()
