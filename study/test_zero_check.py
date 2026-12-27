import csv
import itertools
import math
import os
import unittest
from fractions import Fraction as F
from pathlib import Path

import numpy as np

from . import zero_check as z

SOURCE = Path(os.environ.get("ZERO_SOURCE", "."))


def table(name):
    root = Path(".") if name.startswith("zero_") else SOURCE
    with (root / "tables" / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


class HurdleTests(unittest.TestCase):
    def test_limits(self):
        for mean, zero, expected in [
            (0, 1, [1, 0, 0, 0]),
            (0.3, 0.7, [0.7, 0.3, 0, 0]),
            (0.9, 0.7, [0.7, 0, 0, 0.3]),
            (3, 0, [0, 0, 0, 1]),
        ]:
            np.testing.assert_array_equal(z.hurdle(3, mean, zero)[0], expected)
        np.testing.assert_array_equal(z.hurdle(1, 0.4, 0.6)[0], [0.6, 0.4])
        for mean, zero in [(1, 1), (0, 0), (1, 0.9), (-1, 0.5), (4, 0)]:
            with self.assertRaises(ValueError):
                z.hurdle(3, mean, zero)

    def test_exact_distributions(self):
        for n, p, zero in itertools.product(
            (2, 3, 8, 25, 30), (F(1, 7), F(1, 2), F(6, 7)), (F(0), F(3, 10), F(9, 10))
        ):
            exact = [zero] + [
                (1 - zero) * math.comb(n, j) * p**j * (1 - p) ** (n - j) / (1 - (1 - p) ** n)
                for j in range(1, n + 1)
            ]
            self.assertEqual(sum(exact), 1)
            pmf, fit = z.hurdle(n, sum(k * m for k, m in enumerate(exact)), zero)
            self.assertAlmostEqual(fit, float(p), places=13)
            np.testing.assert_allclose(pmf, list(map(float, exact)), atol=1e-13, rtol=0)

    def test_score_exact(self):
        a = z.score(np.array([0.25, 0.5, 0.25]), np.array([0, 1, 2]))
        np.testing.assert_allclose(a, [0.25, float(F(11, 48)), float(F(11, 48))])
        b = z.score(np.array([0.3, 0.3, 0.3, 0.1]), np.array([1, 2, 3]))
        self.assertAlmostEqual(b[0], 0.6)
        self.assertAlmostEqual(b[2], float(F(22, 75)))

    def test_variance_by_enumeration(self):
        for y in itertools.combinations_with_replacement(range(4), 4):
            rows = [dict(joint=i, met=i, plan_extra=0) for i in y]
            actual = z.block(3, rows)
            total = sum(y)
            upper = max(
                sum(k * (4 - k) for k in x)
                for x in itertools.product(range(5), repeat=3)
                if sum(x) == total
            )
            self.assertEqual(actual["max_ind"], float(F(upper, 108)))
            self.assertAlmostEqual(actual["observed"], np.var(np.array(y) / 3, ddof=1))


class ReproductionTests(unittest.TestCase):
    def test_archive_variances(self):
        _, eps, sizes, _, _, _ = z.archive(SOURCE)
        for r in table("clinic_cells"):
            k = r["model"], r["scenario"], r["formation"]
            result = z.block(sizes[k[1]], list(eps[k].values()))
            for metric in ("max_ind", "observed"):
                self.assertAlmostEqual(result[metric], float(r[metric]), places=13)

    def test_all_reference_intervals(self):
        ref = {
            (r["formation"], r["method"]): r
            for r in table("clinic_forecast_scores")
            if r["mode"] == "ten_shot" and r["model"] == "all"
        }
        bound = {
            (r["formation"], r["method"]): r
            for r in table("score_certificate")
            if r["mode"] == "ten_shot" and r["system"] == "all" and r["comparator"] == "bound"
        }
        matched = 0
        for r in table("zero_scores"):
            if r["stratum"] != "all" or r["method"] not in z.BASE:
                continue
            k = r["formation"], r["method"]
            metric = r["metric"]
            if r["comparator"] == "bound":
                row = bound[k]
                fields = ("score", "minus_floor", "p025", "p975")
            elif r["comparator"] == "binomial":
                row = ref[k]
                fields = (metric, metric + "_delta", metric + "_lo", metric + "_hi")
            else:
                continue
            matched += 1
            for a, b in zip(("score", "delta", "p025", "p975"), fields):
                self.assertAlmostEqual(float(r[a]), float(row[b]), places=12)
        self.assertEqual(matched, 14)

    def test_weighted_strata(self):
        cells = table("zero_cells")
        weights = table("zero_weights")
        self.assertEqual(len(weights), 10000)
        self.assertEqual(len(cells), 192)
        for f in z.FORMATIONS:
            group = [r for r in cells if r["formation"] == f]
            for s in z.STRATA:
                sub = [r for r in group if s in ("all", r["stratum"])]
                field = "weight" if s == "all" else "within_stratum_weight"
                self.assertAlmostEqual(sum(float(r[field]) for r in sub), 1.0)
                r = next(
                    x
                    for x in table("zero_scores")
                    if x["formation"] == f
                    and x["stratum"] == s
                    and x["method"] == "empirical"
                    and x["comparator"] == "bound"
                )
                rows = [
                    (c["mechanism"], float(c["empirical_rps"]) - float(c["bound_rps"])) for c in sub
                ]
                den = {m: sum(k == m for k, v in rows) for m in {k for k, v in rows}}
                num = {m: sum(v for k, v in rows if k == m) for m in den}
                values = []
                for w in weights:
                    count = sum(int(w[m]) * den[m] for m in den)
                    if count:
                        values.append(sum(int(w[m]) * num[m] for m in den) / count)
                self.assertEqual(len(values) + int(r["n_boot_omitted"]), 10000)
                self.assertEqual(
                    int(r["n_boot_omitted"]), 57 if (f, s) == ("team", "any_zero") else 0
                )
                for a, b in zip(np.quantile(values, [0.025, 0.975]), ("p025", "p975")):
                    self.assertAlmostEqual(a, float(r[b]), places=12)

    def test_paired_events(self):
        rows = table("zero_decisions")
        self.assertEqual(len(rows), 96)
        for r in table("zero_policy"):
            m, ref = r["method"], r["comparator"]
            group = [c for c in rows if r["stratum"] in ("all", c["stratum"])]

            def events(method):
                return sum(int(c[c[method + "_chosen"] + "_events"]) for c in group)

            change = events(m) - events(ref)
            self.assertEqual(change, int(r["event_change"]))
            self.assertEqual(int(r["switches"]), int(r["to_team"]) + int(r["to_coordinator"]))
            self.assertAlmostEqual(change / (10 * len(group)), float(r["loss_delta"]))
            self.assertAlmostEqual(
                float(r["loss_delta"]), float(r["regret"]) - float(r["ref_regret"])
            )
            self.assertGreaterEqual(float(r["regret"]), 0)


if __name__ == "__main__":
    unittest.main()
