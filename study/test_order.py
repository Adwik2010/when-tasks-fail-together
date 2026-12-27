import csv
import gzip
import itertools
import math
import unittest
from fractions import Fraction as F

import numpy as np

from study import orderstudy as order
from study.files import read


class Matched(unittest.TestCase):
    def test_union(self):
        self.assertEqual(order.bound({20: 320, 30: 320}, 20), F(320, 2**20) + F(320, 2**30))
        self.assertEqual(order.bound({20: 320}, 21), 0)
        self.assertEqual(
            order.bound({20: 320}, 20, F(1, 2)), min(F(1), 320 * (F(3, 4) ** 20 + F(1, 4) ** 20))
        )
        self.assertEqual(order.bound({6: 320}, 6), 1)

    def test_arbitrary_slot_extremes(self):
        for m in range(1, 5):
            for probs in itertools.product([F(k, 4) for k in range(5)], repeat=m):
                p = sum(probs) / m
                full = math.prod(probs)
                zero = math.prod(1 - x for x in probs)
                for a in (F(1, 2), F(3, 5), F(3, 4)):
                    bad = full * (p <= a) + zero * (p > 1 - a)
                    self.assertLessEqual(bad, a**m + ((1 - a) ** m if a > F(1, 2) else 0))

    def test_repair(self):
        for token in itertools.product(range(3), repeat=6):
            X = np.array(token).reshape(2, 3)
            score = order.minimum_repairs(X, 2)[0]
            direct = min(
                sum(
                    min(
                        sum(row[i] == 2 for i in s[:k]) + sum(row[i] == 0 for i in s[k:])
                        for k in range(4)
                    )
                    for row in X
                )
                for s in itertools.permutations(range(3))
            )
            self.assertEqual(score, direct)

    def test_examples(self):
        with gzip.open("inputs/clinic/episodes_of_record.csv.gz", "rt", encoding="utf8") as f:
            index = {
                (r["model"], r["scenario"], r["formation"], r["epoch"]): int(r["joint"])
                for r in csv.DictReader(f)
                if r["set"] == "corpus_of_record" and r["mitigation"] == "none"
            }
        examples = read("tables/order_reversals.csv")
        self.assertEqual(len(examples), 7)
        for r in examples:
            k = [
                index[r[i], r["board"], r["form"], r[e]]
                for i in ("high_a", "high_b")
                for e in ("epoch_a", "epoch_b")
            ]
            n = int(r["n"])
            self.assertEqual(k, [n, 0, 0, n])
        self.assertEqual(
            sum(int(z["minimum_discordant"]) for z in read("tables/order_repairs.csv")), 3
        )
        for row in read("tables/order_bounds.csv"):
            if int(row["min_size"]) == 16:
                self.assertEqual(int(row["gap_milli"]), 128)
            if int(row["min_size"]) == 20:
                self.assertEqual(int(row["gap_milli"]), 263)

    def test_decision_counts(self):
        r = read("tables/order_zero_splits.csv")
        self.assertEqual((r[0]["binomial_zero"], r[0]["beta_binomial_zero"]), ("42", "57"))
        self.assertEqual(
            sum(int(x["extra_zeros"]) > 0 and int(x["misses_saved"]) > 0 for x in r[1:]), 195
        )
        self.assertEqual(sum(F(x["exact"]) < 0 for x in read("tables/order_product.csv")), 3)
        self.assertEqual(sum(float(x["ratio"]) < 1.5 for x in read("tables/order_aos_omit.csv")), 3)
        for population, N, r in [("released", 1020, 4.67622), ("credit_eligible", 891, 3.95303)]:
            z = next(
                x
                for x in read("tables/order_claims.csv")
                if x["population"] == population and x["arm"] == "all"
            )
            self.assertEqual(int(z["grades"]), N)
            self.assertAlmostEqual(float(z["ratio"]), r, 5)


if __name__ == "__main__":
    unittest.main()
