import unittest
from fractions import Fraction as F
from itertools import combinations_with_replacement

from .compare import calculate
from .files import read, readjs


class Check(unittest.TestCase):
    def test_validation(self):
        for r in [
            dict(T=4, Q=7),
            dict(T=2, Q=4, zero=0),
            dict(T=4, Q=8, weight=0),
            dict(T=4, Q=12),
            dict(T=4, Q=8, zero=2),
        ]:
            with self.assertRaises(ValueError):
                calculate(
                    [
                        dict({"arm": "x", "cell": "A", "n": 3, "R": 3}, **r),
                        dict(arm="y", cell="A", n=2, R=1, T=2, Q=4),
                    ]
                )

    def test_unequal_sizes(self):
        rows = [
            dict(arm="x", cell="A", n=4, R=3, T=6, Q=18),
            dict(arm="x", cell="B", n=3, R=2, T=4, Q=8, weight=2),
            dict(arm="y", cell="C", n=6, R=4, T=11, Q=45, zero=1),
        ]
        for b in calculate(rows)["intervals"]:
            t = F(b["right_inclusive"])
            m = M = F(0)
            for r in rows:
                c = []
                for y in combinations_with_replacement(range(r["n"] + 1), r["R"]):
                    if sum(y) != r["T"] or sum(k * k for k in y) != r["Q"]:
                        continue
                    if "zero" in r and y.count(0) != r["zero"]:
                        continue
                    c.append(
                        F(sum(k < r["n"] * t for k in y), r["R"])
                        * (F(-r.get("weight", 1), 3) if r["arm"] == "x" else F(1))
                    )
                m += min(c)
                M += max(c)
            assert (m, M) == (F(b["min_advantage"]), F(b["max_advantage"]))

    def test_example(self):
        z = calculate(read("tables/compare_example.csv"))
        assert z == readjs("tables/compare_example.json")
        assert len(z["intervals"]) == 132
        assert (
            sum(
                sum(x < v["n"] for x in v["counts"]) * (1 if v["arm"] == "coordinator" else -1)
                for v in z["witness"]
            )
            == 12
        )

    def test_weight_boundary(self):
        rows = read("tables/compare_example.csv")
        for wt, sgn in [(F(1, 2), 1), (F(65, 118), 0), (F(66, 118), -1)]:
            for row in rows:
                row["weight"] = wt if "sonnet" in row["cell"] else 1 - wt
            a = calculate(rows)["advantage"]
            assert (a > 0) - (a < 0) == sgn

    def test_information_mix(self):
        rows = read("tables/compare_example.csv")
        for wt, sgn in [(F(1, 2), 1), (F(3, 5), 0), (F(61, 100), -1)]:
            for row in rows:
                row["weight"] = wt if "_split" in row["cell"] else 1 - wt
            a = calculate(rows)["advantage"]
            assert (a > 0) - (a < 0) == sgn


if __name__ == "__main__":
    unittest.main()
