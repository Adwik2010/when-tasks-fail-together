import csv
import os
import unittest
from collections import defaultdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import auxiliary as aux
else:
    import auxiliary as aux


def key(name, k, m, h):
    if name == "full":
        return tuple(k), tuple(m)
    info = dict(
        T=sum(k),
        Q=sum(i * i for i in k),
        M=tuple(m),
        S=sum(m),
        Z=k.count(0),
        D=sum(i < h for i in m),
    )
    return tuple(info[c] for c in name)


class ExactMasks(unittest.TestCase):
    def test_all_small(self):
        names = "T TD TDS TM TQ TQZ TQD TQZD TQDS TQM TQZM full".split()
        for n, r in ((1, 3), (2, 4), (3, 3), (4, 3), (5, 2)):
            arrays = list(product([(k, m) for m in range(n + 1) for k in range(m + 1)], repeat=r))
            for h in range(1, n + 1):
                expected = defaultdict(set)
                for pair in arrays:
                    k, m = zip(*pair)
                    for name in names:
                        expected[name, key(name, k, m, h)].add(sum(i < h for i in k))
                seen = set()
                for pair in arrays:
                    k, m = map(list, zip(*pair))
                    if (key("TQZM", k, m, h)) in seen:
                        continue
                    seen.add(key("TQZM", k, m, h))
                    result = aux.regimes(k, m, n, h)
                    self.assertEqual(set(names), result.keys())
                    for name, result_set in result.items():
                        signature = key(name, k, m, h)
                        self.assertEqual(
                            expected[name, signature], set(result_set), (n, r, h, name, k, m)
                        )
                        for hit, v in result_set.items():
                            x, y = aux.validate_and_pair(name, v, hit, k, m, n, h)
                            self.assertEqual(key(name, x, y, h), signature)
                            self.assertEqual((len(x), len(y)), (r, r))
                            self.assertTrue(all(0 <= a <= b <= n for a, b in zip(x, y)))
                            self.assertEqual(sum(a < h for a in x), hit)

    def test_impossible(self):
        self.assertFalse(aux.capped([0, 1, 2], 2, 4))
        self.assertFalse(aux.capped([0, 1, 2], 2, 1, 3))
        self.assertFalse(aux.capped([0, 1, 2], 2, 1, 1, 0))
        self.assertFalse(aux.both_totals(3, 4, 2, 4, 8, 2, 7, {2: [0, 0, 4]}))

    def test_discrete_support(self):
        rows = [{"possible": "0 2", "lo": 0, "hi": 2}, {"possible": "1 3", "lo": 1, "hi": 3}]
        self.assertEqual(aux.combine(rows), (1 << 1) + (1 << 3) + (1 << 5))

    def test_archive(self):
        root = Path(os.environ.get("AUXILIARY_ROOT", "."))
        if not (root / "inputs" / "clinic" / "episodes_of_record.csv.gz").is_file():
            self.skipTest("set AUXILIARY_ROOT to the packet for the data test")
        with TemporaryDirectory(dir=Path(__file__).parent) as output:
            rows = aux.run(root, Path(output))
            spans = {
                (c["information"], c["stratum"]): (c["diff_lo"], c["diff_hi"])
                for c in rows
                if c["group"] in ("pooled", "condition", "model")
            }
            self.assertEqual(spans["TQ", "all"], (-354, 33))
            self.assertEqual(spans["TQZ", "all"], (-346, -2))
            self.assertEqual(spans["TQD", "all"], (-325, -64))
            self.assertEqual(spans["TDS", "all"], (-415, -38))
            self.assertEqual(spans["TM", "all"], (-269, -114))
            self.assertEqual(spans["TQM", "all"], (-205, -135))
            self.assertEqual(spans["TQM", "assembled"], (-23, -1))
            self.assertEqual(spans["TQM", "scattered"], (-182, -134))
            self.assertEqual(spans["TQM", "claude-sonnet-5"], (-19, 5))
            self.assertEqual(spans["full", "all"], (-169, -169))
            with (Path(output) / "auxiliary_coarsening.csv").open() as f:
                pivots = [
                    c
                    for c in csv.DictReader(f)
                    if c["condition"] == "assembled"
                    and c["changed_to"] == "TQDS"
                    and c["tie_possible"] == "1"
                ]
            self.assertEqual(sorted(int(c["diff_hi"]) for c in pivots), [0, 0, 0, 0, 3])
            self.assertEqual({c["changed_formation"] for c in pivots}, {"coordinator"})
            with (Path(output) / "auxiliary_cells.csv").open() as f:
                by_key = {
                    (c["formation"], c["model"], c["scenario"], c["information"]): c
                    for c in csv.DictReader(f)
                }
            self.assertEqual(len(by_key), 192 * 12)
            for (arm, model, scenario, name), c in by_key.items():
                if name != "TQM":
                    continue
                full = by_key[arm, model, scenario, "full"]
                self.assertEqual(c["possible"], by_key[arm, model, scenario, "TQZM"]["possible"])
                for side in ("lo", "hi"):
                    self.assertEqual(c["M_" + side], full["M_lo"])
                    k = list(map(int, c["K_" + side].split()))
                    m = list(map(int, c["M_" + side].split()))
                    self.assertEqual(sum(i * i for i in k), int(full["Q"]))
                    self.assertEqual(sum(k), int(full["T"]))
                    self.assertTrue(all(0 <= u <= v <= int(c["n"]) for u, v in zip(k, m)))
                    self.assertEqual(sum(2 * u < int(c["n"]) for u in k), int(c[side]))


if __name__ == "__main__":
    unittest.main()
