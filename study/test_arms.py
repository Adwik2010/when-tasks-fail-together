import csv
import gzip
import os
import unittest
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
from pathlib import Path

if __package__:
    from . import arms
else:
    import arms

SRC = Path(os.environ.get("ARMS_SOURCE", "."))
OUT = Path(os.environ.get("ARMS_OUTPUT", "."))
MIT, SIL = "mitigations_e1_10", "silent_e1_5"
MODES = ("mean", "moments", "with_zero")
FLOORS = {"zero": F(1, 30), "half": F(1, 2), "p80": F(4, 5), "p100": F(1)}


def read(name):
    with (OUT / "tables" / ("arm_" + name + ".csv")).open("r", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def ints(s):
    return list(map(int, s.split()))


def idx(x):
    return x["cohort"], x["arm"], x["model"], x["scenario"]


def group(x):
    return x["cohort"], x["model"], x["variant"]


def reference():
    groups = defaultdict(dict)
    with gzip.open(
        SRC / "inputs/clinic/episodes_of_record.csv.gz", "rt", encoding="utf8", newline=""
    ) as f:
        for x in csv.DictReader(f):
            if x["model"] not in ("claude-opus-5", "claude-sonnet-5"):
                continue
            if x["formation"] == "team_silent":
                a = "silent"
            elif x["mitigation"] == "none":
                a = x["formation"]
            else:
                a = x["mitigation"]
            e = int(x["epoch"])
            for cohort, end in ((MIT, 10), (SIL, 5)):
                if e > end or x["set"] not in ("corpus_of_record", cohort):
                    continue
                k = (cohort, a, x["model"], x["scenario"])
                if e in groups[k]:
                    raise ValueError("duplicate morning")
                groups[k][e] = (int(x["joint"]), int(x["n_contests"]), x["source"])
    return groups


def layout(n, k, cycle):
    cols = [0] * n
    start = 0
    for y in k:
        for j in range(y):
            cols[(start + j) % n] += 1
        start = start + y if cycle else 0
    R = len(k)
    return F(sum(v * (R - v) for v in cols), n * n * R * (R - 1))


def alternative_sets(n, R, h, rows, fixed_zero):
    base = R + 1
    dp = [[0] * (n * R + 1) for _ in range(R + 1)]
    dp[0][0] = 1
    for k in range(int(fixed_zero), n + 1):
        shift = k * (k - 1) // 2 * base + (k < h)
        for i in range(1, R + 1):
            for t in range((i - 1) * k + 1):
                dp[i][t + k] |= dp[i - 1][t] << shift
    for row in rows:
        z = int(row["zero"]) if fixed_zero else 0
        tri = (int(row["Q"]) - int(row["T"])) // 2
        possible = dp[R - z][int(row["T"])] >> (tri * base)
        yield row, [j + z for j in range(R - z + 1) if possible >> j & 1]


class OfflineAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = reference()
        cls.cells = {idx(x): x for x in read("cells")}
        cls.witnesses = read("witness")
        cls.summary = {(group(x), x["arm"]): x for x in read("summary")}

    def test_support_and_provenance(self):
        self.assertEqual(set(self.raw), set(self.cells))
        self.assertEqual(Counter(k[0] for k in self.raw), {MIT: 240, SIL: 144})
        sources = Counter()
        for k, vals in self.raw.items():
            x = self.cells[k]
            R = 10 if k[0] == MIT else 5
            self.assertEqual(sorted(vals), list(range(1, R + 1)))
            self.assertEqual(int(x["R"]), R)
            self.assertEqual(int(x["plan_extra"]), 0)
            self.assertEqual(x["instrument"], "hero" if k[1] == "coordinator" else "standard")
            self.assertEqual(ints(x["counts"]), [vals[e][0] for e in sorted(vals)])
            self.assertEqual({int(x["n"])}, {v[1] for v in vals.values()})
            self.assertEqual(x["sources_by_epoch"].split(), [vals[e][2] for e in sorted(vals)])
            sources.update((k[0], k[1], k[2], v[2]) for v in vals.values())
        self.assertEqual(
            sources,
            {
                (x["cohort"], x["arm"], x["model"], x["source"]): int(x["mornings"])
                for x in read("sources")
            },
        )

    def test_reject_invalid_support(self):
        raw, ref = arms.read(SRC)
        x = next(v for v in raw if v["set"] == MIT)
        for field, value in (
            ("epoch", 99),
            ("instrument", "hero"),
            ("source", "original_keep"),
            ("joint", -1),
            ("n_contests", 100),
        ):
            with self.subTest(field=field):
                broken = [dict(v, **{field: value}) if v is x else v for v in raw]
                with self.assertRaises(ValueError):
                    arms.matched(broken, ref, MIT, 10, arms.ARMS)
        for broken in (raw + [x], [v for v in raw if v is not x]):
            with self.assertRaises(ValueError):
                arms.matched(broken, ref, MIT, 10, arms.ARMS)

    def test_variance_witnesses(self):
        values = {}
        for key, x in self.cells.items():
            n, k = int(x["n"]), ints(x["counts"])
            m = F(sum(k), len(k) * n)
            A = sum((F(y, n) - m) ** 2 for y in k) / (len(k) - 1)
            lo, hi = layout(n, k, False), layout(n, k, True)
            values[key] = dict(mean=m, A=A, B_lo=lo, B_hi=hi)
            for field, expected in values[key].items():
                self.assertAlmostEqual(float(x[field]), float(expected), places=14)
            if hi == 0:
                self.assertEqual((x["ratio_lo"], x["ratio_hi"]), ("", ""))
            elif lo == 0:
                self.assertEqual(float(x["ratio_hi"]), 0.0)
        for ((cohort, model, variant), a), x in self.summary.items():
            subset = [
                v
                for (c, b, m, s), v in values.items()
                if c == cohort
                and a == b
                and model in ("both", m)
                and variant in ("both", s.split("_")[-1])
            ]
            means = {f: sum(r[f] for r in subset) / len(subset) for f in values[next(iter(values))]}
            means["ratio_lo"] = means["A"] / means["B_hi"]
            means["ratio_hi"] = means["A"] / means["B_lo"]
            for field, value in means.items():
                self.assertAlmostEqual(float(x[field]), float(value), places=13)

    def test_binary_matrix_extrema(self):
        for n, R in [(2, 4), (3, 3)]:
            by_sum = defaultdict(set)
            for rows in product(tuple(product((0, 1), repeat=n)), repeat=R):
                k = tuple(map(sum, rows))
                cols = list(map(sum, zip(*rows)))
                by_sum[k].add(F(sum(v * (R - v) for v in cols), R * (R - 1) * n * n))
            for k, possibilities in by_sum.items():
                _, lo, hi = arms.variance(n, k)
                self.assertEqual((lo, hi), (min(possibilities), max(possibilities)))

    def test_exhaustive_integer_support(self):
        for n, R in ((3, 4), (4, 4), (5, 5)):
            histories = list(combinations_with_replacement(range(n + 1), R))
            for h in range(1, n + 1):
                upper = arms.encode_parts(R, range(h, n + 1), n)
                for mode in MODES:
                    lower = arms.encode_parts(R, range(int(mode == "with_zero"), h))
                    groups = defaultdict(set)
                    for k in histories:
                        q = sum(v * v for v in k) if mode != "mean" else 0
                        z = k.count(0) if mode == "with_zero" else 0
                        groups[sum(k), q, z].add(sum(v < h for v in k))
                    for (t, q, z), options in groups.items():
                        actual, _, _ = arms.attainable(n, R, h, t, q, z, lower, upper, mode)
                        self.assertEqual(set(actual), options)

    def test_witnesses_and_independent_dp(self):
        self.assertEqual(len(self.witnesses), 6688)
        by_cutoff = defaultdict(list)
        for row in self.witnesses:
            n, R, h = (int(row[f]) for f in ("n", "R", "h"))
            by_cutoff[n, R, h].append(row)
            observed = ints(self.cells[idx(row)]["counts"])
            self.assertEqual(sum(v < h for v in observed), int(row["recorded"]))
            for schema in MODES:
                options = ints(row[schema + "_possible"])
                self.assertIn(int(row["recorded"]), options)
                for side, expected in (("lo", min(options)), ("hi", max(options))):
                    k = ints(row[schema + "_witness_" + side])
                    self.assertEqual(
                        (len(k), sum(k), sum(v < h for v in k)), (R, sum(observed), expected)
                    )
                    self.assertTrue(0 <= min(k) <= max(k) <= n)
                    if schema != "mean":
                        self.assertEqual(sum(v * v for v in k), sum(v * v for v in observed))
                    if schema == "with_zero":
                        self.assertEqual(k.count(0), observed.count(0))
        self.assertEqual(
            sum(len(y) for (n, R, h), y in by_cutoff.items() if h == (n + 1) // 2), 384
        )
        for (n, R, h), rows in by_cutoff.items():
            for fixed in (False, True):
                field = "with_zero_possible" if fixed else "moments_possible"
                for row, possible in alternative_sets(n, R, h, rows, fixed):
                    self.assertEqual(ints(row[field]), possible)

    def test_all_thresholds_and_intervals(self):
        freqs = defaultdict(Counter)
        for (cohort, a, m, s), epochs in self.raw.items():
            for model, variant in product((m, "both"), (s.split("_")[-1], "both")):
                freqs[(cohort, model, variant), a].update(F(k, n) for k, n, _ in epochs.values())
        floors = {}
        for row in read("floors"):
            t = F(row["right_closed"])
            key = group(row), row["arm"]
            observed = sum(v for f, v in freqs[key].items() if f < t)
            self.assertEqual(int(row["recorded"]), observed)
            floors[key, t] = row
        self.assertEqual(len(floors), 72 * 132)
        ranges = defaultdict(list)
        for x in read("intervals"):
            ranges[group(x), x["arm"], x["reference"], x["schema"]].append(
                (F(x["left_open"]), F(x["right_closed"]), x["ordering"])
            )
        for seq in ranges.values():
            self.assertEqual((seq[0][0], seq[-1][1]), (0, 1))
            for left, right in zip(seq, seq[1:]):
                self.assertEqual(left[1], right[0])
                self.assertNotEqual(left[2], right[2])
        for x in read("comparisons"):
            g, a, b = group(x), x["arm"], x["reference"]
            t = F(x["right_closed"])
            y, z = floors[(g, a), t], floors[(g, b), t]
            gap = int(y["recorded"]) - int(z["recorded"])
            self.assertEqual(int(x["gap"]), gap)
            self.assertEqual(
                int(x["higher_mean_more_misses"]), int(float(x["mean_diff"]) * gap > 0)
            )
            for mode in ("recorded", *MODES):
                status = [label for l, r, label in ranges[g, a, b, mode] if l < t <= r]
                lo, hi = (
                    (gap, gap)
                    if mode == "recorded"
                    else (
                        int(y[mode + "_lo"]) - int(z[mode + "_hi"]),
                        int(y[mode + "_hi"]) - int(z[mode + "_lo"]),
                    )
                )
                expected = (
                    "equal"
                    if lo == hi == 0
                    else "more"
                    if lo > 0
                    else "fewer"
                    if hi < 0
                    else "more_or_equal"
                    if lo == 0
                    else "fewer_or_equal"
                    if hi == 0
                    else "either"
                )
                self.assertEqual(status, [expected])
                self.assertEqual(expected, x[mode + "_ordering"])

    def test_aggregate_sets_and_pairs(self):
        options = defaultdict(list)
        for row in self.witnesses:
            n, h = int(row["n"]), int(row["h"])
            c, a, model, scenario = idx(row)
            for target, t in FLOORS.items():
                if h - 1 < n * t <= h:
                    for m, v in product((model, "both"), (scenario.rsplit("_", 1)[1], "both")):
                        options[(c, m, v), a, target].append(row)
        for x in read("attainable"):
            g, a, target, mode = group(x), x["arm"], x["target"], x["schema"]
            possible = {0}
            for u in options[g, a, target]:
                possible = {p + q for p in possible for q in ints(u[mode + "_possible"])}
            self.assertEqual(sorted(possible), ints(x["attainable"]))
            self.assertIn(int(x["recorded"]), possible)
        for row in read("pairs"):
            g, a, b = group(row), row["arm"], row["reference"]
            for target, t in FLOORS.items():
                observed = Counter()
                for (c, arm, m, s), epochs in self.raw.items():
                    if (
                        arm != a
                        or g[0] != c
                        or g[1] not in (m, "both")
                        or g[2] not in ("both", s.rsplit("_", 1)[1])
                    ):
                        continue
                    for e, (u, n, _) in epochs.items():
                        v = self.raw[c, b, m, s][e][0]
                        observed[u < t * n, v < t * n] += 1
                for label, pair in zip(
                    ("both", "arm_only", "reference_only", "neither"),
                    ((1, 1), (1, 0), (0, 1), (0, 0)),
                ):
                    self.assertEqual(int(row[target + "_" + label]), observed[pair])


if __name__ == "__main__":
    unittest.main(verbosity=2)
