import unittest
from collections import Counter, defaultdict
from itertools import combinations_with_replacement, product

if __package__:
    from . import atlas
else:
    import atlas


def balanced(runs, n):
    cursor = 0
    rows = []
    for count in runs:
        row = [0] * n
        for _ in range(count):
            row[cursor % n] = 1
            cursor += 1
        rows.append(row)
    return rows


def moments(x):
    return sum(x), sum(a * a for a in x)


def margins(rows):
    return tuple(map(sum, zip(*rows)))


class AtlasChecks(unittest.TestCase):
    def test_common_balanced_margins(self):
        for r, n in [(3, 4), (4, 3), (4, 10), (5, 12)]:
            for x in combinations_with_replacement(range(n + 1), r):
                rows = balanced(x, n)
                self.assertEqual(tuple(map(sum, rows)), x)
                lo, extra = divmod(sum(x), n)
                self.assertEqual(margins(rows), (lo + 1,) * extra + (lo,) * (n - extra))

        x = (0, 1, 9, 28, 29, 30, 30)
        rows = balanced(x, 30)
        self.assertEqual(tuple(map(sum, rows)), x)
        self.assertEqual(margins(rows), (5,) * 7 + (4,) * 23)

    def test_all_margin_vectors(self):
        for r, n in [(2, 3), (3, 4), (4, 3), (4, 4)]:
            by_margins, by_both = defaultdict(set), defaultdict(set)
            for bits in product((0, 1), repeat=r * n):
                matrix = [bits[i : i + n] for i in range(0, r * n, n)]
                x = tuple(sorted(map(sum, matrix)))
                c = margins(matrix)
                by_margins[c].add(x)
                by_both[c, moments(x)[1]].add(x)
            (row,) = atlas.atlas_rows((r,), (n,))
            self.assertEqual(row["max_histograms_T"], max(map(len, by_margins.values())))
            self.assertEqual(row["max_histograms_TQ"], max(map(len, by_both.values())))
            for c, xs in by_margins.items():
                lo, extra = divmod(sum(c), n)
                self.assertLessEqual(xs, by_margins[(lo + 1,) * extra + (lo,) * (n - extra)])

    def test_every_coefficient_up_to_five_repeats(self):
        for r, n, state, offsets in atlas._dp((3, 4, 5), (10, 20, 30)):
            expected = Counter(map(moments, combinations_with_replacement(range(n + 1), r)))
            actual = {
                (t, t + 2 * (offsets[t] + j)): count
                for t in range(n * r + 1)
                for j, count in enumerate(atlas._counts(state[t]))
                if count
            }
            self.assertEqual(dict(expected), actual)

    def test_full_grid_complement_and_polynomial(self):
        m = (1 << 64) - 49
        for r, n, state, offsets in atlas._dp(atlas.REPEATS, atlas.SLOTS):
            row = state[: r * n + 1]
            self.assertEqual(row, row[::-1])
            expected = [1] * (r + 1)
            for k in range(1, n + 1):
                factor = pow(37, k, m) * pow(7, k * k, m) % m
                for j in range(1, r + 1):
                    expected[j] = (expected[j] + factor * expected[j - 1]) % m
            value = (
                sum(
                    (cell % m) * pow(37, t, m) * pow(7, t + 2 * offsets[t], m)
                    for t, cell in enumerate(row)
                )
                % m
            )
            self.assertEqual(value, expected[r])

    def test_explicit_witnesses(self):
        cases = {
            (3, 10): [(0, 3, 3), (1, 1, 4)],
            (3, 20): [(0, 11, 13), (1, 8, 15), (3, 5, 16)],
            (3, 30): [(0, 16, 17), (1, 12, 20), (2, 10, 21), (5, 6, 22)],
            (4, 10): [(0, 6, 6, 6), (1, 3, 7, 7), (2, 2, 6, 8), (3, 3, 3, 9)],
        }
        for (r, n), xs in cases.items():
            (row,) = atlas.atlas_rows((r,), (n,))
            self.assertEqual(
                {moments(x) for x in xs}, {(row["witness_T_for_TQ"], row["witness_Q_for_TQ"])}
            )
            self.assertEqual(len({margins(balanced(x, n)) for x in xs}), 1)
            self.assertEqual(len(set(xs)), row["max_histograms_TQ"])


if __name__ == "__main__":
    unittest.main()
