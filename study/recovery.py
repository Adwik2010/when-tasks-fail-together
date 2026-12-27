from collections import defaultdict
from fractions import Fraction
from itertools import combinations_with_replacement
from math import comb

from .files import put, read


def empty(r):
    return [{0: 1}] + [{} for _ in range(r)]


def add(M, k, q):
    for j in range(1, len(M)):
        z = M[j]
        for a, v in M[j - 1].items():
            z[a + k] = z.get(a + k, 0) | (v << q)


def extract(M, count, s, q, values):
    result = []
    for j in range(count, 0, -1):
        for a, b in values:
            if q >= b and (M[j - 1].get(s - a, 0) >> (q - b)) & 1:
                result.append(a)
                s -= a
                q -= b
                break
        else:
            raise AssertionError("unrealizable subproblem")
    assert s == q == 0
    return result


def compatible(n, h, r, T, Q, low, high, z=0, positive=False):
    hits = {}
    for i in range(r - z + 1):
        j = r - z - i

        offset = j * n * n - Q
        for a, bits in low[i].items():
            if T - a < j * h or T - a > j * n:
                continue
            rev = high[j].get(T - a, 0)
            both = bits & (rev >> offset if offset >= 0 else rev << (-offset))
            if both:
                b = (both & -both).bit_length() - 1
                hits[i + z] = (a, b)
                break
    assert hits

    def witness(m):
        a, b = hits[m]
        j = r - m
        vals = (
            [0] * z
            + extract(low, m - z, a, b, [(i, i * i) for i in range(int(positive), h)])
            + extract(
                high, j, T - a, j * n * n - Q + b, [(i, n * n - i * i) for i in range(h, n + 1)]
            )
        )
        assert len(vals) == r and sum(vals) == T and sum(x * x for x in vals) == Q
        assert sum(k < h for k in vals) == m
        return sorted(vals)

    return sorted(hits), witness(min(hits)), witness(max(hits))


def grid(n, r):
    lo = empty(r)
    positive = empty(r)
    for h in range(1, n + 1):
        add(lo, h - 1, (h - 1) ** 2)
        if h > 1:
            add(positive, h - 1, (h - 1) ** 2)
        hi = empty(r)
        for k in range(h, n + 1):
            add(hi, k, n * n - k * k)
        yield h, lo, positive, hi


def test():
    from collections import defaultdict

    for n, r in [(3, 6), (4, 5), (5, 7), (7, 4)]:
        for h, lo, pos, hi in grid(n, r):
            for zknown in (False, True):
                valid = defaultdict(set)
                for v in combinations_with_replacement(range(n + 1), r):
                    valid[sum(v), sum(i * i for i in v), v.count(0) if zknown else 0].add(
                        sum(i < h for i in v)
                    )
                for (t, q, z), hits in valid.items():
                    f, a, b = compatible(n, h, r, t, q, pos if zknown else lo, hi, z, zknown)
                    assert hits == set(f)
                    if zknown:
                        assert a.count(0) == b.count(0) == z


def run():
    test()
    samples = defaultdict(list)
    for c in read("tables/clinic_cells.csv"):
        samples[int(c["n"])].append(c)
    out = []
    curves = defaultdict(dict)

    def stringify(ks):
        return " ".join(map(str, ks))

    endpoints = set()
    for n, cells in sorted(samples.items()):
        assert len(cells) == 16
        for h, lo, pos, hi in grid(n, 20):
            endpoints.add(Fraction(h, n))
            for c in cells:
                k = list(map(int, c["counts"].split()))
                assert len(k) == 20 and int(c["T"]) == sum(k)
                base = {i: c[i] for i in ("formation", "model", "scenario", "mechanism", "variant")}
                z = k.count(0)
                t = sum(k)
                q = sum(i * i for i in k)
                miss = sum(i < h for i in k)
                row = dict(
                    **base,
                    n=n,
                    h=h,
                    total=t,
                    squares=q,
                    zero=z,
                    observed=miss,
                    bits_sufficient=(comb(n + 20, 20) - 1).bit_length(),
                )
                for mode, l in [("moments", lo), ("with_zero", pos)]:
                    take = mode == "with_zero"
                    hits, vmin, vmax = compatible(n, h, 20, t, q, l, hi, z if take else 0, take)
                    assert miss in hits
                    if take:
                        assert vmin.count(0) == vmax.count(0) == z
                    row.update(
                        {
                            mode + "_lo": min(hits),
                            mode + "_hi": max(hits),
                            mode + "_possible": stringify(hits),
                            mode + "_witness_lo": stringify(vmin),
                            mode + "_witness_hi": stringify(vmax),
                        }
                    )
                assert (
                    row["moments_lo"]
                    <= row["with_zero_lo"]
                    <= miss
                    <= row["with_zero_hi"]
                    <= row["moments_hi"]
                )
                curves[c["formation"], c["model"], c["scenario"], n][h] = row
                out.append(row)
    assert len(curves) == 192
    put("tables/recovery_witness.csv", out)
    ranks = []
    for t in sorted(endpoints):
        outrow = dict(endpoint=str(t), floor=float(t))
        for arm in ["coordinator", "team"]:
            arr = [
                u[-(-t.numerator * n // t.denominator)]
                for (a, _, _, n), u in curves.items()
                if a == arm
            ]
            assert len(arr) == 96
            for k in ["observed", "moments_lo", "moments_hi", "with_zero_lo", "with_zero_hi"]:
                outrow[arm + "_" + k] = sum(row[k] for row in arr)
            for m in ["moments", "with_zero"]:
                outrow[arm + "_" + m + "_ambiguous"] = sum(
                    row[m + "_lo"] != row[m + "_hi"] for row in arr
                )
        outrow["recorded"] = outrow["coordinator_observed"] - outrow["team_observed"]
        for m in ["moments", "with_zero"]:
            outrow[m + "_lo"] = outrow["coordinator_" + m + "_lo"] - outrow["team_" + m + "_hi"]
            outrow[m + "_hi"] = outrow["coordinator_" + m + "_hi"] - outrow["team_" + m + "_lo"]
            assert outrow[m + "_lo"] <= outrow["recorded"] <= outrow[m + "_hi"]
        ranks.append(outrow)
    put("tables/recovery_floors.csv", ranks)
    summary = []
    for m in ["recorded", "moments", "with_zero"]:
        left = Fraction()
        for row in ranks:
            right = Fraction(row["endpoint"])
            lo, hi = (row[m], row[m]) if m == "recorded" else (row[m + "_lo"], row[m + "_hi"])
            winner = "coordinator" if hi < 0 else "team" if lo > 0 else "unresolved"
            if (
                summary
                and summary[-1]["information"] == m
                and summary[-1]["fewer_misses"] == winner
            ):
                summary[-1]["to_inclusive"] = str(right)
            else:
                summary.append(
                    dict(
                        information=m,
                        from_exclusive=str(left),
                        to_inclusive=str(right),
                        fewer_misses=winner,
                    )
                )
            left = right
    put("tables/recovery_summary.csv", summary)
    print("Exact integer audit", len(out), len(ranks), summary)


if __name__ == "__main__":
    run()
