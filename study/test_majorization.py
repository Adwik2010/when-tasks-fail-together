from collections import Counter
from fractions import Fraction
from itertools import combinations
from itertools import combinations_with_replacement as multisets
from math import comb, factorial, prod


def dominates(x, y):
    return all(sum(x[:i]) <= sum(y[:i]) for i in range(1, len(x)))


def upper_sets(states):
    masks = [0]

    for i, x in enumerate(states):
        above = sum(1 << j for j, y in enumerate(states[:i]) if dominates(y, x))
        masks += [m | (1 << i) for m in masks if m & above == above]
    return masks


def distribution_numerators(ps):
    w = [1]
    for p in ps:
        w = [(4 - p) * a + p * b for a, b in zip(w + [0], [0] + w)]
    return w


def orbit(x):
    return factorial(len(x)) // prod(factorial(m) for m in Counter(x).values())


def mass(mask, weights):
    return sum(w for i, w in enumerate(weights) if (mask >> i) & 1)


def check_masking(n, stats):
    def probs(exponents):
        odds = [Fraction(2) ** e for e in exponents]
        return [o / (1 + o) for o in odds]

    def pmf(values):
        out = [1]
        for p in values:
            out = [(1 - p) * a + p * b for a, b in zip(out + [0], [0] + out)]
        return out

    low = probs(range(-n, n, 2))
    high = probs(range(2 - n, n + 2, 2))
    fixed = probs(list(range(2 - n, n, 2)) + [0])
    assert len(low) == len(high) == len(fixed) == n
    mixture = [(a + b) / 2 for a, b in zip(pmf(low), pmf(high))]
    assert mixture == pmf(fixed)
    for i, j in combinations(range(n), 2):
        cov = (low[i] * low[j] + high[i] * high[j]) / 2
        cov -= (low[i] + high[i]) * (low[j] + high[j]) / 4
        assert cov > 0
        if n == 2:
            assert cov == Fraction(9, 400)
            assert mixture == [Fraction(1, 4), Fraction(1, 2), Fraction(1, 4)]
        stats["positive_masked_covariances"] += 1
    stats["identical_count_laws"] += 1


def check(n, r, stats):
    by_total = [[] for _ in range(n * r + 1)]
    for x in multisets(range(n + 1), r):
        by_total[sum(x)].append(x)
    laws = [(ps, distribution_numerators(ps)) for ps in multisets(range(5), n)]

    mixtures = [
        (
            (p, q),
            [comb(n, k) * sum(a**k * (4 - a) ** (n - k) for a in (p, q)) for k in range(n + 1)],
        )
        for p, q in combinations(range(5), 2)
    ]
    for t, states in enumerate(by_total):
        stats["slices"] += 1
        masks = upper_sets(states)
        stats["upper_sets"] += len(masks)
        indexes = {x: i for i, x in enumerate(states)}
        mult = [orbit(x) for x in states]
        base = [m * prod(comb(n, k) for k in x) for m, x in zip(mult, states)]
        total = sum(base)
        assert total == comb(n * r, t)
        base_mass = {a: mass(a, base) for a in masks}
        for i, a in enumerate(masks):
            for b in masks[: i + 1]:
                assert base_mass[a & b] * total >= base_mass[a] * base_mass[b]
                stats["association_checks"] += 1

        weights = (
            [1] * (n + 1),
            [1 + k for k in range(n + 1)],
            [3 ** (k * (n - k)) for k in range(n + 1)],
        )
        for w in weights:
            mass_by_state = [m * prod(w[k] for k in x) for m, x in zip(mult, states)]
            normalizer = sum(mass_by_state)
            events = {a: mass(a, mass_by_state) for a in masks}
            for i, a in enumerate(masks):
                for b in masks[: i + 1]:
                    assert events[a & b] * normalizer >= events[a] * events[b]
                    stats["other_association_checks"] += 1
        for ps, w in laws:
            tilted = [m * prod(w[k] for k in x) for m, x in zip(mult, states)]
            normalizer = sum(tilted)
            if normalizer == 0:
                continue
            stats["feasible_vector_slices"] += 1
            for a in masks:
                gap = base_mass[a] * normalizer - mass(a, tilted) * total
                assert gap >= 0, (n, r, t, ps, a)
                if ps[0] == ps[-1]:
                    assert gap == 0
                if 0 < ps[0] < ps[-1] < 4 and 0 < base_mass[a] < total:
                    assert gap > 0
                stats["tail_checks"] += 1
                stats["strict_tails"] += gap > 0
        for (p, q), w in mixtures:
            tilted = [m * prod(w[k] for k in x) for m, x in zip(mult, states)]
            normalizer = sum(tilted)
            if normalizer == 0:
                continue
            for a in masks:
                gap = mass(a, tilted) * total - base_mass[a] * normalizer
                assert gap >= 0, (n, r, t, p, q, a)
                if 0 < p < q < 4 and 0 < base_mass[a] < total:
                    assert gap > 0
                stats["mixture_tail_checks"] += 1
                stats["strict_mixture_tails"] += gap > 0
        if t == 0:
            continue
        parents = by_total[t - 1]
        edges = []
        for x in parents:
            counts = Counter()
            for i, k in enumerate(x):
                if k < n:
                    z = tuple(sorted(x[:i] + (k + 1,) + x[i + 1 :]))
                    counts[indexes[z]] += n - k
            assert sum(counts.values()) == n * r - t + 1
            assert all(
                dominates(states[i], states[j]) or dominates(states[j], states[i])
                for i in counts
                for j in counts
            )
            edges.append(counts)
        comparable = [
            (i, j)
            for j, y in enumerate(parents)
            for i, x in enumerate(parents[:j])
            if dominates(x, y)
        ]
        for a in masks:
            expectations = [sum(v for i, v in c.items() if (a >> i) & 1) for c in edges]
            for i, j in comparable:
                assert expectations[i] >= expectations[j]
                stats["kernel_checks"] += 1


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    stats = Counter()
    for n in range(1, 6):
        for r in range(1, 6):
            check(n, r, stats)
    for n in range(2, 13):
        check_masking(n, stats)
    print(dict(stats))
