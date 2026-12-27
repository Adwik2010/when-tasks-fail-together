from itertools import combinations_with_replacement
from math import comb, prod
from pathlib import Path

from .files import put, read, save


def pack(card, ranks):
    size = 1
    z = 0
    for c, x in zip(card, ranks, strict=True):
        assert 0 <= x < c
        z = z * c + x
        size *= c
    return z.to_bytes(((size - 1).bit_length() + 7) // 8, byteorder="big")


def unpack(card, data):
    v = int.from_bytes(data, byteorder="big")
    out = []
    if v >= prod(card):
        raise ValueError("Unused codeword")
    for c in reversed(card):
        v, y = divmod(v, c)
        out.append(y)
    return out[::-1]


def encode(k):
    return sum(comb(a + i - 1, i) for i, a in enumerate(sorted(k), 1))


def decode(n, r, z):
    if z < 0 or z >= comb(n + r, r):
        raise ValueError("Invalid code")
    k = []
    for i in range(r, 0, -1):
        while comb(n + i - 1, i) > z:
            n -= 1
        z -= comb(n + i - 1, i)
        k.append(n)
    assert not z
    return k[::-1]


def conditional(dims, rows, known_zero, provided=None):
    shift = int(known_zero)
    if provided is None:
        runs = list(map(len, rows))
    else:
        runs = [int(c["R"]) for c in rows]
    nmax = max(dims) - shift
    rmax = max(runs)
    width = comb(nmax + rmax, rmax).bit_length()
    mask = (1 << width) - 1
    m = len(rows)
    sizes = [None] * m
    ranks = [0] * m
    dp = [[0] * (i * nmax + 1) for i in range(rmax + 1)]
    dp[0][0] = 1

    def count(i, t, q):
        if t < 0 or t > i * nmax or q < 0:
            return 0
        return (dp[i][t] >> (width * q)) & mask

    def modify(k, undo):
        sh = width * (k * (k - 1) // 2)
        for i in range(rmax, 0, -1) if undo else range(1, rmax + 1):
            ans, sub = dp[i], dp[i - 1]
            if undo:
                for t in range((i - 1) * k + 1):
                    ans[t + k] -= sub[t] << sh
            else:
                for t in range((i - 1) * k + 1):
                    ans[t + k] += sub[t] << sh

    headers = []
    queries = [[] for _ in range(nmax + 1)]
    for j, x in enumerate(rows):
        if provided is not None:
            i = runs[j] - (int(x["zero"]) if shift else 0)
            t = int(x["T"]) - i * shift
            q = int(x["Q"]) - shift * (2 * t + i)
            headers.append([i, t, (q - t) // 2])
            continue
        y = sorted(v - shift for v in x if v >= shift)
        headers.append([len(y), sum(y), sum(v * (v - 1) // 2 for v in y)])
        t = q = 0
        for i, v in enumerate(y, 1):
            t += v
            q += v * (v - 1) // 2
            queries[v].append((j, i, t, q))
    for h in range(nmax + 1):
        for j, i, t, q in queries[h]:
            ranks[j] += count(i, t, q)
        modify(h, False)
        for j, n in enumerate(dims):
            if h == n - shift:
                sizes[j] = count(*headers[j])
    payload = pack(sizes, ranks) if provided is None else provided
    inv = unpack(sizes, payload)

    decoded = [[] for _ in rows]
    for h in range(nmax, -1, -1):
        modify(h, True)
        for j, n in enumerate(dims):
            if h > n - shift:
                continue
            i, t, q = headers[j]
            while i and inv[j] >= count(i, t, q):
                inv[j] -= count(i, t, q)
                i -= 1
                t -= h
                q -= h * (h - 1) // 2
                decoded[j].append(h + shift)
            headers[j] = [i, t, q]
    for j, x in enumerate(rows):
        assert headers[j] == [0, 0, 0] and inv[j] == 0
        v = decoded[j][::-1]
        decoded[j] = [0] * (runs[j] - len(v)) + v
        if provided is None:
            assert decoded[j] == sorted(x)
    assert all(not any(a) for a in dp[1:])
    return (sizes, ranks, payload) if provided is None else decoded


def test():
    for n in range(2, 7):
        for r in range(2, 6):
            X = list(combinations_with_replacement(range(n + 1), r))
            assert sorted(map(encode, X)) == list(range(len(X)))
            assert all(decode(n, r, encode(x)) == list(x) for x in X)
            for z in [False, True]:
                sizes, ranks, _ = conditional([n] * len(X), X, z)
                from collections import defaultdict

                groups = defaultdict(list)
                for x in X:
                    groups[sum(x), sum(v * v for v in x), x.count(0) if z else 0].append(x)
                for j, x in enumerate(X):
                    group = groups[sum(x), sum(v * v for v in x), x.count(0) if z else 0]
                    assert sizes[j] == len(group)
                    assert ranks[j] == sorted(group, key=lambda u: u[::-1]).index(x)


def run():
    test()
    d = read("tables/clinic_cells.csv")
    dims = [int(x["n"]) for x in d]
    X = [list(map(int, x["counts"].split())) for x in d]
    headers = [
        dict(formation=x["formation"], model=x["model"], scenario=x["scenario"], n=x["n"], R=x["R"])
        for x in d
    ]
    counts = [comb(n + len(x), len(x)) for x, n in zip(X, dims)]
    ids = list(map(encode, X))
    payload = pack(counts, ids)
    assert sorted(map(len, X)) == [20] * 192
    assert all(
        decode(n, len(x), i) == sorted(x) for n, x, i in zip(dims, X, unpack(counts, payload))
    )
    modes = {"dimensions": (counts, ids, payload)}
    for mode, z in [("moments", False), ("with_zero", True)]:
        modes[mode] = conditional(dims, X, z)
    summary = {}
    for mode, (counts, ids, payload) in modes.items():
        info = dict(
            fixed_bits=(prod(counts) - 1).bit_length(),
            bytes=len(payload),
            sum_bits=sum((c - 1).bit_length() for c in counts),
            ambiguous=sum(v > 1 for v in counts),
            maximum=max(counts),
        )
        print(mode, info)
        summary[mode] = info
        Path("tables/histogram_" + mode + ".bin").write_bytes(payload)
        for row, c, i in zip(headers, counts, ids):
            row[mode + "_count"] = c
            row[mode + "_rank"] = i
    put("tables/histogram_codes.csv", headers)
    put(
        "tables/histogram_headers.csv",
        [
            dict(
                formation=x["formation"],
                model=x["model"],
                scenario=x["scenario"],
                n=x["n"],
                R=x["R"],
                T=sum(k),
                Q=sum(v * v for v in k),
                zero=k.count(0),
            )
            for x, k in zip(d, X)
        ],
    )
    for kind in modes:
        assert recover(kind) == [sorted(x) for x in X]
    save("tables/histogram_size.json", summary)


def recover(kind, path=Path("tables")):
    fields = read(path / "histogram_headers.csv")
    assert kind in ("dimensions", "moments", "with_zero")
    p = (path / ("histogram_" + kind + ".bin")).read_bytes()
    dims = [int(c["n"]) for c in fields]
    if kind == "dimensions":
        sizes = [comb(n + int(c["R"]), n) for n, c in zip(dims, fields)]
        return [decode(n, int(c["R"]), i) for c, n, i in zip(fields, dims, unpack(sizes, p))]
    return conditional(dims, fields, kind == "with_zero", p)


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) == 1:
        run()
    else:
        print(json.dumps(recover(sys.argv[1])))
