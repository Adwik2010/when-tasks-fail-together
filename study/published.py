import csv
import gzip
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from .files import put, save


def prepare(root):
    path = root / "inputs/clinic"
    j = json.loads((path / "reference.json").read_bytes())
    sets = {}
    for r in csv.DictReader(gzip.open(path / "episodes_of_record.csv.gz", "rt")):
        m, f, b = r["model"], r["formation"], r["scenario"]
        if r["set"] != "corpus_of_record" or m.startswith("qwen"):
            continue
        assert r["mitigation"] == "none"
        d = sets.setdefault((m, f, b), np.zeros((2, 20), dtype=int))
        d[:, int(r["epoch"]) - 1] = [int(r["joint"]), int(r["met"])]
    a = {
        (r["model"], r["formation"], r["scenario"]): r
        for r in j["cells"]
        if r["instrument"] == "corpus_of_record"
    }
    p = {
        (r["model"], r["formation"], r["condition"]): r
        for r in j["pooled"]
        if r["instrument"] == "corpus_of_record"
    }
    assert len(sets) == 192
    return a, p, sets


def interval(x):
    return tuple(round(float(v) * 100, 2) for v in np.percentile(x, [2.5, 97.5]))


def refbounds(r):
    return r["lo"], r["hi"]


def reconstruct(a, p, sets, source=None, check=True):
    groups = sorted(set(k[:2] for k in sets))
    originals = {}
    mods = sorted(set(k[0] for k in sets))
    boards = sorted({k[2] for k in sets}, key=lambda b: (b.endswith("_split"), b))
    families = sorted(set(t.rsplit("_", 1)[0] for t in boards))
    intervals = {}
    plans = defaultdict(list)
    order = sorted(range(20), key=lambda x: "e" + str(x + 1))

    def idx(seed):
        return np.array(order)[np.random.default_rng([20260908] + seed).integers(0, 20, (2000, 20))]

    def design(indices):
        return np.array([(indices == i).sum(axis=1) for i in range(10, 20)], dtype=float).T.copy()

    for m, f in groups:
        seed = [mods.index(m), int(f == "team")]
        for b in boards:
            k = m, f, b
            new = idx(seed + [int(b.endswith("_split")), families.index(b.rsplit("_", 1)[0])])
            raw = a[k]
            x, y = sets[k]
            n = raw["n"] // 20
            assert np.all(x <= y) and np.all(y <= n) and np.all(x >= 0)
            assert int(x.sum()) == raw["joint"] and int(y.sum()) == raw["met"]
            z = x[new].sum(axis=1) / raw["n"]
            intervals[k] = interval(z)
            if check:
                assert intervals[k] == refbounds(raw), (k, intervals[k], refbounds(raw))
            originals[k] = [(new,)]
            plans[k].append((z, design(new) / raw["n"], refbounds(raw), "cell"))
        for i, cohort in enumerate(["assembled", "scattered", "both"]):
            rng = np.random.default_rng([20260908] + seed + [i, 1])
            labels = boards if i == 2 else boards[i * 12 : (i + 1) * 12]
            z = np.zeros(2000)
            parts = {}
            contrib = []
            ix = {}
            for b in labels:
                k = m, f, b
                ids = np.array(order)[rng.integers(0, 20, (2000, 20))]
                contrib.append(sets[k][0][ids].sum(axis=1) / a[k]["n"])
                ix[k] = ids
                z += contrib[-1]
                parts[k] = design(ids) / (a[k]["n"] * len(labels))
            z /= len(labels)
            k = m, f, cohort
            intervals[k] = interval(z)
            if check:
                assert intervals[k] == refbounds(p[k]), (k, intervals[k], refbounds(p[k]))
            for k, matrix in parts.items():
                originals[k].append((ix[k], contrib, labels.index(k[2])))
                plans[k].append((z, matrix, refbounds(p[m, f, cohort]), cohort))
    return plans, intervals, originals


def options():
    v = np.asarray([d for d in product([-1, 0, 1], repeat=10) if sum(d) == 0], dtype=int)
    return v


def filter_plans(plans, changes):
    for base, coeff, bounds, label in plans:
        if not len(changes):
            break
        xx = base + changes @ coeff.T
        q = np.percentile(xx, [2.5, 97.5], axis=1).T * 100
        changes = changes[np.all(abs(q - bounds) < 0.005000001, axis=1)]
    return changes


def search(root, preserve=True):
    a, p, arr = prepare(root)
    plans, ints, originals = reconstruct(a, p, arr)
    v = options()
    print("Rechecked", len(ints), len(v))
    counts = defaultdict(int)
    hits = []
    for k, (x, y) in sorted(arr.items()):
        n = a[k]["n"] // 20
        z = x[10:] + v
        h = (n + 1) // 2
        mask = (
            (z.min(1) >= 0) & (z.max(1) <= n) & (np.sort(z, axis=1) != np.sort(x[10:])).any(axis=1)
        )
        if preserve:
            mask &= ((z * z).sum(1) == sum(x[10:] ** 2)) & ((z == 0).sum(1) == (x[10:] == 0).sum())
        if not any(mask):
            continue
        counts["possible"] += int(mask.sum())
        for d in filter_plans(plans[k], v[mask]):
            t = x.copy()
            t[10:] += d
            if sum(np.maximum(t[10:], 0)) > y[10:].sum():
                continue
            b = y.copy()
            if np.any(t[10:] > y[10:]):
                b[10:] = t[10:]
                left = int(y[10:].sum() - t[10:].sum())
                for i in range(10, 20):
                    take = min(n - b[i], left)
                    b[i] += take
                    left -= take
                assert left == 0

            assert t.sum() == x.sum() and b.sum() == y.sum() and np.all(t <= b) and max(b) <= n
            assert sum(t * t) == sum(x * x) and (t == 0).sum() == (x == 0).sum()
            ends = []
            for spec in originals[k]:
                element = t[spec[0]].sum(1) / a[k]["n"]
                if len(spec) == 1:
                    stat = element
                else:
                    stat = np.zeros(2000)
                    for pos, c in enumerate(spec[1]):
                        stat += element if pos == spec[2] else c
                    stat /= len(spec[1])
                ends.append(interval(stat))
            if ends != [e[2] for e in plans[k]]:
                continue
            m, f, s = k
            opp = arr[m, ("coordinator" if f == "team" else "team"), s][0]
            u = int((x < h).sum())
            w = int((t < h).sum())
            o = int((opp < h).sum())
            hits.append((k, u, w, o, tuple(map(int, d)), tuple(map(int, b[10:]))))
            counts["matched"] += 1
            counts["same_M"] += int(np.all(y == b))
            counts["half_to_tie"] += int(u != o and w == o)
    return counts, hits, ints, arr, a


def run():
    counts, hits, ints, arr, a = search(Path("."))
    cols = []
    examples = []
    for i, (k, u, w, o, d, mets) in enumerate(hits):
        m, f, b = k
        n = a[k]["n"] // 20
        x, met = arr[k]
        z = x.copy()
        z[10:] += d
        y = arr[m, "team" if f == "coordinator" else "coordinator", b][0]
        base = dict(
            id=i,
            model=m,
            formation=f,
            scenario=b,
            n=n,
            x=" ".join(map(str, x)),
            possible=" ".join(map(str, z)),
            met=" ".join(map(str, met)),
            met_possible=" ".join(map(str, list(met[:10]) + list(mets))),
            T=int(x.sum()),
            Q=int(x @ x),
            zero=int((x == 0).sum()),
            lo=ints[k][0],
            hi=ints[k][1],
            old_half=u,
            new_half=w,
            opposite_half=o,
        )
        cols.append(base)
        for h in range(1, n + 1):
            v, t, g = map(int, [(x < h).sum(), (z < h).sum(), (y < h).sum()])
            if v != t:
                examples.append(
                    dict(
                        id=i,
                        model=m,
                        formation=f,
                        scenario=b,
                        n=n,
                        h=h,
                        old=v,
                        new=t,
                        other=g,
                        strict_reversal=int((v - g) * (t - g) < 0),
                    )
                )

    def keys(seq):
        return len({(r["model"], r["formation"], r["scenario"]) for r in seq})

    counts.update(
        changed_cells=keys(cols),
        half_changed=keys(r for r in cols if r["old_half"] != r["new_half"]),
        half_reversed=keys(
            r for r in examples if 2 * r["h"] - r["n"] in (0, 1) and r["strict_reversal"]
        ),
        strict=keys(r for r in examples if r["strict_reversal"]),
        strict_comparisons=sum(r["strict_reversal"] for r in examples),
    )
    print(dict(counts))
    save("tables/report_alternatives.json", hits)
    save("tables/report_counts.json", dict(counts))
    put("tables/report_witness.csv", cols)
    put("tables/report_thresholds.csv", examples)
    put(
        "tables/report_replay.csv",
        [
            dict(model=k[0], formation=k[1], scenario_or_pool=k[2], lo=z[0], hi=z[1])
            for k, z in sorted(ints.items())
        ],
    )


if __name__ == "__main__":
    run()
