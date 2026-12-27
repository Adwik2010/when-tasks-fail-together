from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

ARMS = ("coordinator", "team")
SOURCES = {"plain": "assembled", "split": "scattered"}
MODELS = ("claude-opus-5", "claude-sonnet-5", "gpt-5.6-sol", "gpt-5.6-terra")
EPISODES_SHA = "f2e30ae61d603a9d5c11b4602a09dd48137a4ac98878b3cbfc70a4248b63ad3d"


def squares(x):
    return sum(t * t for t in x)


def misses(x, h):
    return sum(t < h for t in x)


def pack(x):
    return " ".join(map(str, x))


def capped(m, h, t, q=None, z=None):
    order = sorted(range(len(m)), key=m.__getitem__)
    fixed = z or 0
    caps = [m[i] for i in order[fixed:]]
    deficit = sum(caps) - t
    gap = squares(caps) - q if q is not None else 0
    if deficit < 0 or gap < 0 or fixed > len(m):
        return {}
    mask = (1 << (gap + 1)) - 1
    layers = [{(0, 0): 1}]
    options = []
    for u in caps:
        opts = [
            (u - k, int(k < h), u * u - k * k if q is not None else 0)
            for k in range(u, max(int(z is not None), u - deficit) - 1, -1)
        ]
        options.append(opts)
        nxt = {}
        for (a, j), bits in layers[-1].items():
            for loss, miss, shift in opts:
                if a + loss > deficit:
                    break
                moved = (bits << shift) & mask
                if moved:
                    key = a + loss, j + miss
                    nxt[key] = nxt.get(key, 0) | moved
        layers.append(nxt)
    witnesses = {}
    for (a, j), bits in layers[-1].items():
        if a != deficit or not (bits >> gap):
            continue
        b = gap
        witness = [0] * len(m)
        witnesses[fixed + j] = witness
        for i in reversed(range(len(caps))):
            for loss, miss, shift in options[i]:
                if b >= shift and (layers[i].get((a - loss, j - miss), 0) >> (b - shift)) & 1:
                    witness[order[fixed + i]] = caps[i] - loss
                    a, j, b = a - loss, j - miss, b - shift
                    break
            else:
                raise AssertionError("missing predecessor")
        assert (a, j, b) == (0, 0, 0)
    return witnesses


@lru_cache(maxsize=4)
def blocks(r, lo, hi, reverse=False):
    steps = [(k, hi * hi - k * k if reverse else k * k) for k in range(lo, hi + 1)]
    layers = [{0: 1}]
    for _ in range(r):
        row = {}
        for a, bits in layers[-1].items():
            for k, shift in steps:
                row[a + k] = row.get(a + k, 0) | (bits << shift)
        layers.append(row)

    def recover(i, a, b):
        vals = []
        while i:
            i -= 1
            for k, shift in steps:
                if b >= shift and (layers[i].get(a - k, 0) >> (b - shift)) & 1:
                    vals.append(k)
                    a, b = a - k, b - shift
                    break
            else:
                raise AssertionError("invalid block")
        assert a == b == 0
        return vals

    return layers, recover


def moment_sets(r, n, h, t, q, z=None):
    low, get_low = blocks(r, int(z is not None), h - 1)
    high, get_high = blocks(r, h, n, True)
    base = z or 0
    out = {}
    for j in range(base, r + 1):
        offset = (r - j) * n * n - q
        for a, bits in low[j - base].items():
            rev = high[r - j].get(t - a, 0)
            if not rev:
                continue
            overlap = bits & (rev >> offset if offset >= 0 else rev << -offset)
            if overlap:
                b = overlap.bit_length() - 1
                out[j] = [0] * base + get_low(j - base, a, b) + get_high(r - j, t - a, offset + b)
                break
    return out


def fill(start, stop, total):
    vals = list(start)
    remain = total - sum(vals)
    assert remain >= 0
    for i, u in enumerate(stop):
        inc = min(remain, u - vals[i])
        vals[i] += inc
        remain -= inc
    assert remain == 0
    return vals


def totals(r, n, h, t, d=0, s=None):
    out = {}
    if s is not None and not (t <= s <= d * (h - 1) + (r - d) * n):
        return out
    for j in range(d, r + 1):
        if (r - j) * h <= t <= j * (h - 1) + (r - j) * n:
            v = fill([0] * j + [h] * (r - j), [h - 1] * j + [n] * (r - j), t)
            if s is None or (j - d) * h - sum(v[: j - d]) <= s - t:
                out[j] = v
    return out


def both_totals(r, n, h, t, q, d, s, free):
    out = {}
    if not (t <= s <= d * (h - 1) + (r - d) * n):
        return out
    low, get_low = blocks(r, 0, h - 1)
    high, get_high = blocks(r, h, n, True)
    for j, witness in free.items():
        b = j - d
        if b < 0 or b > s - t:
            continue
        need = b * h - (s - t)
        if sum(sorted(witness)[d:j]) >= need:
            out[j] = witness
            continue

        offset = (r - j) * n * n - q
        for y, by in reversed(low[b].items()):
            if y < need:
                continue
            for x, ax in low[d].items():
                rev = high[r - j].get(t - x - y, 0)
                if not rev:
                    continue
                tmp = by
                while tmp:
                    v = tmp.bit_length() - 1
                    tmp ^= 1 << v
                    delta = offset + v
                    overlap = ax & (rev >> delta if delta >= 0 else rev << -delta)
                    if overlap:
                        u = overlap.bit_length() - 1
                        out[j] = (
                            get_low(d, x, u)
                            + get_low(b, y, v)
                            + get_high(r - j, t - x - y, delta + u)
                        )
                        break
                if j in out:
                    break
            if j in out:
                break
    return out


def regimes(k, m, n, h):
    r, t, q, z = len(k), sum(k), squares(k), k.count(0)
    d, s = misses(m, h), sum(m)
    free = moment_sets(r, n, h, t, q)
    zero = moment_sets(r, n, h, t, q, z)
    return {
        "T": totals(r, n, h, t),
        "TD": totals(r, n, h, t, d),
        "TDS": totals(r, n, h, t, d, s),
        "TM": capped(m, h, t),
        "TQ": free,
        "TQZ": zero,
        "TQD": {j: v for j, v in free.items() if j >= d},
        "TQZD": {j: v for j, v in zero.items() if j >= d},
        "TQDS": both_totals(r, n, h, t, q, d, s, free),
        "TQM": capped(m, h, t, q),
        "TQZM": capped(m, h, t, q, z),
        "full": {misses(k, h): k},
    }


def validate_and_pair(name, v, j, k, m, n, h):
    assert len(v) == len(k) == len(m) and misses(v, h) == j
    assert sum(v) == sum(k) and all(0 <= u <= n for u in v)
    if "Q" in name:
        assert squares(v) == squares(k)
    if "Z" in name:
        assert v.count(0) == k.count(0)
    if "D" in name:
        d = misses(m, h)
        v = sorted(v)
        assert d <= j
        w = v[:d] + [max(h, u) for u in v[d:]]
        if "S" in name:
            w = fill(w, [h - 1] * d + [n] * (len(k) - d), sum(m))
            assert sum(w) == sum(m)
        assert misses(w, h) == d
    elif "M" in name or name == "full":
        w = m
    else:
        w = v
    assert all(0 <= u <= a <= n for u, a in zip(v, w))
    return v, w


def archive(root):
    path = root / "inputs" / "clinic"
    file = path / "episodes_of_record.csv.gz"
    assert hashlib.sha256(file.read_bytes()).hexdigest() == EPISODES_SHA
    groups = defaultdict(list)
    with gzip.open(file, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["set"] != "corpus_of_record" or row["model"] not in MODELS:
                continue
            arm = row["formation"]
            assert arm in ARMS and row["mitigation"] == "none"
            assert row["instrument"] == ("hero" if arm == "coordinator" else "standard")
            groups[arm, row["model"], row["scenario"]].append(
                tuple(int(row[key]) for key in ("epoch", "n_contests", "joint", "met"))
            )
    ref = json.loads((path / "reference.json").read_text(encoding="utf-8"))
    refs = {
        (c["formation"], c["model"], c["scenario"]): c
        for c in ref["cells"]
        if c["instrument"] == "corpus_of_record" and c["model"] in MODELS
    }
    with (root / "tables" / "recovery_witness.csv").open(encoding="utf-8") as f:
        old = {
            (c["formation"], c["model"], c["scenario"]): c
            for c in csv.DictReader(f)
            if int(c["h"]) == (int(c["n"]) + 1) // 2
        }
    assert len(groups) == 192 and groups.keys() == refs.keys() == old.keys()
    scenarios = {k[2] for k in groups}
    assert len(scenarios) == 24
    pairs = {s.rsplit("_", 1)[0] for s in scenarios}
    assert len(pairs) == 12 and scenarios == {p + "_" + v for p in pairs for v in SOURCES}
    for key in sorted(groups, key=lambda k: (groups[k][0][1], k)):
        epochs, ns, k, m = map(list, zip(*sorted(groups[key])))
        n = ns[0]
        assert epochs == list(range(1, 21)) and ns == [n] * 20
        assert all(0 <= u <= v <= n for u, v in zip(k, m))
        c = refs[key]
        assert (c["episodes"], c["n"], c["joint"], c["met"]) == (20, n * 20, sum(k), sum(m))
        yield key, n, k, m, old[key]


def cell_rows(root):
    for (arm, model, scenario), n, k, m, old in archive(root):
        h = (n + 1) // 2
        pair, variant = scenario.rsplit("_", 1)
        common = dict(
            formation=arm,
            model=model,
            scenario=scenario,
            pair=pair,
            condition=SOURCES[variant],
            R=len(k),
            n=n,
            h=h,
            T=sum(k),
            Q=squares(k),
            Z=k.count(0),
            D=misses(m, h),
            S=sum(m),
            observed=misses(k, h),
        )
        for field, prev in zip(
            ("n", "h", "T", "Q", "Z", "observed"),
            ("n", "h", "total", "squares", "zero", "observed"),
        ):
            assert common[field] == int(old[prev])
        allsets = regimes(k, m, n, h)
        for name, prefix in (("TQ", "moments"), ("TQZ", "with_zero")):
            assert sorted(allsets[name]) == list(map(int, old[prefix + "_possible"].split()))
        for name, feasible in allsets.items():
            for weaker, less in allsets.items():
                info = set(name)
                if "M" in name:
                    info.update("DS")
                if name == "full" or set(weaker) <= info:
                    assert feasible.keys() <= less.keys()
            assert common["observed"] in feasible
            checked = {j: validate_and_pair(name, v, j, k, m, n, h) for j, v in feasible.items()}
            lo, hi = min(checked), max(checked)
            yield dict(
                **common,
                information=name,
                lo=lo,
                hi=hi,
                possible=pack(sorted(checked)),
                K_lo=pack(checked[lo][0]),
                M_lo=pack(checked[lo][1]),
                K_hi=pack(checked[hi][0]),
                M_hi=pack(checked[hi][1]),
            )


def strata(rows):
    yield "pooled", "all", rows
    for field in ("condition", "model", "pair"):
        for v in sorted({c[field] for c in rows}):
            if field == "pair":
                yield "omit_pair", v, [c for c in rows if c[field] != v]
            else:
                yield field, v, [c for c in rows if c[field] == v]
    for model in MODELS:
        yield "omit_model", model, [c for c in rows if c["model"] != model]
        for condition in SOURCES.values():
            yield (
                "model_condition",
                model + " " + condition,
                [c for c in rows if c["model"] == model and c["condition"] == condition],
            )


def ranking(lo, hi):
    if hi < 0:
        return "coordinator"
    if lo > 0:
        return "team"
    if lo == hi == 0:
        return "tie"
    return "unresolved"


def combine(cells):
    bits = 1
    for c in cells:
        next_bits = 0
        for i in map(int, c["possible"].split()):
            next_bits |= bits << i
        bits = next_bits
    lo, hi = sum(c["lo"] for c in cells), sum(c["hi"] for c in cells)
    assert (bits & -bits).bit_length() - 1 == lo and bits.bit_length() - 1 == hi
    return bits


def comparison_rows(cells):
    by_info = defaultdict(list)
    for row in cells:
        by_info[row["information"]].append(row)
    for info, block in by_info.items():
        for group, label, rows in strata(block):
            a, b = [[r for r in rows if r["formation"] == arm] for arm in ARMS]
            assert len(a) == len(b) > 0
            assert [(c["model"], c["scenario"], c["n"]) for c in a] == [
                (c["model"], c["scenario"], c["n"]) for c in b
            ]
            out = dict(
                group=group,
                stratum=label,
                information=info,
                cells_per_arm=len(a),
                epochs_per_arm=20 * len(a),
            )
            for arm, sub in zip(ARMS, (a, b)):
                for key in ("lo", "hi", "observed", "D"):
                    out[arm + "_" + key] = sum(c[key] for c in sub)
                out[arm + "_ambiguous"] = sum(c["lo"] != c["hi"] for c in sub)
            lo = out["coordinator_lo"] - out["team_hi"]
            hi = out["coordinator_hi"] - out["team_lo"]
            obs = out["coordinator_observed"] - out["team_observed"]
            assert lo <= obs <= hi
            tie = bool(combine(a) & combine(b))
            yield dict(
                **out,
                diff_lo=lo,
                diff_hi=hi,
                diff_recorded=obs,
                diff_width=hi - lo,
                tie_possible=int(tie),
                fewer_misses=ranking(lo, hi),
            )


def coarse_rows(comparisons):
    for c in comparisons:
        if c["information"] not in ("T", "TQ", "TQZ"):
            continue
        out = {k: c[k] for k in ("group", "stratum", "epochs_per_arm", "coordinator_hi", "team_D")}
        hi = c["coordinator_hi"] - c["team_D"]
        yield dict(
            **out,
            coordinator_information=c["information"],
            diff_upper_bound=hi,
            certifies_coordinator=int(hi < 0),
        )


def coarsening_rows(cells):
    bank = defaultdict(dict)
    for c in cells:
        bank[c["formation"], c["model"], c["scenario"]][c["information"]] = c
    for condition in SOURCES.values():
        keys = [k for k in bank if bank[k]["TQM"]["condition"] == condition]
        base = {k: bank[k]["TQM"] for k in keys}
        low = sum(c["lo"] if k[0] == "coordinator" else -c["hi"] for k, c in base.items())
        high = sum(c["hi"] if k[0] == "coordinator" else -c["lo"] for k, c in base.items())
        for change in ("TQDS", "TM"):
            for key, c in base.items():
                coarse = bank[key][change]
                lo, hi = low + coarse["lo"] - c["lo"], high + coarse["hi"] - c["hi"]
                if key[0] == "team":
                    lo, hi = low - (coarse["hi"] - c["hi"]), high - (coarse["lo"] - c["lo"])
                assert lo <= low <= high <= hi
                sub = [coarse if k == key else base[k] for k in keys]
                a, b = [[v for v in sub if v["formation"] == arm] for arm in ARMS]
                tie = bool(combine(a) & combine(b))
                yield dict(
                    condition=condition,
                    changed_formation=key[0],
                    model=key[1],
                    scenario=key[2],
                    changed_to=change,
                    TQM_lo=low,
                    TQM_hi=high,
                    diff_lo=lo,
                    diff_hi=hi,
                    upper_increase=hi - high,
                    tie_possible=int(tie),
                    fewer_misses=ranking(lo, hi),
                )


def save(path, data):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def run(root: Path, output: Path | None = None):
    if not __debug__:
        raise RuntimeError("Run without -O to keep all audit checks active")
    output = output if output is not None else root / "tables"
    cells = list(cell_rows(root))
    comparisons = list(comparison_rows(cells))
    coarse = list(coarse_rows(comparisons))
    coarsening = list(coarsening_rows(cells))
    assert len(cells) == 192 * 12 and len(comparisons) == 31 * 12
    assert len(coarsening) == 192 * 2
    output.mkdir(parents=True, exist_ok=True)
    for suffix, rows in (
        ("cells", cells),
        ("comparisons", comparisons),
        ("coarse", coarse),
        ("coarsening", coarsening),
    ):
        save(output / ("auxiliary_" + suffix + ".csv"), rows)
    blocks.cache_clear()
    return comparisons


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Retrospective finite-archive masking at half. Standard library, no sampling."
    )
    parser.add_argument("root", nargs="?", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    for row in run(args.root, args.output):
        if row["group"] == "pooled":
            print(row["information"], row["diff_lo"], row["diff_hi"], row["fewer_misses"])
