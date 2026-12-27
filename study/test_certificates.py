import csv
import gzip
import hashlib
import json
import os
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import cache, lru_cache
from heapq import heappop, heappush
from itertools import accumulate, combinations, product
from math import comb, lcm
from pathlib import Path
from typing import NamedTuple

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

KEY = ("model", "formation", "scenario")
METHODS = ("binomial", "beta_binomial", "shock", "empirical", "shrinkage")
MODES = ("ten_shot", "cold")
FORMS = ("coordinator", "team")
ERROR = defaultdict(float)


def rows(name):
    with Path("tables", name + ".csv").open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def keys(row, fields=KEY):
    return tuple(row[k] for k in fields)


def unique(name, fields=KEY):
    d = {}
    for r in rows(name):
        k = keys(r, fields)
        assert k not in d, k
        d[k] = r
    return d


def check(tag, a, b, tol=1e-10):
    err = np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))
    assert err <= tol, (tag, a, b, err)
    ERROR[tag] = max(ERROR[tag], float(err))


def fieldcheck(tag, row, **expected):
    for field, value in expected.items():
        check(tag, row[field], value)


def archive():
    archive_path = Path("inputs/clinic/episodes_of_record.csv.gz")
    assert hashlib.sha256(archive_path.read_bytes()).hexdigest() == (
        "f2e30ae61d603a9d5c11b4602a09dd48137a4ac98878b3cbfc70a4248b63ad3d"
    )
    for file, tag in [("EXTERNAL_LOCK.md", "external"), ("FORECAST_DESIGN.md", "forecast")]:
        assert (
            hashlib.sha256(Path(file).read_bytes()).hexdigest()
            == json.loads(Path("config", tag + ".json").read_text())["sha256"]
        )
    records, extras = defaultdict(dict), set()
    selected, lengths, sources = Counter(), {}, defaultdict(set)
    with gzip.open(archive_path, "rt", encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            model, form, s = k = keys(r)
            if r["set"] != "corpus_of_record":
                selected["other set"] += 1
                continue
            if model.casefold().startswith("qwen"):
                selected["Qwen"] += 1
                continue
            assert r["mitigation"] == "none" and form in FORMS
            assert r["instrument"] == ("hero" if form == FORMS[0] else "standard")
            if form == FORMS[0]:
                assert r["source"] == "original_keep"
            selected[form] += 1
            e, y, n = (int(r[j]) for j in ("epoch", "joint", "n_contests"))
            assert 0 <= y <= n and e not in records[k]
            records[k][e] = y
            assert lengths.setdefault(s, n) == n
            sources[k].add(r["source"])
            assert r["plan_extra"] in ("0", "1")
            if int(r["plan_extra"]):
                extras.add(k + (str(e), "both", "retained_plan_extra"))
    assert len(extras) == 3 and extras == set(
        unique("clinic_forecast_exclusions", KEY + ("epoch", "mode", "reason"))
    )
    data = unique("clinic_cells")
    models = sorted({k[0] for k in records})
    mechanisms = sorted({k[2].rsplit("_", 1)[0] for k in records})
    scenarios = sorted(m + "_" + v for m in mechanisms for v in ("plain", "split"))
    assert (len(models), len(mechanisms)) == (4, 12)
    assert set(data) == set(records) == set(product(models, FORMS, scenarios))
    raw = {}
    for k, row in data.items():
        assert sorted(records[k]) == list(range(1, 21))
        z = tuple(records[k][i] for i in range(1, 21))
        assert z == tuple(map(int, row["counts"].split()))
        n = lengths[k[2]]
        assert int(row["n"]) == n
        assert set(row["sources"].split("|")) == sources[k]
        assert int(row["extra"]) == sum(t[:3] == k for t in extras)
        assert (row["mechanism"], row["variant"]) == tuple(k[2].rsplit("_", 1))
        raw[k] = n, z
        historical(row, n, z)
    print("Archive", dict(selected), "retained plan extras", sorted(extras))
    return raw, models, mechanisms


@cache
def tail_bounds(n, mu):
    values = []
    for ones in range(n + 1):
        for zeros in range(n - ones + 1):
            m = n - zeros - ones
            if not 0 <= mu - ones <= m:
                continue
            p = (mu - ones) / m if m else Q(0)
            a, d = p.numerator, p.denominator
            hits = sum(
                comb(m, j) * a**j * (d - a) ** (m - j) for j in range(m + 1) if 2 * (j + ones) < n
            )
            values.append(Q(hits, d**m))
    return min(values), max(values)


def historical(row, n, z):
    r = len(z)
    d = r * (r - 1) * n * n
    v = Q(sum((i - j) ** 2 for i, j in combinations(z, 2)), d)
    lo = Q(sum(abs(i - j) for i, j in combinations(z, 2)), d)
    occupancy = Counter(j % n for j in range(sum(z)))
    hi = Q(sum(t * (r - t) for t in occupancy.values()), d)
    a, b = tail_bounds(n, Q(sum(z), r))
    miss = sum(2 * i < n for i in z)
    fieldcheck(
        "historical",
        row,
        T=sum(z),
        R=r,
        mean=Q(sum(z), r * n),
        observed=v,
        min_ind=lo,
        max_ind=hi,
        lower=v - hi,
        upper=v - lo,
        misses=miss,
        miss=miss / r,
        prod_min=a,
        prod_max=b,
        gap_lower=Q(miss, r) - b,
    )


def interval_shift(y, target):
    if sum(y) < target:
        return -interval_shift([1 - v for v in reversed(y)], len(y) - target)
    return max((a - target) / j for j, a in enumerate(accumulate(reversed(y)), 1))


def isotone(y, b, bounded):
    opts = [None] * len(y)
    for l in range(len(y)):
        if bounded:
            roots = [interval_shift(y[l:r], sum(b[l:r])) for r in range(l + 1, len(y) + 1)]
        else:
            roots = [s / j for j, s in enumerate(accumulate(y[l:] - b[l:]), 1)]
        for i, u in zip(range(len(y) - 1, l - 1, -1), accumulate(reversed(roots), max)):
            opts[i] = u if opts[i] is None else min(opts[i], u)
    return opts


def exact_bin_cdf(n, p):
    a, d = p.numerator, p.denominator
    mass = [comb(n, j) * a**j * (d - a) ** (n - j) for j in range(n)]
    return [Q(v, d**n) for v in accumulate(mass)]


def exact_projection(n, p, y, details):
    b = exact_bin_cdf(n, p)
    u = isotone(y, b, True)
    x = [min(Q(1), max(Q(0), v - t)) for v, t in zip(y, u)]
    slack = list(accumulate(bi - xi for bi, xi in zip(b, x)))
    assert all(0 <= z <= 1 for z in x) and x == sorted(x)
    assert min(slack) >= 0 and slack[-1] == 0 and sum(x) == n * (1 - p)
    assert u == sorted(u, reverse=True)
    assert all((u[j] - u[j + 1]) * slack[j] == 0 for j in range(n - 1))
    assert sum(t * (bi - xi) for t, bi, xi in zip(u, b, x)) == 0
    bound = sum(v * (1 - v) + (v - xi) ** 2 for v, xi in zip(y, x)) / n
    assert bound <= sum(v * (1 - v) + (v - bi) ** 2 for v, bi in zip(y, b)) / n

    assert sorted(details) == list(range(n))
    for j, r in details.items():
        fieldcheck("CDF", r, empirical=y[j], binomial=b[j], projected=x[j], slack=slack[j])
    yf, bf = [np.array(a, dtype=float) for a in (y, b)]
    xf, uf = [
        np.array([details[j][c] for j in range(n)], dtype=float) for c in ("projected", "dual")
    ]
    check("dual residual", np.clip(yf - uf, 0, 1), xf)
    check("dual order", np.maximum(0, np.diff(uf)), 0)
    check("dual complementarity", np.diff(uf) * np.cumsum(bf - xf)[:-1], 0)
    check("common mean", 1 - np.mean(xf), p)
    return float(bound)


class Endpoint(NamedTuple):
    scale: int
    binomial: tuple
    dual: tuple
    score: Q
    constant: int


@lru_cache(maxsize=10000)
def exact_scaled_binomial(n, p):
    unit = 10 * lcm(*range(1, n + 1))
    a, b = p.numerator, p.denominator
    scale = unit * b**n
    B = tuple(accumulate(unit * comb(n, i) * a**i * (b - a) ** (n - i) for i in range(n)))
    assert sum(B) * b == n * (b - a) * scale
    return scale, B


def int_projection(tenths, p):
    return project_scaled(tenths, *exact_scaled_binomial(len(tenths), p))


def project_scaled(tenths, scale, B):
    n = len(tenths)
    y = [i * (scale // 10) for i in tenths]
    diff = [0, *accumulate(v - b for v, b in zip(y, B))]
    u = [scale] * n
    for l in range(n):
        best = -scale
        for r in range(n, l, -1):
            a, b = l, r
            mass = diff[r] - diff[l]
            if mass > 0:
                while b - a > 1 and (b - a) * y[a] < mass:
                    mass -= y[a]
                    a += 1
            elif mass < 0:
                while b - a > 1 and (b - a) * (y[b - 1] - scale) > mass:
                    mass += scale - y[b - 1]
                    b -= 1
            root, rem = divmod(mass, b - a)
            assert rem == 0
            best = max(best, root)
            u[r - 1] = min(u[r - 1], best)
    x = [min(scale, max(0, v - t)) for v, t in zip(y, u)]
    s = 0
    for i in range(n):
        s += B[i] - x[i]
        assert s >= 0
        if i + 1 < n:
            assert x[i] <= x[i + 1] and u[i] >= u[i + 1]
            assert s == 0 or u[i] == u[i + 1]
    assert s == 0
    score = sum(v * (scale - v) + (v - xi) ** 2 for v, xi in zip(y, x))

    const = score + 2 * sum(t * xi for t, xi in zip(u, x))
    return Endpoint(scale, B, tuple(u), Q(score, n * scale**2), const)


def segment_floor(cert, left, right):
    n = len(cert.dual)
    common = lcm(left.scale, right.scale)
    maximum = max(
        sum(i * j for i, j in zip(cert.dual, end.binomial)) * (common // end.scale)
        for end in (left, right)
    )
    d = cert.scale
    return Q(common * cert.constant - 2 * d * maximum, n * d * d * common)


def unrestricted(tenths, tolerance=Q(1, 10**16)):
    nodes = {}
    heap = []
    upper = Q(1)

    def get(q):
        nonlocal upper
        if q not in nodes:
            nodes[q] = int_projection(tenths, q)
            upper = min(upper, nodes[q].score)
        return nodes[q]

    def add(lo, hi):
        a, b = get(lo), get(hi)
        lower = max(segment_floor(a, a, b), segment_floor(b, a, b))
        assert lower <= min(a.score, b.score)
        heappush(heap, (lower, lo, hi))

    add(Q(0), Q(1))
    while upper - heap[0][0] > tolerance:
        _, lo, hi = heappop(heap)
        mid = (lo + hi) / 2
        add(lo, mid)
        add(mid, hi)
        assert len(nodes) < 4096
    assert sum(b - a for val, a, b in heap) == 1
    assert heap[0][0] <= upper
    return heap[0][0], upper, len(nodes)


def any_mean(raw):
    bycell = {}
    for key, (n, z) in raw.items():
        y = [sum(i <= j for i in z[10:]) for j in range(n)]
        lower, upper, npoints = unrestricted(y)
        empirical = sum(
            sum(i <= j for i in z[:10]) ** 2 - 2 * sum(i <= j for i in z[:10]) * y[j] + 10 * y[j]
            for j in range(n)
        )
        bycell[key] = (lower, upper, npoints, Q(empirical, 100 * n))
    with open("tables/clinic_unrestricted.csv", newline="", encoding="utf8") as f:
        recorded = {(r["model"], r["formation"], r["scenario"]): r for r in csv.DictReader(f)}
    assert set(recorded) == set(raw)
    excess = []
    for k, (lo, hi, c, e) in bycell.items():
        r = recorded[k]
        bound = Q(r["floor"])
        n, z = raw[k]
        y = [sum(i <= j for i in z[10:]) for j in range(n)]
        witness = int_projection(y, Q(r["q_witness"])).score
        assert abs(witness - Q(r["relaxed_upper"])) < Q(1, 10**12)
        excess.append(bound - lo)
        assert bound <= lo + Q(1, 10**15) and hi <= witness + Q(1, 10**15), (
            k,
            bound,
            lo,
            hi,
            witness,
        )
        assert witness - bound <= Q(2001, 10**9)
    print("Largest serialized floor minus exact lower bracket", float(max(excess)))
    for form in ("coordinator", "team"):
        keys = [k for k in raw if k[1] == form]
        if not keys:
            continue
        lo, hi, grid, emp = [sum(t) / len(t) for t in zip(*(bycell[k] for k in keys))]
        print(
            form,
            "rational relaxed optimum bracket",
            f"[{(lo * 10**15) // 1 / 10**15:.15f}, {-((-hi * 10**15) // 1) / 10**15:.15f}]",
            "empirical",
            f"{float(emp):.13f}",
            "empirical minus floor",
            f"{float(emp - lo):.13f}",
            "grid avg/max",
            grid,
            max(bycell[k][2] for k in keys),
        )
        if form == "coordinator":
            assert lo > Q(748, 10000) > emp
    return {k: float(r["floor"]) for k, r in recorded.items()}


def secant_certificate(tenths, a, b):
    lower = max(segment_floor(a, a, b), segment_floor(b, a, b))
    upper = min(a.score, b.score)
    left, right = a, b
    if lower == upper:
        return lower
    for _ in range(64):
        common = lcm(left.scale, right.scale)
        cdf = tuple(
            v * (common // left.scale) + w * (common // right.scale)
            for v, w in zip(left.binomial, right.binomial)
        )
        mid = project_scaled(tenths, 2 * common, cdf)
        lower = max(lower, segment_floor(mid, a, b))
        upper = min(upper, mid.score)
        assert lower <= upper
        if upper - lower <= Q(1, 10**14):
            return lower

        slope = sum(
            u * (v * b.scale - w * a.scale) for u, v, w in zip(mid.dual, a.binomial, b.binomial)
        )
        if slope >= 0:
            right = mid
        else:
            left = mid
    raise AssertionError("secant gap unresolved")


def subintervals(tenths, p, eps, parts):
    lo, hi = max(Q(0), p - eps), min(Q(1), p + eps)
    points = [int_projection(tenths, lo + (hi - lo) * j / parts) for j in range(parts + 1)]
    return float(min(secant_certificate(tenths, a, b) for a, b in zip(points, points[1:])))


def relaxed(y, p, eps):
    n = len(y)
    bl, bu = [
        np.array(exact_bin_cdf(n, q), float) for q in (max(Q(0), p - eps), min(Q(1), p + eps))
    ]
    a = np.maximum(0, isotone(y, bl, False))
    z = np.minimum(0, isotone(y, bu, False))
    check("relaxed supports", a * z, 0)
    u = a + z
    x = y - u
    check("relaxed dual", u @ x, a @ bl + z @ bu)
    assert min(np.cumsum(bl - x)) > -1e-11 and min(np.cumsum((x - bu)[::-1])) > -1e-11
    return np.mean(y * (1 - y) + u**2)


def training(raw, k, mode):
    m, f, s = k
    h, v = s.rsplit("_", 1)
    source = [
        (t, n, z[:10])
        for (a, b, t), (n, z) in raw.items()
        if a == m and b == f and t.rsplit("_", 1)[0] != h
    ]
    assert len(source) == 22
    num, den = Q(0), Q(0)
    for _, n, z in source:
        p = Q(sum(z), 10 * n)
        var = (sum(Q(i, n) ** 2 for i in z) - 10 * p**2) / 9
        H = p * (1 - p) + var / 10
        num += var - H / n
        den += H * (1 - Q(1, n))
    rho = num / den if den else Q(0)
    n, z = raw[k]
    if mode == "ten_shot":
        values = [Q(i, n) for i in z[:10]]
    else:
        values = [Q(i, N) for t, N, ys in source if t.endswith("_" + v) for i in ys]
    p = sum(values) / len(values)
    emp = [Q(0)] * (n + 1)
    for w in values:
        j = int(n * w)
        emp[j] += 1 - (n * w - j)
        if j < n:
            emp[j + 1] += n * w - j
    return p, rho, np.array(emp, float) / len(values), len(values)


def urn(n, p, rho):
    a = np.ones(1)
    for i in range(n):
        q = p if i == 0 else ((1 - rho) * p + rho * np.arange(i + 1)) / (1 - rho + rho * i)
        a = np.r_[0, a * q] + np.r_[a * (1 - q), 0]
    return a


def forecast(raw, key, fc, cert, detail, floors):
    m, f, s, mode = key
    n, z = raw[key[:3]]
    p, unclipped, emp, count = training(raw, key[:3], mode)
    rho = float(min(1, max(0, unclipped)))
    y = [Q(sum(i <= j for i in z[10:]), 10) for j in range(n)]
    bound = exact_projection(n, p, y, detail)
    result = {"bound": bound}
    fieldcheck("certificate means", cert, p=p, n=n)
    assert cert["mechanism"] == s.rsplit("_", 1)[0]
    if mode == "ten_shot":
        lo, hi = tail_bounds(n, n * p)
        t = Q(sum(2 * i < n for i in z[10:]), 10)
        result["brier_bound"] = float(t * (1 - t) + (t - min(max(t, lo), hi)) ** 2)
    else:
        assert cert["brier_bound"] == ""
    yf = np.array(y, float)
    for pct in (1, 5, 10, 100):
        result["range_" + str(pct)] = relaxed(yf, p, Q(pct, 100))
    vals = [bound] + [result["range_" + str(pct)] for pct in (1, 5, 10, 100)]
    assert max(np.diff(vals)) < 1e-10
    tenths = [int(a * 10) for a in y]
    check("integer KKT", int_projection(tenths, p).score, bound)
    for pct, steps in ((1, 1), (5, 4), (10, 4), (100, 20)):
        name = "dual_" + str(pct)
        if name in cert:
            result[name] = subintervals(tenths, p, Q(pct, 100), steps)
            check("secant bound", result[name], cert[name])
    if "any_mean" in cert:
        result["any_mean"] = floors[key[:3]]
    binom = urn(n, float(p), 0.0)
    beta = urn(n, float(p), rho)
    shock = (1 - rho) * binom + rho * urn(n, float(p), 1.0)
    check("variance match", (beta - shock) @ np.arange(n + 1) ** 2, 0)
    events = 2 * np.array(z[10:]) < n
    for method, pmf in zip(METHODS, (binom, beta, shock, emp, (emp + binom) / 2)):
        record = fc[key + (method,)]
        check("PMF", np.array(record["pmf_0_through_n"].split("|"), float), pmf)
        check("common mean", np.arange(n + 1) @ pmf / n, p)
        assert min(pmf) >= -1e-14 and abs(sum(pmf) - 1) < 1e-12
        risk = pmf[2 * np.arange(n + 1) < n].sum()

        grids = np.arange(n + 1)
        e1 = np.abs(np.subtract.outer(z[10:], grids)).mean(axis=0) @ pmf
        e2 = pmf @ np.abs(np.subtract.outer(grids, grids)) @ pmf
        rps = (e1 - e2 / 2) / n
        brier = np.mean((risk - events) ** 2)
        fieldcheck(
            "forecast",
            record,
            n_fit_scenarios=22,
            n_mean_sessions=count,
            n_contests=n,
            n_events=events.sum(),
            n_sessions=10,
            rho=rho,
            raw_rho=unclipped,
            mean_fraction=p,
            rps=rps,
            brier=brier,
            predicted=risk,
            observed=events.mean(),
        )
        result[method] = rps
        result[method + "_brier"] = brier
    fieldcheck("fixed bound", cert, bound=bound)
    fieldcheck("certificate scores", cert, **result)
    return result


def summaries(all_results, models, mechanisms):
    a = unique("score_certificate", ("formation", "mode", "system", "method", "comparator"))
    draws = np.random.Generator(np.random.PCG64(20261226)).integers(12, size=(10000, 12))
    counts = np.stack([(draws == i).sum(1) for i in range(12)], axis=1)
    seen = 0
    for f, mode, model in product(FORMS, MODES, models + ["all"]):
        mm = models if model == "all" else [model]
        comps = ["bound", "range_1", "range_5", "range_10", "range_100"]
        comps += [
            name
            for name in ["dual_1", "dual_5", "dual_10", "dual_100", "any_mean"]
            if name in next(iter(all_results.values()))
        ]
        if mode == "ten_shot":
            comps += ["brier_bound"]
        for method, comp in product(METHODS, comps):
            metric = method + ("_brier" if comp == "brier_bound" else "")
            rr = a[f, mode, model, method, comp]
            part = [
                [all_results[m, f, h + "_" + v, mode] for m, v in product(mm, ("plain", "split"))]
                for h in mechanisms
            ]
            obs = np.array([[r[metric] for r in g] for g in part])
            base = np.array([[r[comp] for r in g] for g in part])
            dif = (obs - base).mean(axis=1)
            lo, hi = np.percentile(counts @ dif / 12, [2.5, 97.5])
            worst = max(np.delete(dif, j).mean() for j in range(12))
            fieldcheck(
                "summary",
                rr,
                cells=obs.size,
                sessions=obs.size * 10,
                score=obs.mean(),
                floor=base.mean(),
                minus_floor=dif.mean(),
                p025=lo,
                p975=hi,
                mechanisms_better=sum(dif < -1e-12),
                leave_out_worst=worst,
            )
            seen += 1
            if method == "beta_binomial" and model == "all" and comp in ("bound", "brier_bound"):
                print(
                    f,
                    mode,
                    comp,
                    "score, floor, difference, p025, p975, worst omission",
                    *(f"{v:.12f}" for v in (obs.mean(), base.mean(), dif.mean(), lo, hi, worst)),
                )
    print("Verified", seen, "summary rows")


def deletions(raw):
    cells = unique("clinic_deletion_cells", KEY + ("discard",))
    summary = unique("clinic_deletions", ("formation", "discard"))
    for d in (0, 1, 2, 4):
        r = 20 - d
        drops = list(combinations(range(20), d))
        ix = np.array(drops, int)
        for f in FORMS:
            mins = defaultdict(list)
            for k, (n, z) in raw.items():
                if k[1] != f:
                    continue
                row = cells[k + (str(d),)]
                assert int(row["tried"]) == comb(20, d)
                dropped = np.array(z)[ix]
                t = sum(z) - dropped.sum(1)
                ss = sum(i * i for i in z) - (dropped**2).sum(1)

                q = t // n
                h = r * t - n * q * q - (t % n) * (2 * q + 1)
                for mult, name in [(2, "lower"), (3, "exceed15"), (4, "exceed20")]:
                    num = 2 * (r * ss - t * t) - mult * h
                    val = min(num) / (2 * r * (r - 1) * n * n)
                    witness = tuple(sorted(int(v) - 1 for v in row[name + "_drop"].split()))
                    assert num[drops.index(witness)] == min(num)
                    check("deletions", row[name], val)
                    mins[name].append(val)
            fieldcheck("deletions", summary[f, str(d)], **{c: np.mean(z) for c, z in mins.items()})


def main():
    assert __debug__, "run without -O"
    raw, models, mechanisms = archive()
    cert = unique("score_certificate_cells", KEY + ("mode",))
    fc = unique("clinic_forecast_cells", KEY + ("mode", "method"))
    det = defaultdict(dict)
    for r in rows("score_certificate_cdf"):
        d = det[keys(r, KEY + ("mode",))]
        j = int(r["cutoff"])
        assert j not in d
        d[j] = r
    assert set(det) == set(cert) == {k + (mode,) for k in raw for mode in MODES}
    assert set(fc) == {k + (m,) for k in cert for m in METHODS}
    floors = any_mean(raw) if Path("tables/clinic_unrestricted.csv").is_file() else {}
    result = {k: forecast(raw, k, fc, row, det[k], floors) for k, row in cert.items()}
    print(
        len(cert),
        "exact rational projections,",
        sum(map(len, det.values())),
        "cutoffs,",
        len(fc),
        "forecasts",
    )
    summaries(result, models, mechanisms)
    deletions(raw)
    print("Maximum absolute differences")
    for name, x in ERROR.items():
        print(name, f"{x:.4g}")


if __name__ == "__main__":
    main()
