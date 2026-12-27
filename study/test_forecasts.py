import csv
import gzip
import math
import statistics
import sys
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from study import clinic_forecast as c


def close(x, y, tol=2e-12):
    assert abs(float(x) - float(y)) < tol, (x, y)


def table(suffix):
    with open(f"tables/clinic_forecast_{suffix}.csv", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["model"], row["formation"], row["scenario"]


def mech(s):
    return s.rpartition("_")[0]


def variant(s):
    return s.rpartition("_")[2]


M, S = set(), set()
forms = ("coordinator", "team")
n, yy, extras = {}, defaultdict(dict), set()
with gzip.open("inputs/clinic/episodes_of_record.csv.gz", "rt", newline="") as f:
    for r in csv.DictReader(f):
        m, form, s = key(r)
        if (
            m.startswith("qwen")
            or r["set"] != "corpus_of_record"
            or r["mitigation"] != "none"
            or form not in forms
        ):
            continue
        M.add(m)
        S.add(s)
        e = int(r["epoch"])
        assert e not in yy[key(r)]
        yy[key(r)][e] = int(r["joint"])
        n[s] = int(r["n_contests"])
        if r["plan_extra"] == "1":
            extras.add((*key(r), str(e)))
assert len(M) == 4 and len(S) == 24
assert len(extras) == len(table("exclusions")) == 3
assert extras == {
    (*key(r), r["epoch"]) for r in table("exclusions") if r["reason"] == "retained_plan_extra"
}
frac, v, h = {}, {}, {}
for k in product(M, forms, S):
    assert sorted(yy[k]) == list(range(1, 21))
    fs = [Q(yy[k][i], n[k[2]]) for i in range(1, 11)]
    frac[k], v[k] = statistics.mean(fs), statistics.variance(fs)
    h[k] = frac[k] * (1 - frac[k]) + v[k] / 10


def independent_laws(m, form, s, mode):
    keep = [(m, form, ss) for ss in sorted(S) if mech(s) != mech(ss)]
    assert len(keep) == 22
    above = sum(v[t] - h[t] / n[t[2]] for t in keep)
    below = sum(h[t] - h[t] / n[t[2]] for t in keep)
    raw = above / below if below else 0
    rho = max(0, min(1, raw))
    pool = (
        [(m, form, s)] if mode == "ten_shot" else [t for t in keep if variant(t[2]) == variant(s)]
    )
    p = statistics.mean(frac[t] for t in pool)
    N = n[s]
    emp = [Q(0) for _ in range(N + 1)]
    for t in pool:
        for i in range(1, 11):
            x = Q(yy[t][i] * N, n[t[2]])
            j = math.floor(x)
            emp[j] += (1 + j - x) / (len(pool) * 10)
            emp[math.ceil(x)] += (x - j) / (len(pool) * 10)

    b, beta = [Q(1)], [Q(1)]
    for i in range(N):
        b2 = [Q(0)] * (i + 2)
        beta2 = [Q(0)] * (i + 2)
        for j in range(i + 1):
            q = p if i == 0 else (p * (1 - rho) + j * rho) / (1 - rho + i * rho)
            b2[j] += b[j] * (1 - p)
            b2[j + 1] += b[j] * p
            beta2[j] += beta[j] * (1 - q)
            beta2[j + 1] += beta[j] * q
        b, beta = b2, beta2
    shock = [x * (1 - rho) for x in b]
    shock[0] += rho * (1 - p)
    shock[-1] += rho * p
    return (
        p,
        raw,
        rho,
        dict(
            binomial=b,
            beta_binomial=beta,
            shock=shock,
            empirical=emp,
            shrinkage=[(x + y) / 2 for x, y in zip(b, emp)],
        ),
    )


saved = {
    (r["model"], r["formation"], r["scenario"], r["mode"], r["method"]): r for r in table("cells")
}
assert len(saved) == 1920
risk, events, results = {}, {}, {}
for m, form, s, mode in product(sorted(M), forms, sorted(S), ("ten_shot", "cold")):
    p, raw, rho, laws = independent_laws(m, form, s, mode)
    ys = np.array([yy[m, form, s][i] for i in range(11, 21)])
    N = n[s]
    events[m, form, s] = flags = ys < N / 2
    x = np.arange(N + 1)
    for method, law in laws.items():
        k = m, form, s, mode, method
        r = saved[k]
        assert sum(law) == 1 and sum(j * w for j, w in enumerate(law)) == p * N
        for col, ref in (("mean_fraction", p), ("raw_rho", raw), ("rho", rho)):
            close(r[col], ref)
        assert int(r["n_fit_scenarios"]) == 22
        assert int(r["n_mean_sessions"]) == (10 if mode == "ten_shot" else 110)
        pmf = np.array(law, dtype=float)
        for u, v_ in zip(r["pmf_0_through_n"].split("|"), law, strict=True):
            close(u, v_)
        risk[k] = float(sum(law[j] for j in x.tolist() if j < N / 2))

        a = np.mean(np.abs(x[None, :] - ys[:, None]) @ pmf)
        b = pmf @ np.abs(x[None, :] - x[:, None]) @ pmf
        rps = (a - 0.5 * b) / N
        brier = flags.mean() * (1 - 2 * risk[k]) + risk[k] ** 2
        results[k] = dict(rps=rps, brier=brier, predicted=risk[k], observed=flags.mean())
        for col, ref in results[k].items():
            close(r[col], ref)
        assert int(r["n_sessions"]) == 10 and int(r["n_events"]) == flags.sum()
print(
    "Verified 1,920 cell forecasts via rational arithmetic, Polya urn and energy score", flush=True
)

choice_results = {}
for r in table("decisions"):
    m, s, mode, method = (r[x] for x in ("model", "scenario", "mode", "method"))
    if method.startswith("always_"):
        pick = method[7:]
    else:
        risks = [risk[m, f, s, mode, method] for f in forms]
        pick = "team" if risks[1] + 1e-12 < risks[0] else "coordinator"
        close(r["risk_coordinator"], risks[0])
        close(r["risk_team"], risks[1])
    assert r["chosen"] == pick
    loss = events[m, pick, s].mean()
    oracle = min(events[m, f, s].mean() for f in forms)
    choice_results[m, "", s, mode, method] = dict(loss=loss, oracle=oracle, regret=loss - oracle)
    for col, ref in choice_results[m, "", s, mode, method].items():
        close(r[col], ref)
assert len(choice_results) == 1344
print("Verified 1,344 decision cells", flush=True)

group_names = sorted({mech(s) for s in S})
rng = np.random.default_rng(20261226)
draws = rng.choice(12, size=(10000, 12), replace=True)


def subset(r):
    return [
        (m, r.get("formation", ""), s, r["mode"], r["method"])
        for m, s in product(sorted(M), sorted(S))
        if r["model"] in ("all", m)
    ]


for kind, data, metrics in (
    ("scores", results, ("rps", "brier")),
    ("policy", choice_results, ("regret",)),
):
    for row in table(kind):
        ids = subset(row)
        assert len(ids) * 10 == int(row["n_sessions"])
        for col in data[ids[0]]:
            close(row[col], statistics.mean(data[i][col] for i in ids))
        for metric in metrics:
            grouped = defaultdict(list)
            for i in ids:
                grouped[mech(i[2])].append(data[i][metric] - data[(*i[:-1], "binomial")][metric])
            vector = np.array([statistics.mean(grouped[j]) for j in group_names])
            close(row[metric + "_delta"], vector.mean())
            lo, hi = np.percentile(vector[draws].mean(axis=1), [2.5, 97.5])
            close(row[metric + "_lo"], lo)
            close(row[metric + "_hi"], hi)
            assert int(row["n_boot"]) == 10000
print("Verified 170 aggregate scores or decisions and all paired intervals", flush=True)
for row in table("calibration"):
    pool = subset(row)
    ids = [
        i
        for i in pool
        if (float(row["lower"]) <= risk[i] < float(row["upper"]))
        or (risk[i] == float(row["upper"]) == 1)
    ]
    close(row["weight"], len(ids) / len(pool))
    assert len(ids) * 10 == int(row["n_sessions"])
    if ids:
        for col in ("predicted", "observed"):
            close(row[col], statistics.mean(results[i][col] for i in ids))
print("Verified all conditional reliability means and bin weights", flush=True)


models, mechanisms, sizes, train, test, log = c.read_archive(c.ARCHIVE)


def freeze(training):
    return {
        (key(meta), meta["mode"]): (meta, {j: p.tobytes() for j, p in laws.items()})
        for meta, laws in c.fit(models, mechanisms, sizes, training)
    }


orig = freeze(train)
for k in test:
    test[k] = {i: 0 for i in test[k]}
assert freeze(train) == orig
for held in mechanisms:
    altered = {k: ((0,) * 10 if mech(k[2]) == held else y) for k, y in train.items()}
    perturbed = freeze(altered)
    for (k, mode), (meta, laws) in orig.items():
        if mech(k[2]) == held:
            newmeta, newlaws = perturbed[k, mode]
            assert meta["raw_rho"] == newmeta["raw_rho"]
            if mode == "cold":
                assert (newmeta, newlaws) == (meta, laws)
print("All 12 cold folds and dispersion fits invariant to held-out mechanism mutation")
