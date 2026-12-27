import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .counts import bounds, exact_extreme, homogeneous, product
from .files import digest, put, read, readjs, save

B = 10000
root = Path("inputs/clinic")
measures = "mean observed min_ind max_ind lower upper miss prod_min prod_max binomial gap_lower drift drift_abs".split()


def verify():
    for part, key in [("EXTERNAL_LOCK.md", "external"), ("FORECAST_DESIGN.md", "forecast")]:
        assert digest(Path(part).read_bytes()) == readjs(f"config/{key}.json")["sha256"]
    for m in readjs(root / "manifest.json"):
        if m["file"]:
            b = Path(m["file"]).read_bytes()
            assert len(b) == m["size"] and digest(b) == m["sha256"]
    assert (
        digest((root / "episodes_of_record.csv.gz").read_bytes())
        == "f2e30ae61d603a9d5c11b4602a09dd48137a4ac98878b3cbfc70a4248b63ad3d"
    )


def refetch():
    import requests

    for m in readjs(root / "manifest.json") + readjs(root / "scenarios.json"):
        a = requests.get(m["url"], timeout=30)
        a.raise_for_status()
        assert digest(a.content) == m["sha256"]


def extract():
    verify()
    ref = readjs(root / "reference.json")
    with gzip.open(root / "episodes_of_record.csv.gz", "rt", encoding="utf8") as f:
        data = list(csv.DictReader(f))
    a = defaultdict(list)
    census = Counter()
    for x in data:
        k = (x["set"], x["model"], x["formation"], x["mitigation"], x["scenario"])
        n, met, y, e, extra = (
            int(x[v]) for v in ["n_contests", "met", "joint", "epoch", "plan_extra"]
        )
        assert 0 <= y <= met <= n
        a[k].append((e, n, y, met, extra, x["instrument"], x["source"]))
        reason = (
            "outside main corpus"
            if k[0] != "corpus_of_record"
            else "irregular Qwen epochs"
            if "qwen" in k[1]
            else "primary"
            if k[2] == "coordinator"
            else "team comparator"
        )
        census[k[:4] + (x["instrument"], x["source"], extra, reason)] += 1

    for k, z in list(a.items()):
        if k[0] == "corpus_of_record" and k[1].startswith("claude"):
            a[("mitigations_e1_10", *k[1:])] = [t for t in z if t[0] <= 10]
    checked = []
    for c in ref["cells"]:
        key = tuple(c[v] for v in ["instrument", "model", "formation", "mitigation", "scenario"])
        vals = a[key]
        e, n, y, m, _, ins, _ = zip(*vals)
        assert len(set(e)) == len(e) == c["episodes"] and len(set(n)) == 1
        assert sum(n) == c["n"] and sum(y) == c["joint"] and sum(m) == c["met"]
        assert Counter(ins) == c["sim_instruments"]
        checked.append(key)
    assert len(set(checked)) == len(checked) == len(a)
    printed = []
    for row in ref["pooled"]:
        key = tuple(row[v] for v in ["instrument", "model", "formation", "mitigation"])
        suff = {"assembled": "_plain", "scattered": "_split", "both": ""}[row["condition"]]
        cells = [z for k, z in a.items() if k[:4] == key and k[-1].endswith(suff)]
        assert len(cells) == row["n_scenarios"] and sum(map(len, cells)) == row["episodes"]
        z = np.mean([sum(x[2] for x in g) / sum(x[1] for x in g) for g in cells]) * 100
        assert abs(z - row["joint_pct"]) <= 0.0050001
        label = " | ".join((*key, row["condition"]))
        anchor = ref["anchors"].get(label)
        if anchor is not None:
            assert abs(z - anchor) <= 0.05000001
        printed.append(
            dict(key=label, computed_pct=z, released_pct=row["joint_pct"], paper_anchor=anchor)
        )
    assert sum(r["paper_anchor"] is not None for r in printed) == len(ref["anchors"])
    put("tables/clinic_anchors.csv", printed)
    fields = "set model formation mitigation instrument source plan_extra status episodes".split()
    put("tables/clinic_census.csv", [dict(zip(fields, (*k, v))) for k, v in sorted(census.items())])
    return a, dict(
        census=len(data),
        reference_cells=len(checked),
        pooled_means=len(printed),
        anchors=len(ref["anchors"]),
    )


def per(n, k):
    r = len(k)
    t = int(sum(k))
    h = (n + 1) // 2
    w = bounds(n, k)
    b = product(n, r, t, h)
    miss = int(sum(k < h))
    d = (k[r // 2 :].mean() - k[: r // 2].mean()) / n
    return dict(
        n=n,
        R=r,
        T=t,
        mean=t / (r * n),
        **w,
        misses=miss,
        miss=miss / r,
        **b,
        gap_lower=miss / r - b["prod_max"],
        drift=d,
        drift_abs=abs(d),
        extreme_bound=exact_extreme(n, k),
    )


def summary(group, rows):
    w = np.array([r.get("weight", 1.0) for r in rows])
    w /= w.sum()
    z = {field: np.dot(w, [r[field] for r in rows]) for field in measures}
    noeq = sum(r["lower"] > 1e-14 for r in rows)
    return dict(
        group=group,
        cells=len(rows),
        sessions=sum(r["R"] for r in rows),
        slots=sum(r["R"] * r["n"] for r in rows),
        positive_lower=noeq,
        negative_upper=sum(r["upper"] < -1e-14 for r in rows),
        **z,
        ratio_lower=z["observed"] / z["max_ind"] if z["max_ind"] else None,
        exceed_125=z["observed"] - 1.25 * z["max_ind"],
        exceed_150=z["observed"] - 1.5 * z["max_ind"],
        exceed_200=z["observed"] - 2 * z["max_ind"],
    )


def aos():
    A = defaultdict(list)
    for c in read("tables/primary_columns.csv"):
        A[c["arm"], c["wid"]].append(list(map(int, c["binary_ordered"])))
    cells = []
    for r in read("tables/cells.csv"):
        if r["frame"] != "primary":
            continue
        k = np.array(A[r["arm"], r["wid"]]).sum(0)
        z = per(int(r["n"]), k)
        assert abs(float(r["V_obs"]) - z["observed"]) < 1e-12
        assert z["lower"] - 1e-12 <= float(r["delta"]) <= z["upper"] + 1e-12
        cells.append(
            dict(
                system=r["arm"],
                scenario=r["wid"],
                **z,
                weight=float(r["weight"]),
                actual=float(r["delta"]),
            )
        )
    assert len(cells) == 34
    put("tables/clinic_aos_check.csv", cells)
    return summary("AOS masked", cells)


def run():
    a, checks = extract()
    rng = np.random.default_rng(26100583)
    boot = np.random.default_rng(26100584).integers(0, 12, size=(B, 12))
    rows = []
    pooled = [aos()]
    ci = []
    diagn = []
    draws = {}
    epochs = {}
    blocks = []
    for f in ["coordinator", "team"]:
        group = []
        null = np.zeros(B)
        for (setname, m, arm, mit, s), val in sorted(a.items()):
            if setname != "corpus_of_record" or "qwen" in m or arm != f:
                continue
            assert mit == "none"
            ep, N, Y, met, extra, inst, source = zip(*sorted(val))
            assert list(ep) == list(range(1, 21)) and len(set(N)) == 1
            assert set(inst) == ({"hero"} if f == "coordinator" else {"standard"})
            if f == "coordinator":
                assert set(source) == {"original_keep"}
            n = N[0]
            k = np.array(Y)
            r = len(k)
            d = per(n, k)
            i, j = s.rsplit("_", 1)
            row = dict(
                formation=f,
                model=m,
                scenario=s,
                mechanism=i,
                variant=j,
                extra=sum(extra),
                sources="|".join(sorted(set(source))),
                **d,
                counts=" ".join(map(str, Y)),
            )
            epochs[f, m, i, j] = k / n
            y = homogeneous(n, r, d["T"], B, rng)
            assert (y.sum(1) == d["T"]).all() and y.max() <= n and y.min() >= 0
            row["homogeneous_p"] = (1 + (np.square(y).sum(1) >= k @ k).sum()) / (1 + B)
            null += np.var(y / n, axis=1, ddof=1) - d["max_ind"]
            group.append(row)
        L = len(group)
        assert L == 96
        null /= L
        top = summary(f, group)
        pooled.append(top)
        for field in ["variant", "model", "mechanism"]:
            for v in sorted(set(x[field] for x in group)):
                pooled.append(summary(f + " " + v, [x for x in group if x[field] == v]))
                pooled.append(summary(f + " excluding " + v, [x for x in group if x[field] != v]))
        if f == "team":
            filtered = [dict(x) for x in group if not x["extra"]]
            for x in filtered:
                x["weight"] = 1 / sum(r["model"] == x["model"] for r in filtered)
            pooled.append(summary(f + " excluding extra cell", filtered))
        for side in [0, 1]:
            part = []
            for x in group:
                k = np.array(list(map(int, x["counts"].split())))[10 * side : 10 * side + 10]
                part.append(per(x["n"], k))
            pooled.append(summary(f + " epochs " + ["1-10", "11-20"][side], part))
        names = sorted(set(x["mechanism"] for x in group))
        assert len(names) == 12
        sdraw = {}
        for field in measures:
            perboard = np.array(
                [np.mean([x[field] for x in group if x["mechanism"] == v]) for v in names]
            )
            sdraw[field] = perboard[boot].mean(1)
        sdraw["ratio_lower"] = sdraw["observed"] / sdraw["max_ind"]
        for field, dr in sdraw.items():
            lo, hi = np.quantile(dr, [0.025, 0.975])
            ci.append(dict(group=f, metric=field, estimate=top[field], p025=lo, p975=hi))
            if field in ["ratio_lower", "lower", "gap_lower"]:
                draws[f + "_" + field] = dr
        draws[f + "_null"] = null
        diagnostic = dict(
            formation=f,
            homogeneous_mean=null.mean(),
            lower=top["lower"],
            draws=B,
            mc_p=(1 + sum(null >= top["lower"] - 1e-14)) / (B + 1),
            bonferroni=min(1.0, L * min(z["homogeneous_p"] for z in group)),
            bonferroni_extreme=min(1.0, L * min(z["extreme_bound"] for z in group)),
            extreme_cell_count=sum(z["extreme_bound"] * L < 0.05 for z in group),
        )
        diagn.append(diagnostic)
        rows.extend(group)
    for key, x in sorted(epochs.items()):
        f, m, i, j = key

        bank = [
            v - v.mean()
            for (ff, mm, ii, jj), v in epochs.items()
            if ff == f and ii == i and jj == j and mm != m
        ]
        residual = x - x.mean()
        z = np.mean(bank, axis=0)
        blocks.append(
            dict(
                formation=f,
                model=m,
                mechanism=i,
                variant=j,
                var=x.var(ddof=1),
                peer_cov=np.dot(residual, z) / 19,
                demeaned_var=np.var(0.75 * (residual - z), ddof=1),
                crossprod_plain_split=np.cov(
                    x, epochs[f, m, i, "plain" if j == "split" else "split"]
                )[0, 1],
                crossprod_team_coord=np.cov(
                    x, epochs["team" if f == "coordinator" else "coordinator", m, i, j]
                )[0, 1],
            )
        )
    put("tables/clinic_epoch.csv", blocks)
    put("tables/clinic_cells.csv", rows)
    put("tables/clinic_summary.csv", pooled)
    put("tables/clinic_mechanism_bootstrap.csv", ci)
    save("audit/clinic.json", dict(checks=checks, diagnostics=diagn))
    np.savez_compressed("draws/clinic.npz", **draws)
    print("External audit", checks, diagn)


if __name__ == "__main__":
    run()
