import json
from collections import Counter
from itertools import permutations
from pathlib import Path

import numpy as np

from .files import digest, put

folder = Path("inputs/telecom")


def load(name):
    return [json.loads(x) for x in (folder / (name + ".jsonl")).read_bytes().splitlines()]


B = 10000


def summarize(label, data, tasks, rng):
    sys = sorted(set(d["system"] for d in data))
    keys = sorted(set(d["workload"] for d in data))
    f = Counter(d["system"] for d in data)

    perm = np.array(list(permutations(range(4))))
    global_perm = np.zeros((24, 3))
    null = np.zeros((B, 3))
    cells = []
    distributions = []
    for d in data:
        m = d["system"]
        w = d["workload"]
        x = np.array(d["Y"])
        wt = 1 / (len(sys) * f[m])
        if label != "all":
            fields = [d["families"].index(i) for i in ["device", "account"]]
            x = x[:, fields]
        r, n = x.shape
        assert r == 4 and n in (2, 3) and d["trial_ids"] == list("0123")
        k = x.sum(1)
        A = (k / n).var(ddof=1)
        I = x.var(0, ddof=1).sum() / n**2
        p = np.ones(1)
        for v in x.mean(0):
            p = np.convolve(p, [1 - v, v])
        assert abs(p.sum() - 1) < 1e-12 and abs(p @ np.arange(n + 1) - k.mean()) < 1e-12
        ref = p[2 * np.arange(n + 1) < n].sum()
        miss = (2 * k < n).mean()
        full = p[-1]
        got = (k == n).mean()
        assert abs(2 * np.triu(np.cov(x.T), 1).sum() / n**2 - (A - I)) < 1e-11
        cells.append(
            dict(
                panel=label,
                system=m,
                task=w,
                issue=tasks[w]["issue"],
                R=r,
                n=n,
                weight=wt,
                mean=x.mean(),
                observed=A,
                independent=I,
                delta=A - I,
                miss=miss,
                ref=ref,
                gap=miss - ref,
                all_pass=got,
                product_all=full,
                all_gap=got - full,
            )
        )
        for j, h in enumerate(p):
            distributions.append(
                dict(panel=label, system=m, task=w, k=j, seen=int(sum(k == j)), R=r, reference=h)
            )

        def metrics(M):
            return np.stack(
                [(M / n).var(1, ddof=1) - I, (2 * M < n).mean(1) - ref, (M == n).mean(1) - full],
                axis=1,
            )

        Y = np.stack([col[perm[rng.integers(24, size=B)]] for col in x.T], axis=-1)
        assert np.all(Y.sum(axis=1) == x.sum(axis=0))
        null += wt * metrics(Y.sum(axis=2))
        if label != "all":
            global_perm += wt * metrics(x[:, 0] + x[:, 1][perm])
    draws = rng.integers(len(keys), size=(B, len(keys)))
    boot = np.zeros((B, 3))
    main = ["delta", "gap", "all_gap"]
    summaries = []
    for m in sys + ["pooled"]:
        part = [r for r in cells if m in (r["system"], "pooled")]
        z = {
            "panel": label,
            "system": m,
            "cells": len(part),
            "workloads": len(set(x["task"] for x in part)),
            "runs": len(part) * 4,
            "verdicts": sum(x["n"] * 4 for x in part),
        }
        for j in [
            "mean",
            "observed",
            "independent",
            "delta",
            "miss",
            "ref",
            "gap",
            "all_pass",
            "product_all",
            "all_gap",
        ]:
            z[j] = np.average([c[j] for c in part], weights=[c["weight"] for c in part])
        z["ratio"] = z["observed"] / z["independent"] if z["independent"] else None
        if m != "pooled":
            u = {c["task"]: c for c in part}
            mask = np.array([w in u for w in keys])[draws].sum(1)
            assert min(mask) > 0
            for j, field in enumerate(main):
                dr = np.array([u.get(w, {}).get(field, 0.0) for w in keys])[draws].sum(1) / mask
                boot[:, j] += dr / len(sys)
                z[field + "_lo"], z[field + "_hi"] = np.quantile(dr, [0.025, 0.975])
        else:
            for j, field in enumerate(main):
                z[field + "_lo"], z[field + "_hi"] = np.quantile(boot[:, j], [0.025, 0.975])
                z[field + "_independent_p"] = (1 + sum(null[:, j] >= z[field] - 1e-13)) / (B + 1)
                z[field + "_abs_p"] = (1 + sum(abs(null[:, j]) >= abs(z[field]) - 1e-13)) / (B + 1)
                z[field + "_null_mean"] = null[:, j].mean()
                if label != "all":
                    assert abs(global_perm[0, j] - z[field]) < 1e-12
                    z[field + "_shared_label_p"] = np.mean(global_perm[:, j] >= z[field] - 1e-13)
        summaries.append(z)
    block = (
        []
        if label == "all"
        else [
            dict(panel=label, permutation="".join(map(str, p)), **dict(zip(main, v)))
            for p, v in zip(perm, global_perm)
        ]
    )
    return cells, summaries, distributions, block, null, boot


def run():
    from .telecom import verify

    verify()
    assert (
        digest((folder / "cells.jsonl").read_bytes())
        == "ba2dd511544c6ca240d6138a7be8bb5588e7bdae66e2624045815694d3f12352"
    )
    tasks = {d["workload"]: d for d in load("tasks")}
    a = load("cells")
    rng = np.random.default_rng(25060798)
    records = [[], [], [], []]
    draws = {}
    for label in ["all", "both", "service"]:
        data = [
            x
            for x in a
            if label == "all"
            or (
                len(set(x["families"])) == 2
                and (label == "both" or tasks[x["workload"]]["issue"] == "service")
            )
        ]
        out = summarize(label, data, tasks, rng)
        for l, z in zip(records, out[:4]):
            l.extend(z)
        draws[label + "_null"] = out[-2]
        draws[label + "_bootstrap"] = out[-1]
    for k, z in zip(("cells", "summary", "pmf", "shared"), records):
        put(f"tables/telecom_{k}.csv", z)
    np.savez_compressed("draws/telecom.npz", **draws)


if __name__ == "__main__":
    run()
