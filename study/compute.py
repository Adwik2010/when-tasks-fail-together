from itertools import combinations
from math import fsum

import numpy as np


def pb(p):
    p = np.asarray(p, float)
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("invalid marginal")
    mass = np.ones(1)
    for probability in p:
        mass = np.r_[mass * (1 - probability), 0.0] + np.r_[0.0, mass * probability]
    assert abs(mass.sum() - 1) < 1e-12 and abs(mass @ np.arange(len(mass)) - p.sum()) < 1e-11
    return mass


def check(y):
    y = np.asarray(y, float)
    if y.ndim != 2 or min(y.shape) < 2 or not np.isfinite(y).all() or y.min() < 0 or y.max() > 1:
        raise ValueError("incomplete or invalid matrix")
    return y


def score(y, binary=True):
    y = check(y)
    repeats, tasks = y.shape
    fractions = y.mean(1)
    task_variances = y.var(axis=0, ddof=1)
    observed = fractions.var(ddof=1)
    independent = task_variances.sum() / tasks**2
    covariance = np.cov(y.T, ddof=1)
    covariance_term = (
        2 * fsum(covariance[i, j] for i, j in combinations(range(tasks), 2)) / tasks**2
    )
    assert abs(observed - independent - covariance_term) < 1e-12

    null_variance = (
        4
        * fsum(task_variances[i] * task_variances[j] for i, j in combinations(range(tasks), 2))
        / (tasks**4 * (repeats - 1))
    )
    result = dict(
        R=repeats,
        n=tasks,
        variable=int((np.ptp(y, axis=0) > 0).sum()),
        mean=fractions.mean(),
        minimum=fractions.min(),
        maximum=fractions.max(),
        sd=np.sqrt(observed),
        V_obs=observed,
        V_ind=independent,
        delta=observed - independent,
        cov_check=covariance_term,
        ratio=observed / independent if independent > 0 else None,
        margin15=observed - 1.5 * independent,
        null_sd=np.sqrt(null_variance),
    )
    if binary:
        assert ((y == 0) | (y == 1)).all()
        mass = pb(y.mean(0))
        shortfall = 2 * y.sum(1) < tasks
        expected_shortfall = mass[2 * np.arange(tasks + 1) < tasks].sum()
        result.update(
            misses=int(shortfall.sum()),
            tail=shortfall.mean(),
            ref=expected_shortfall,
            tail_gap=shortfall.mean() - expected_shortfall,
        )
    return result


def shuffles(y, rng, B, blocks=None, binary=True):
    y = check(y)
    repeats, tasks = y.shape
    permutations = np.empty((B, repeats, tasks))
    if blocks is None:
        blocks = np.zeros(repeats, int)
    block = np.asarray(blocks)
    assert block.shape == (repeats,)
    for label in sorted(set(block)):
        indices = np.where(block == label)[0]
        group = y[indices]
        sample = rng.permuted(np.broadcast_to(group, (B, *group.shape)), axis=1)
        assert (np.sort(sample, axis=1) == np.sort(group, axis=0)).all()
        permutations[:, indices, :] = sample
    totals = permutations.sum(2)
    assert np.allclose(permutations.sum(1), y.sum(0), rtol=0, atol=1e-12)
    differences = totals.var(1, ddof=1) / tasks**2 - y.var(0, ddof=1).sum() / tasks**2
    if not binary:
        return differences, None
    expected_shortfall = pb(y.mean(0))[: (tasks + 1) // 2].sum()
    return differences, (2 * totals < tasks).mean(1) - expected_shortfall


def pval(null, stat, two=False):
    if two:
        null, stat = np.abs(null), abs(stat)
    return (1 + int((null >= stat - 1e-13).sum())) / (1 + len(null))


def weights(cells):
    systems = sorted(set(x["arm"] for x in cells))
    return np.array([1 / (len(systems) * sum(t["arm"] == x["arm"] for t in cells)) for x in cells])


def bootstrap(cells, rep, rng, clusters=None):
    systems = sorted(set(x["arm"] for x in cells))
    workload_ids = [x["wid"] if clusters is None else clusters[x["wid"]] for x in cells]
    ids = sorted(set(workload_ids))
    which = np.array([ids.index(i) for i in workload_ids])
    batches = []
    rejected = 0
    while sum(len(a) for a in batches) < rep:
        multiplicity = rng.multinomial(len(ids), np.repeat(1 / len(ids), len(ids)), size=rep)[
            :, which
        ].astype(float)
        valid = np.ones(rep, bool)
        for s in systems:
            j = np.array([c["arm"] == s for c in cells])
            counts = multiplicity[:, j].sum(1)
            valid &= counts > 0
            multiplicity[:, j] /= np.maximum(counts[:, None], 1) * len(systems)
        remaining = rep - sum(len(a) for a in batches)

        used = np.flatnonzero(valid)
        cutoff = used[remaining - 1] + 1 if len(used) >= remaining else len(valid)
        rejected += int((~valid[:cutoff]).sum())
        batches.append(multiplicity[:cutoff][valid[:cutoff]])
    weights = np.concatenate(batches)[:rep]
    assert np.allclose(weights.sum(1), 1)
    return weights, rejected


def fixtures(seed=1267):
    rng = np.random.default_rng(seed)
    tests = {}
    simple = {
        "constant": [[0, 1], [0, 1], [0, 1]],
        "exclusive": [[1, 0], [0, 1], [1, 0], [0, 1]],
        "reused_slot": [[1, 1], [1, 1], [0, 0]],
        "same_ratio_a": [[0, 0, 1], [0, 0, 1], [1, 1, 1]],
        "same_ratio_b": [[0, 0, 0], [0, 0, 0], [1, 1, 0]],
    }
    for name, y in simple.items():
        k = score(y)
        ds, ts = shuffles(y, rng, 10000)
        tests[name] = dict(
            delta=k["delta"],
            ratio=k["ratio"],
            tail_gap=k["tail_gap"],
            null_mean=ds.mean(),
            tail_null_mean=ts.mean(),
            p=pval(ds, k["delta"]),
        )
        assert abs(ds.mean()) < 0.012 and abs(ts.mean()) < 0.012
    assert tests["constant"]["ratio"] is None and tests["constant"]["delta"] == 0
    assert tests["exclusive"]["delta"] < 0 and tests["exclusive"]["ratio"] == 0
    assert (
        abs(tests["reused_slot"]["ratio"] - 2) < 1e-12
        and abs(tests["reused_slot"]["p"] - 1 / 3) < 0.025
    )
    assert tests["same_ratio_a"]["tail_gap"] > 0 > tests["same_ratio_b"]["tail_gap"]
    try:
        score([[1, 0], [0, np.nan], [1, 1]])
    except ValueError:
        tests["missing"] = "rejected"
    else:
        raise AssertionError("missingness")
    assert np.allclose(pb([0.25, 0.5, 0.75]), [0.09375, 0.40625, 0.40625, 0.09375])
    tests["hand_tail"] = {
        "p": [0.25, 0.5, 0.75],
        "pmf": pb([0.25, 0.5, 0.75]).tolist(),
        "strict_half": 0.5,
    }

    p = np.array([0.15, 0.3, 0.5, 0.7, 0.85, 0.95])
    for shock in [0, 0.2]:
        q = 1 - shock
        y = (rng.random((60000, len(p))) < p) & (rng.random((60000, 1)) >= shock)
        k = score(y)
        target = shock * q * (p.sum() ** 2 - p @ p) / len(p) ** 2
        assert abs(k["delta"] - target) < 0.0015
        tests["shared_shock" if shock else "heterogeneous_null"] = dict(
            n_runs=len(y), target=target, measured=k["delta"]
        )
    for shock in [0, 0.2]:
        ps = []
        diff = []
        for _ in range(300):
            z = []
            obs = []
            for j in range(12):
                y = (rng.random((3, len(p))) < p) & (rng.random((3, 1)) >= shock)
                z.append(shuffles(y, rng, 199)[0])
                obs.append(score(y)["delta"])
            diff.append(np.mean(obs))
            ps.append(pval(np.mean(z, 0), diff[-1]))
        tests["simulation_" + str(shock)] = {
            "simulations": len(ps),
            "cells": 12,
            "R": 3,
            "B": 199,
            "mean_delta": np.mean(diff),
            "rejection_at_05": np.mean(np.array(ps) <= 0.05),
        }
    assert abs(tests["simulation_0"]["mean_delta"]) < 0.004
    assert tests["simulation_0"]["rejection_at_05"] < 0.10
    assert tests["simulation_0.2"]["rejection_at_05"] > 0.45
    tests["scope"] = "Synthetic software tests only. No LLM outcomes."
    return tests
