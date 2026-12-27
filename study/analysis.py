import itertools
from collections import defaultdict
from math import fsum, sqrt
from statistics import mean

import numpy as np

from .compute import bootstrap, pb, pval, score, shuffles, weights
from .files import digest, put, read, save, writegz
from .records import epoch, frac, group, process, reason, yes


def audit_grid(grid, cat, cfg):
    cells = []
    ledger = []
    excluded = []
    means = []
    by = defaultdict(list)
    for w0, ts in cat.items():
        w = w0[0]
        tier = ts[0]["tier"]
        for arm in cfg["arms"]:
            grid[tier, arm, "native", w, False]
    for key in sorted(grid):
        tier, arm, policy, w, repair = key
        vv = sorted(grid[key], key=lambda v: (v[0]["start"], v[0]["trial_id"]))
        records = [z[0] for z in vv]
        items = [z[1] for z in vv]
        n = sum(not z["excluded"] for z in cat[w,])
        R = len(vv)
        flags = []

        def different(k):
            return len({x[k] for x in records}) > 1

        if R < cfg["minimum_R"]:
            flags.append("R<3")
        if n < cfg["minimum_n"]:
            flags.append("n<2")
        if any(not x["valid_mask"] for x in records):
            flags.append("invalid_verifier")
        if different("design_id"):
            flags.append("design_changed")
        basic = not flags
        if different("config_id"):
            flags.append("mixed_service_or_proxy")
        same = not flags
        if any(not x["mem_complete"] for x in records):
            flags.append("incomplete_memory")
        if any(x["overrun"] for x in records):
            flags.append("uncertain_R2_time")
        strict = not flags
        primary = strict and tier == "medium" and policy == "native" and not repair
        if not flags or basic:
            assert all(
                [x["workload_task_instance_id"] for x in q]
                == [t["slot"] for t in cat[w,] if not t["excluded"]]
                for q in items
            )
        cens = (
            "repair_block"
            if repair
            else "secondary_tier_or_policy"
            if tier != "medium" or policy != "native"
            else ""
        )
        m = dict(
            tier=tier,
            arm=arm,
            policy=policy,
            wid=w,
            repair=repair,
            expected_R=3,
            R=R,
            full_n=len(cat[w,]),
            n=n,
            expected_rows=3 * len(cat[w,]),
            observed_rows=sum(x["observed"] for x in records),
            expected_eligible=3 * n,
            observed_eligible=sum(len(z) for z in items),
            technical_or_absent=max(0, 3 - R),
            reason="|".join(flags),
            primary=primary,
            strict=strict,
            same_service=same,
            reconstruction=basic,
            post=sum(x["post_events"] > 0 for x in records),
            overruns=sum(x["overrun"] for x in records),
            incomplete=sum(not x["mem_complete"] for x in records),
            redo=sum("redo" in x["job"] for x in records),
            checksums="|".join(sorted({x["checksum"] for x in records})),
            config_count=len({x["config_id"] for x in records}),
            trials="|".join(x["trial_id"] for x in records),
            slot_ids="|".join(t["slot"] for t in cat[w,] if not t["excluded"]),
            missing_reason=(
                "H.7 Codex setup failure"
                if R == 0 and arm == "codex"
                else "not in retained manifest"
                if R < 3
                else ""
            ),
        )
        ledger.append(m)
        if not primary:
            excluded.extend(
                dict(
                    trial_id=x["trial_id"],
                    scope=cens or "primary_grid",
                    reason=m["reason"] or "other frame",
                    wid=w,
                    arm=arm,
                    policy=policy,
                )
                for x in records
            )
        if not vv:
            continue
        cells.append(
            dict(
                m=m,
                r=records,
                t=items,
                conflict=len(set(cfg["conflict"]) & set(m["slot_ids"].split("|"))) > 1,
            )
        )
        if not repair:
            by[tier, arm, policy].append((records, items))
    assert len({(c["m"]["arm"], c["m"]["wid"]) for c in cells if c["m"]["primary"]}) == sum(
        c["m"]["primary"] for c in cells
    )
    put("audit/matrices.csv", ledger)
    put("audit/excluded_trials.csv", excluded)
    for (tier, arm, policy), cc in sorted(by.items()):
        native = policy == "native"
        target = (
            (cfg[tier][arm][1] if native else cfg["policies"][tier].get(policy))
            if tier in cfg["policies"]
            else None
        )
        iso = cfg[tier][arm][0] if native and tier in cfg["policies"] else None
        vals = {
            k: 100 * mean(mean(z["paper_map_" + k] for z in rows) for rows, t in cc)
            for k in [
                "raw",
                "nominal",
                "scaled",
                "conservative",
                "scaled_conservative",
                "whole",
                "whole_conservative",
            ]
        }

        catalogs = []
        for r, t in cc:
            wid = r[0]["workload_id"]
            entries = {u["logical_task_id"]: u for row in t for u in row}
            expected = [v["slot"] for v in cat[wid,] if not v["excluded"]]
            assert set(entries) == set(expected)
            catalogs.append([entries[k] for k in expected])
        test = lambda tag: [
            u["isolated_mean"] for ts in catalogs for u in ts if u["isolated_match"] == tag
        ]

        def isomean(tr):
            a = [u["isolated_mean"] for u in tr if u["isolated_mean"] is not None]
            return mean(a) if a else float("nan")

        bridged = 100 * mean(isomean(ts) for ts in catalogs)
        means.append(
            dict(
                tier=tier,
                arm=arm,
                policy=policy,
                workloads=len(cc),
                trials=sum(len(v) for v, t in cc),
                paper_stream=target,
                unresolved_rows=sum(a["paper_map_n"] - a["eligible"] for r, t in cc for a in r),
                **vals,
                nominal_diff_pp=vals["nominal"] - target if target else None,
                within_rounding=abs(vals["nominal"] - target) <= 0.0500001 if target else None,
                paper_isolated=iso,
                isolated_bridge=bridged,
                isolated_diff_pp=bridged - iso if iso else None,
                hash_slots=len(test("hash")),
                id_only_slots=len(test("ID_only")),
                unmatched=len(test("none")),
                post=sum(x["post_events"] > 0 for r, t in cc for x in r),
                overrun=sum(x["overrun"] for r, t in cc for x in r),
                diagnostic_execution_overruns=sum(
                    yes(x["diagnostic_cut"]) for r, t in cc for x in r
                ),
            )
        )
    put("audit/published_means.csv", means)
    return cells


def frames(cells, cfg):
    base = [c for c in cells if not c["m"]["repair"]]
    med = [c for c in base if c["m"]["tier"] == "medium" and c["m"]["policy"] == "native"]
    primary = [c for c in med if c["m"]["primary"]]
    same = [c for c in med if c["m"]["same_service"]]
    relaxed = [c for c in med if c["m"]["reconstruction"]]
    common = set.intersection(
        *[{c["m"]["wid"] for c in primary if c["m"]["arm"] == s} for s in cfg["arms"]]
    )

    def add(name, cc, metric="official_reward", rule="all", binary=True):
        return (name, cc, metric, rule, binary)

    yield add("primary", primary)
    yield add("continuous", primary, binary=False)
    yield add("claimed", primary, "claimed")
    yield add("no_post", [c for c in primary if not c["m"]["post"]])
    yield add("common_support", [c for c in primary if c["m"]["wid"] in common])
    yield add("no_collision_workloads", [c for c in primary if not c["conflict"]])
    yield add("omit_collision_slots", primary, rule="collision")
    yield add("strict_config_nominal", same, "nominal")
    yield add("strict_config_raw", same, "raw")
    yield add("relaxed_no_overrun", [c for c in relaxed if not c["m"]["overruns"]], "raw")
    yield add("relaxed_no_post", [c for c in relaxed if not c["m"]["post"]], "nominal")
    yield add(
        "relaxed_no_memory_flags",
        [c for c in relaxed if not c["m"]["overruns"] and not c["m"]["incomplete"]],
        "raw",
    )
    yield add("release_claimed", relaxed, "claimed")
    for tier in ["medium", "heavy", "heavy-plus"]:
        s = {"medium": "release", "heavy": "heavy", "heavy-plus": "thirty"}[tier]
        cc = [
            c
            for c in base
            if c["m"]["tier"] == tier and c["m"]["policy"] == "native" and c["m"]["reconstruction"]
        ]
        for metric in [
            "nominal",
            "scaled",
            "raw",
            "conservative",
            "scaled_conservative",
            "whole",
            "whole_conservative",
        ]:
            yield add(s + "_" + metric, cc, metric)
        for metric in ["nominal", "raw"]:
            yield add(s + "_" + metric + "_continuous", cc, metric, binary=False)
        if tier != "medium":
            yield add(s + "_strict", [c for c in cc if c["m"]["strict"]])
            yield add(
                s + "_strict_family",
                [c for c in cc if c["m"]["strict"]],
                "official_reward",
                "unique",
            )
            for metric in ["nominal", "raw", "whole"]:
                yield add(s + "_family_" + metric, cc, metric, "unique")
            yield add(s + "_claimed", cc, "claimed")
            yield add(s + "_no_post", [c for c in cc if not c["m"]["post"]], "nominal")
            yield add(s + "_no_overrun", [c for c in cc if not c["m"]["overruns"]], "raw")
        for policy in ["guidance", "fixed-k2", "serial", "burst"]:
            if tier == "heavy-plus" or (policy == "burst" and tier == "medium"):
                continue
            matched = []
            for c in base:
                m = c["m"]
                if m["tier"] != tier or m["policy"] != policy or not m["reconstruction"]:
                    continue
                comp = next(
                    (z for z in cc if z["m"]["arm"] == "glm" and z["m"]["wid"] == m["wid"]), None
                )
                if not comp:
                    continue
                assert (
                    m["checksums"] == comp["m"]["checksums"]
                    and m["slot_ids"] == comp["m"]["slot_ids"]
                )
                assert (c["r"][0]["limit_s"], c["r"][0]["agent_cap"]) == (
                    comp["r"][0]["limit_s"],
                    comp["r"][0]["agent_cap"],
                )
                matched.append(c)
            for metric in ["nominal", "raw", "whole"]:
                yield add("policy_" + tier + "_" + policy + "_" + metric, matched, metric)
    yield add(
        "heavy_repair",
        [c for c in cells if c["m"]["repair"] and c["m"]["reconstruction"]],
        "nominal",
    )
    yield add("isolated_hash_subset", primary, rule="hash")
    yield add("isolated_bridge", primary, rule="match")
    for rule in ["fixed_hash", "fixed_match", "first_hash", "first_match"]:
        yield add("isolated_" + rule, primary, rule=rule)


def matrix(c, metric, rule, binary, cfg):
    t = c["t"][0]
    used = []
    for i, u in enumerate(t):
        if rule == "unique" and u["logical_task_id"] != min(
            v["logical_task_id"] for v in t if v["family"] == u["family"]
        ):
            continue
        if rule == "collision" and c["conflict"] and u["logical_task_id"] in cfg["conflict"]:
            continue
        if rule.endswith("hash") and u["isolated_match"] != "hash":
            continue
        if rule.endswith("match") and u["isolated_p"] is None:
            continue
        if rule.startswith("fixed_") and not u["isolated_fixed"]:
            continue
        used.append(i)
    y = np.asarray([[row[i][metric] for i in used] for row in c["t"]], float)
    assert np.isfinite(y).all()
    if binary:
        y = (y == 1).astype(float)
    return y, [t[i] for i in used]


def aggregate(xs):
    if not xs:
        return {}
    w = weights(xs)
    out = dict(
        cells=len(xs),
        systems=len(set(x["arm"] for x in xs)),
        workloads=len(set(x["wid"] for x in xs)),
        trials=sum(x["R"] for x in xs),
        slots=sum(x["n"] for x in xs),
        observations=sum(x["R"] * x["n"] for x in xs),
        positive=sum(x["delta"] > 1e-13 for x in xs),
        negative=sum(x["delta"] < -1e-13 for x in xs),
        zero_denominator=sum(x["V_ind"] == 0 for x in xs),
        informative=sum(x["variable"] >= 2 for x in xs),
    )
    for k in [
        "V_obs",
        "V_ind",
        "delta",
        "mean",
        "margin15",
        "tail",
        "ref",
        "tail_gap",
        "iso_mean",
        "iso_ref",
        "iso_shift",
    ]:
        if all(k in x for x in xs):
            out[k] = fsum(a * x[k] for a, x in zip(w, xs))
    out["ratio"] = frac(out["V_obs"], out["V_ind"])
    if "tail" in xs[0]:
        out["misses_unweighted"] = sum(x["misses"] for x in xs)
    return out


def compare(cells, cfg):
    B = cfg["B"]
    seed = cfg["seed"]
    summary = []
    results = []
    pmfs = []
    systems = []
    trials = []
    pairs = []
    nulls = []
    other = []
    primary = []
    seedmap = {}
    cuts = []
    nblock = 0
    joined = []
    for name, cc, key, rule, binary in frames(cells, cfg):
        seedmap[name] = [seed, int(digest(name.encode())[:8], 16)]
        rng = np.random.default_rng(seedmap[name])
        rg2 = np.random.default_rng([seed, 71])
        ds = []
        ts = []
        bd = []
        bt = []
        xs = []
        om = 0
        for c in cc:
            m = c["m"]
            y, selected = matrix(c, key, rule, binary, cfg)
            if y.shape[1] < cfg["minimum_n"]:
                om += 1
                continue
            st = score(y, binary)
            n = st["n"]
            r = st["R"]
            label = dict(frame=name, arm=m["arm"], wid=m["wid"])
            rec = dict(
                **label,
                **st,
                metric=key,
                binary=binary,
                policy=m["policy"],
                tier=m["tier"],
                post=m["post"],
                overruns=m["overruns"],
                slots="|".join(t["logical_task_id"] for t in selected),
                trials=m["trials"],
            )
            d, t = shuffles(y, rng, B, binary=binary)
            ds.append(d)
            rec.update(
                p_upper=pval(d, st["delta"]),
                p_abs=pval(d, st["delta"], True),
                shuffle_mean=d.mean(),
                shuffle_sd=d.std(),
            )
            if binary:
                ts.append(t)
                rec.update(tail_p=pval(t, st["tail_gap"]), tail_p_abs=pval(t, st["tail_gap"], True))
                pm = pb(y.mean(0))
                em = np.bincount(y.sum(1).astype(int), minlength=n + 1)
                isp = None
                if rule.endswith(("hash", "match")):
                    probs = [
                        q["isolated_first_p" if rule.startswith("first_") else "isolated_p"]
                        for q in selected
                    ]
                    isp = pb(probs)
                    rec.update(
                        iso_mean=mean(probs),
                        iso_ref=isp[: (n + 1) // 2].sum(),
                        iso_shift=st["ref"] - isp[: (n + 1) // 2].sum(),
                    )
                for k in range(n + 1):
                    pmfs.append(
                        dict(
                            **label,
                            n=n,
                            R=r,
                            k=k,
                            fraction=k / n,
                            observed_count=em[k],
                            observed_mass=em[k] / r,
                            reference_mass=pm[k],
                            isolated_mass=isp[k] if isp is not None else None,
                            miss=2 * k < n,
                        )
                    )
            if name == "primary":
                primary.append(rec)
                blocks = [z["job"] + "_" + z["start"][:10] for z in c["r"]]
                dd, tt = shuffles(y, rg2, B, blocks=blocks)
                bd.append(dd)
                bt.append(tt)
                rec.update(blocks="|".join(blocks), blocked_sd=dd.std())
                nblock += int(dd.std() > 1e-12)
                joined.extend(
                    (m["arm"], m["wid"], z["trial_id"], epoch(z["start"]), epoch(z["end"]))
                    for z in c["r"]
                )
            if name in ("primary", "release_nominal", "heavy_nominal", "thirty_nominal"):
                for i, (row, a) in enumerate(zip(y, c["r"])):
                    trial = dict(
                        **label,
                        trial=a["trial_id"],
                        trial_mean=row.mean(),
                        residual=row.mean() - y.mean(),
                        n=n,
                        count=int(row.sum()),
                        post=a["post_events"] > 0,
                    )
                    for k in ["claim_fraction", "half_fraction", "final_claim_fraction", "overrun"]:
                        trial[k] = a[k]
                        vals = [z[k] for z in c["r"]]
                        trial[k + "_resid"] = a[k] - mean(vals) if None not in vals else None
                    trials.append(trial)
                for i, j in itertools.combinations(range(r), 2):
                    row = dict(
                        **label,
                        earlier=c["r"][i]["trial_id"],
                        later=c["r"][j]["trial_id"],
                        dy=y[j].mean() - y[i].mean(),
                    )
                    for k in ["claim_fraction", "half_fraction", "final_claim_fraction", "overrun"]:
                        u, v = c["r"][i][k], c["r"][j][k]
                        row[k] = v - u if u != None and v != None else None
                    pairs.append(row)
            xs.append(rec)
        if not xs:
            summary.append(dict(frame=name, cells=0, omitted_small=om))
            continue
        w = weights(xs)
        for x, weight in zip(xs, w):
            x["weight"] = weight
        results.extend(xs)
        val = dict(frame=name, metric=key, binary=binary, omitted_small=om, **aggregate(xs))
        draws = w @ np.array(ds)
        sd = np.linalg.norm(w * np.array([x["null_sd"] for x in xs]))
        val.update(
            p_upper=pval(draws, val["delta"]),
            p_abs=pval(draws, val["delta"], True),
            null_mean=draws.mean(),
            null_sd=draws.std(),
            exact_null_sd=sd,
            null_lo=np.quantile(draws, 0.025),
            null_hi=np.quantile(draws, 0.975),
        )
        assert abs(draws.mean()) < 6 * sd / sqrt(B) + 1e-12
        if binary:
            tail = w @ np.array(ts)
            val.update(
                tail_p=pval(tail, val["tail_gap"]),
                tail_p_abs=pval(tail, val["tail_gap"], True),
                tail_null_mean=tail.mean(),
                tail_null_sd=tail.std(),
                tail_null_lo=np.quantile(tail, 0.025),
                tail_null_hi=np.quantile(tail, 0.975),
            )
            assert abs(tail.mean()) < 6 * tail.std() / sqrt(B) + 1e-12
        if name == "primary":
            bd = w @ np.array(bd)
            bt = w @ np.array(bt)
            val.update(
                blocked_center=bd.mean(),
                blocked_sd=bd.std(),
                blocked_p=pval(bd, val["delta"]),
                blocked_movable_cells=nblock,
                blocked_tail_center=bt.mean(),
                blocked_tail_p=pval(bt, val["tail_gap"]),
            )
            nulls = [
                dict(
                    draw=i + 1,
                    delta=draws[i],
                    tail_gap=tail[i],
                    blocked_delta=bd[i],
                    blocked_tail=bt[i],
                )
                for i in range(B)
            ]
            for a in cfg["practical"]:
                cuts.append(
                    dict(
                        ratio_target=a,
                        sd_target=sqrt(a),
                        target_delta=(a - 1) * val["V_ind"],
                        gap=val["V_obs"] - a * val["V_ind"],
                        ratio_exceeds=val["ratio"] >= a if val["ratio"] != None else None,
                    )
                )
        for (arm,), sub in group(xs, "arm").items():
            systems.append(dict(frame=name, arm=arm, **aggregate(sub)))
        summary.append(val)
        other.append(
            dict(frame=name, delta=draws.tolist(), tail_gap=tail.tolist() if binary else None)
        )
    put("tables/cells.csv", results)
    put("tables/summary.csv", summary)
    put("tables/systems.csv", systems)
    put("tables/distributions.csv", pmfs)
    put("tables/tolerance.csv", cuts)
    put("draws/primary_permutations.csv", nulls)
    save("draws/random_streams.json", seedmap)
    writegz("draws/all_permutations.jsonl.gz", other)
    put("tables/intake_residuals.csv", trials)
    put("tables/intake_pairs.csv", pairs)
    clocks = []
    for a, b in itertools.combinations(joined, 2):
        overlap = min(a[4], b[4]) - max(a[3], b[3])
        if overlap > 0:
            clocks.append(
                dict(
                    trial1=a[2],
                    trial2=b[2],
                    same_system=a[0] == b[0],
                    same_workload=a[1] == b[1],
                    same_cell=a[:2] == b[:2],
                    seconds=overlap,
                )
            )
    put("audit/concurrent_executions.csv", clocks)
    mechanism = []
    for (frame,), z in group(trials, "frame").items():
        for k in ["claim_fraction", "half_fraction", "final_claim_fraction", "overrun"]:
            pairs1 = [(r[k + "_resid"], r["residual"]) for r in z if r[k + "_resid"] is not None]
            if not pairs1:
                continue
            x, y = np.array(pairs1).T
            mechanism.append(
                dict(
                    frame=frame,
                    indicator=k,
                    trials=len(x),
                    nonconstant_trials=sum(abs(x) > 1e-12),
                    slope=frac(x @ y, x @ x),
                    correlation=frac(x @ y, sqrt(x @ x * (y @ y))),
                    mean=mean(r[k] for r in z if r[k] is not None),
                )
            )
    put("tables/mechanism.csv", mechanism)
    return primary, summary, results


def uncertainty(primary, cfg):
    wids = sorted(set(r["wid"] for r in primary))
    comp = {w: w for w in wids}
    for e in read("audit/overlap.csv"):
        i, j = e["left"], e["right"]
        if not int(e["n_shared"]) or i not in comp or j not in comp:
            continue
        a, b = comp[i], comp[j]
        for k in comp:
            if comp[k] == b:
                comp[k] = a
    put("audit/components.csv", [dict(wid=k, component=v) for k, v in comp.items()])
    bootstats = []
    for name, clusters in [("workload", None), ("component", comp)]:
        if clusters and len(set(comp.values())) < 6:
            continue
        w, rejected = bootstrap(
            primary,
            cfg["B"],
            np.random.default_rng([cfg["seed"], 101 if clusters is None else 102]),
            clusters,
        )
        cols = {
            k: w @ np.array([x[k] for x in primary])
            for k in ["V_obs", "V_ind", "delta", "mean", "tail", "ref", "tail_gap", "margin15"]
        }
        cols["ratio"] = np.divide(
            cols["V_obs"], cols["V_ind"], out=np.full(len(w), np.nan), where=cols["V_ind"] > 0
        )
        put(
            "draws/" + name + "_bootstrap.csv",
            (dict(draw=i + 1, **{k: col[i] for k, col in cols.items()}) for i in range(len(w))),
        )
        for k, col in cols.items():
            lo, med, hi = np.nanquantile(col, [0.025, 0.5, 0.975])
            bootstats.append(
                dict(
                    cluster=name,
                    key=k,
                    lo=lo,
                    median=med,
                    hi=hi,
                    sd=np.nanstd(col),
                    draws=len(w),
                    undefined=int(np.isnan(col).sum()),
                    redraw=rejected,
                )
            )
    put("tables/bootstrap_summary.csv", bootstats)
    leave = []
    for k in ["wid", "arm"]:
        for (id,), subset in sorted(group(primary, k).items()):
            leave.append(dict(by=k, omitted=id, **aggregate([x for x in primary if x[k] != id])))
    put("tables/leave_out.csv", leave)
    put(
        "tables/workloads.csv",
        [dict(wid=i, **aggregate(sub)) for (i,), sub in sorted(group(primary, "wid").items())],
    )
    return {x["key"]: [x["lo"], x["hi"]] for x in bootstats if x["cluster"] == "workload"}


def paired(results, cfg):
    frames = group(results, "frame")
    details = []
    aggregate_rows = []
    draws = []
    for (f,), xs in sorted(frames.items()):
        if not f.startswith("policy_"):
            continue
        _, tier, pol, metric = f.split("_")
        native = ("release_" if tier == "medium" else "heavy_") + metric
        comp = {z["wid"]: z for z in frames[native,] if z["arm"] == "glm"}
        rows = []
        for other in xs:
            x = comp[other["wid"]]
            assert x["slots"] == other["slots"]
            pair = dict(
                tier=tier,
                policy=pol,
                metric=metric,
                wid=x["wid"],
                n=x["n"],
                R_native=x["R"],
                R_policy=other["R"],
            )
            for k in ["mean", "delta", "tail", "ref", "tail_gap", "V_obs", "V_ind"]:
                pair[k + "_change"] = other[k] - x[k]
                pair[k + "_native"] = x[k]
                pair[k + "_policy"] = other[k]
            rows.append(pair)
            details.append(pair)
        rng = np.random.default_rng([cfg["seed"], int(digest(f.encode())[:8], 16), 501])
        n = len(rows)
        w = rng.multinomial(n, [1 / n] * n, size=cfg["B"]) / n
        v = dict(
            tier=tier,
            policy=pol,
            metric=metric,
            workloads=n,
            slots=sum(z["n"] for z in rows),
            trials=sum(z["R_policy"] + z["R_native"] for z in rows),
        )
        holder = {}
        for k in rows[0]:
            if k.endswith(("_native", "_policy", "_change")) and not k.startswith("R_"):
                v[k] = mean(q[k] for q in rows)
                if k.endswith("_change"):
                    m = w @ np.array([q[k] for q in rows])
                    v[k + "_lo"], v[k + "_hi"] = np.quantile(m, [0.025, 0.975])
                    holder[k] = m.tolist()
        aggregate_rows.append(v)
        draws.append(dict(frame=f, **holder))
    put("tables/paired_workloads.csv", details)
    put("tables/policies.csv", aggregate_rows)
    writegz("draws/paired_policies.jsonl.gz", draws)


def diagnostics(cells, results, primary, cfg, ind):
    use = [z for z in cells if z["m"]["primary"]]
    total = aggregate(primary)
    contrib = []
    for (wid,), vv in group(primary, "wid").items():
        part = sum(x["delta"] * x["weight"] for x in vv)
        contrib.append(
            dict(wid=wid, contribution=part, fraction=part / total["delta"], n_cells=len(vv))
        )
    put("tables/contributions.csv", contrib)

    k = max(contrib, key=lambda x: x["contribution"])["wid"]
    out = []
    for (frame,), rr in group(results, "frame").items():
        if not rr or rr[0]["tier"] != "medium" or rr[0]["policy"] != "native":
            continue
        sub = [x for x in rr if x["wid"] != k]
        if sub:
            out.append(dict(frame=frame, omitted=k, **aggregate(sub)))
    put("audit/postlock_influence.csv", out)

    repaired = []
    proxies = {}
    for (arm, s, h, package), v in group(
        [z for z in ind if z["eligible"]], "arm", "logical_task_id", "instruction_sha256", "package"
    ).items():
        jobs = group(v, "job")
        if any(z["repair"] for z in v):
            latest = max(jobs.values(), key=lambda q: max(a["start"] for a in q))
            for job, q in jobs.items():
                repaired.append(
                    dict(
                        arm=arm,
                        package=package,
                        slot=s,
                        job=job[0],
                        latest=q == latest,
                        n=len(q),
                        mean=mean(a["raw"] for a in q),
                        p=mean(a["full"] for a in q),
                    )
                )
        else:
            latest = [a for a in v if a["chosen"]]
        proxies[arm, s, h] = mean(z["raw"] for z in latest)
    put("audit/individual_repairs.csv", repaired)
    diag = []
    for arm in cfg["arms"]:
        for tier in ["medium", "heavy"]:
            cc = [
                c
                for c in cells
                if c["m"]["tier"] == tier
                and c["m"]["arm"] == arm
                and not c["m"]["repair"]
                and c["m"]["policy"] == "native"
            ]

            def alt(t):
                s = t["logical_task_id"]
                return proxies.get((arm, s, t["instruction_sha256"]), proxies.get((arm, s, "")))

            diag.append(
                dict(
                    arm=arm,
                    tier=tier,
                    paper=cfg[tier][arm][0],
                    base=100 * mean(mean(q["isolated_mean"] for q in z["t"][0]) for z in cc),
                    latest_repair=100 * mean(mean(alt(q) for q in z["t"][0]) for z in cc),
                )
            )
    put("audit/isolated_release_choices.csv", diag)

    pm = []
    for c in use:
        y, slots = matrix(c, "official_reward", "all", True, cfg)
        for col, q in enumerate(slots):
            pm.append(
                dict(
                    arm=c["m"]["arm"],
                    wid=c["m"]["wid"],
                    slot=q["logical_task_id"],
                    instruction_sha256=q["instruction_sha256"],
                    repeats=len(y),
                    ones=int(y[:, col].sum()),
                    binary_ordered="".join(str(int(z)) for z in y[:, col]),
                    isolated_match=q["isolated_match"],
                    isolated_fixed=q["isolated_fixed"],
                    isolated_configs=q["isolated_configs"],
                    isolated_checksums=q["isolated_checksums"],
                    isolated_first_p=q["isolated_first_p"],
                    isolated_first_n=q["isolated_first_n"],
                    isolated_n=q["isolated_n"],
                    isolated_p=q["isolated_p"],
                )
            )
    put("tables/primary_columns.csv", pm)

    ledger = read("audit/matrices.csv")
    falls = []
    xx = [x for x in ledger if x["tier"] == "medium" and x["policy"] == "native"]
    for name, condition in [
        ("release grid", lambda x: True),
        ("three repeats and verified mask", lambda x: x["reconstruction"] == "True"),
        ("same configuration", lambda x: x["same_service"] == "True"),
        ("complete memory samples", lambda x: x["incomplete"] == "0"),
        ("no uncertain overrun time", lambda x: x["primary"] == "True"),
        ("no post-phase activity", lambda x: x["post"] == "0"),
    ]:
        xx = [x for x in xx if condition(x)]
        falls.append(
            dict(
                condition=name,
                cells=len(xx),
                trials=sum(int(x["R"]) for x in xx),
                eligible_rows=sum(int(x["observed_eligible"]) for x in xx),
            )
        )
    put("audit/primary_flow.csv", falls)
    counts = []
    for (tier, arm, policy, repair), vv in group(ledger, "tier", "arm", "policy", "repair").items():
        counts.append(
            dict(
                tier=tier,
                arm=arm,
                policy=policy,
                repair=repair,
                expected_runs=sum(int(x["expected_R"]) for x in vv),
                actual_runs=sum(int(x["R"]) for x in vv),
                observed_slots=sum(int(x["observed_rows"]) for x in vv),
                valid_slots=sum(int(x["observed_eligible"]) for x in vv),
                strict_cells=sum(x["strict"] == "True" for x in vv),
                primary_cells=sum(x["primary"] == "True" for x in vv),
            )
        )
    put("audit/attempt_counts.csv", counts)

    groups = []
    for (setting, slot), a in group(read("inputs/zero_screen.csv"), "setting", "slot").items():
        groups.append(
            dict(
                setting=setting,
                slot=slot,
                reason=reason(slot, cfg),
                zeroes=len(a),
                **{
                    k: sum(x[k] == "True" for x in a)
                    for k in [
                        "read",
                        "ctrf",
                        "pytest_result",
                        "pytest_missing",
                        "child_missing",
                        "no_test_evidence",
                        "tail_only",
                        "interrupted",
                        "startup_failure",
                        "custom_result",
                    ]
                },
            )
        )
    put("audit/verifier_summary.csv", groups)


def run(cfg):
    from .independent import verify

    grid, cat, ind = process(cfg)
    cells = audit_grid(grid, cat, cfg)

    totals = [
        x
        for x in read("audit/published_means.csv")
        if x["tier"] == "medium" and x["policy"] == "native"
    ]
    assert len(totals) == 5 and all(x["within_rounding"] == "True" for x in totals)
    primary, summary, results = compare(cells, cfg)
    p = summary[0]
    assert p["systems"] >= cfg["system_floor"] and p["workloads"] >= cfg["workload_floor"]
    boot = uncertainty(primary, cfg)
    paired(results, cfg)
    diagnostics(cells, results, primary, cfg, ind)
    second = verify()
    gaps = {k: abs(p[k.removeprefix("N_")] - v) for k, v in second.items()}
    assert max(gaps.values()) < 1e-10
    save("audit/replay.json", dict(standalone=second, absolute_differences=gaps, tolerance=1e-10))
    save("tables/primary.json", dict(estimate=p, bootstrap=boot))
    from .diagnostics import run as postlock

    postlock()
    print(
        "Primary",
        p["cells"],
        p["trials"],
        p["delta"],
        p["ratio"],
        p["tail_gap"],
        "worst discrepancy",
        max(gaps.values()),
    )
