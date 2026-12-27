import csv
import gzip
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

FORMATIONS = ("coordinator", "team")
BASE = ("binomial", "beta_binomial", "empirical")
METHODS = BASE + ("hurdle",)
PAIRS = [(m, "binomial") for m in METHODS[1:]] + [
    ("empirical", "beta_binomial"),
    ("hurdle", "empirical"),
    ("hurdle", "beta_binomial"),
]
STRATA = ("all", "any_zero", "no_zero")
SEED, DRAWS = 20261226, 10_000


def hurdle(n, mean, zero):
    mean, zero = Fraction(str(mean)), Fraction(str(zero))
    if n < 1 or not 0 <= zero <= 1 or not 1 - zero <= mean <= n * (1 - zero):
        raise ValueError("Infeasible mean and zero fraction")
    law = np.zeros(n + 1)
    law[0] = float(zero)
    if zero == 1:
        return law, None
    target = mean / (1 - zero)
    if target in (1, n):
        law[int(target)] = float(1 - zero)
        return law, float(target == n and n > 1)

    lo, hi = 0.0, 1.0
    for _ in range(80):
        p = (lo + hi) / 2
        if p in (lo, hi):
            break
        if n * p / -math.expm1(n * math.log1p(-p)) < float(target):
            lo = p
        else:
            hi = p
    law[1:] = [math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(1, n + 1)]
    law[1:] *= float(1 - zero) / math.fsum(law[1:])
    return law, p


def block(n, rows):
    ys = [int(r["joint"]) for r in rows]
    R, total = len(ys), sum(ys)

    q, rem = divmod(total, n)
    observed = R * sum(y * y for y in ys) - total * total
    maximal = (n - rem) * q * (R - q) + rem * (q + 1) * (R - q - 1)
    divisor = R * (R - 1) * n * n
    return dict(
        sessions=R,
        misses=sum(2 * y < n for y in ys),
        met_zero=sum(int(r["met"]) == 0 for r in rows),
        joint_zero=ys.count(0),
        joint_zero_met_positive=sum(y == 0 and int(r["met"]) > 0 for y, r in zip(ys, rows)),
        positive_misses=sum(0 < 2 * y < n for y in ys),
        plan_extra=sum(int(r["plan_extra"]) for r in rows),
        observed=observed / divisor,
        max_ind=maximal / divisor,
    )


def archive(root):
    episodes = defaultdict(dict)
    sizes = {}
    with gzip.open(root / "inputs/clinic/episodes_of_record.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if (
                r["model"].lower().startswith("qwen")
                or r["formation"] not in FORMATIONS
                or r["set"] != "corpus_of_record"
                or r["mitigation"] != "none"
            ):
                continue
            i, n = int(r["epoch"]), int(r["n_contests"])
            if not 1 <= i <= 20:
                continue
            key = r["model"], r["scenario"], r["formation"]
            assert i not in episodes[key] and 0 <= int(r["joint"]) <= int(r["met"]) <= n
            assert sizes.setdefault(r["scenario"], n) == n
            episodes[key][i] = r
    mechs = sorted({s.rsplit("_", 1)[0] for s in sizes})
    assert len(mechs) == 12 and set(sizes) == {
        m + "_" + v for m in mechs for v in ("plain", "split")
    }
    assert len({k[0] for k in episodes}) == 4 and len(episodes) == 192
    assert all(set(e) == set(range(1, 21)) for e in episodes.values())

    def index(name, methods=False, paired=False):
        out = {}
        with (root / "tables" / (name + ".csv")).open(newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["mode"] != "ten_shot" or (methods and r["method"] not in BASE):
                    continue
                k = (r["model"], r["scenario"])
                if not paired:
                    k += (r["formation"],)
                if methods:
                    k += (r["method"],)
                assert k not in out and r["mechanism"] == r["scenario"].rsplit("_", 1)[0]
                out[k] = r
        assert len(out) == (96 if paired else 192) * (len(BASE) if methods else 1)
        return out

    return (
        mechs,
        episodes,
        sizes,
        index("clinic_forecast_cells", True),
        index("score_certificate_cells"),
        index("clinic_forecast_decisions", True, True),
    )


def score(pmf, y):
    n = len(pmf) - 1
    k = np.arange(n + 1)
    risk = math.fsum(pmf[2 * k < n])
    rps = np.mean((pmf.cumsum()[:-1] - (y[:, None] <= k[:-1])) ** 2)
    brier = np.mean((risk - (2 * y < n)) ** 2)
    return risk, float(rps), float(brier)


def cell(key, eps, n, forecasts, cert):
    model, scenario, formation = key
    a, b = ([eps[i] for i in it] for it in (range(1, 11), range(11, 21)))
    train = [int(r["joint"]) for r in a]
    mean, zero = Fraction(sum(train), 10), Fraction(train.count(0), 10)

    law, p = hurdle(n, mean, zero)
    y = np.array([int(r["joint"]) for r in b])
    row = dict(
        model=model,
        scenario=scenario,
        mechanism=cert["mechanism"],
        formation=formation,
        n=n,
        stratum="any_zero" if zero else "no_zero",
        mean=float(mean),
        zero_fraction=float(zero),
        latent_p=p,
        hurdle_pmf_0_through_n="|".join(map(str, law)),
        bound_rps=float(cert["bound"]),
    )
    for label, rows in (("cal", a), ("test", b)):
        stats = block(n, rows)
        assert stats["joint_zero"] == stats["met_zero"] + stats["joint_zero_met_positive"]
        assert stats["misses"] == stats["joint_zero"] + stats["positive_misses"]
        row.update({label + "_" + k: v for k, v in stats.items()})
    assert int(cert["n"]) == n and abs(float(cert["p"]) * n - float(mean)) < 1e-11
    assert law[0] == float(zero)
    for method in METHODS:
        if method in BASE:
            ref = forecasts[key + (method,)]
            pmf = np.fromstring(ref["pmf_0_through_n"], sep="|")
            assert int(ref["n_events"]) == row["test_misses"] and int(ref["n_sessions"]) == 10
            if method == "empirical":
                assert np.allclose(
                    pmf, np.bincount(train, minlength=n + 1) / 10, atol=1e-13, rtol=0
                )
        else:
            pmf = law
        assert len(pmf) == n + 1 and min(pmf) >= 0 and abs(pmf.sum() - 1) < 1e-12
        assert abs(pmf @ np.arange(n + 1) - float(mean)) < 1e-11
        risk, rps, brier = score(pmf, y)
        if method in BASE:
            assert abs(rps - float(cert[method])) < 1e-12
            assert abs(brier - float(cert[method + "_brier"])) < 1e-12
            for v, k in zip((risk, rps, brier), ("predicted", "rps", "brier")):
                assert abs(v - float(ref[k])) < 1e-12
        row[method + "_risk"], row[method + "_rps"], row[method + "_brier"] = risk, rps, brier
    return row


def decision(key, c, t, archived):
    row = dict(
        model=c["model"],
        scenario=c["scenario"],
        mechanism=c["mechanism"],
        stratum=c["stratum"],
        team_stratum=t["stratum"],
        coordinator_events=c["test_misses"],
        team_events=t["test_misses"],
        oracle=min(c["test_misses"], t["test_misses"]) / 10,
    )
    for m in METHODS:
        delta = c[m + "_risk"] - t[m + "_risk"]
        chosen = "team" if delta > 1e-12 else "coordinator"
        events = row[chosen + "_events"]
        row[m + "_chosen"] = chosen
        row[m + "_tie"] = int(abs(delta) <= 1e-12)
        row[m + "_events"] = events
        if m in BASE:
            ref = archived[key + (m,)]
            assert int(ref["n_sessions"]) == 10 and ref["chosen"] == chosen
            assert int(ref["n_events"]) == events and int(ref["risk_tie"]) == row[m + "_tie"]
            assert abs(float(ref["regret"]) - (events / 10 - row["oracle"])) < 1e-12
    return row


def summarize(rows, mechs, weights, formation=None):
    patterns, scores, policies = [], [], []
    for label in STRATA:
        group = [r for r in rows if label in ("all", r["stratum"])]
        k = len(group)
        counts = Counter(r["mechanism"] for r in group)
        multiplicity = weights[:, [mechs.index(r["mechanism"]) for r in group]]
        den = multiplicity.sum(axis=1)
        valid = den > 0
        w = multiplicity[valid] / den[valid, None]
        assert np.allclose(w.sum(axis=1), 1)
        meta = dict(
            stratum=label,
            cells=k,
            mechanisms=len(counts),
            systems=len(set(r["model"] for r in group)),
            n_boot=DRAWS,
            n_boot_omitted=int(sum(~valid)),
        )

        def contrast(a, b):
            x, y = (np.array([r[col] for r in group]) for col in (a, b))
            d = x - y
            low, high = np.quantile(w @ d, [0.025, 0.975], method="linear")
            return dict(
                score=x.mean(),
                reference=y.mean(),
                delta=d.mean(),
                p025=low,
                p975=high,
                delta_sum=d.sum(),
            )

        if formation is None:
            oracle_count = sum(min(r["coordinator_events"], r["team_events"]) for r in group)
            num = 10 * k
            for m, ref in PAIRS:
                switches = [r for r in group if r[m + "_chosen"] != r[ref + "_chosen"]]
                tab = contrast(m + "_events", ref + "_events")
                events = sum(r[m + "_events"] for r in group)
                ref_events = sum(r[ref + "_events"] for r in group)
                assert events - ref_events == tab["delta_sum"]
                assert min(events, ref_events) >= oracle_count
                policies.append(
                    dict(
                        **meta,
                        method=m,
                        comparator=ref,
                        sessions=num,
                        n_team=sum(r[m + "_chosen"] == "team" for r in group),
                        n_ties=sum(r[m + "_tie"] for r in group),
                        switches=len(switches),
                        to_team=sum(r[m + "_chosen"] == "team" for r in switches),
                        to_coordinator=sum(r[m + "_chosen"] == "coordinator" for r in switches),
                        fewer_events=sum(r[m + "_events"] < r[ref + "_events"] for r in switches),
                        more_events=sum(r[m + "_events"] > r[ref + "_events"] for r in switches),
                        events=events,
                        ref_events=ref_events,
                        event_change=events - ref_events,
                        loss=events / num,
                        ref_loss=ref_events / num,
                        oracle=oracle_count / num,
                        regret=(events - oracle_count) / num,
                        ref_regret=(ref_events - oracle_count) / num,
                        loss_delta=(events - ref_events) / num,
                        p025=tab["p025"] / 10,
                        p975=tab["p975"] / 10,
                    )
                )
            continue

        for prefix in ("cal", "test"):

            def vals(key):
                return np.array([r[prefix + "_" + key] for r in group])

            v, upper = vals("observed"), vals("max_ind")
            denom = w @ upper
            keep = denom > 0
            lo, hi = np.quantile((w @ v)[keep] / denom[keep], [0.025, 0.975], method="linear")
            zero = vals("joint_zero")
            totals = {
                a: vals(a).sum()
                for a in (
                    "sessions",
                    "misses",
                    "met_zero",
                    "joint_zero",
                    "joint_zero_met_positive",
                    "positive_misses",
                    "plan_extra",
                )
            }
            patterns.append(
                dict(
                    formation=formation,
                    **meta,
                    block=prefix,
                    **totals,
                    cells_any_zero=int(sum(zero > 0)),
                    cells_all_zero=int(sum(zero == 10)),
                    observed=v.mean(),
                    max_ind=upper.mean(),
                    ratio_lower=v.sum() / upper.sum(),
                    ratio_p025=lo,
                    ratio_p975=hi,
                    n_ratio_omitted=DRAWS - int(keep.sum()),
                )
            )
        for metric in ("rps", "brier"):
            for m, ref in PAIRS + ([(x, "bound") for x in METHODS] if metric == "rps" else []):
                a, b = m + "_" + metric, ref + "_" + metric
                tab = contrast(a, b)
                total = math.fsum(r[a] - r[b] for r in rows)
                scores.append(
                    dict(
                        formation=formation,
                        **meta,
                        metric=metric,
                        method=m,
                        comparator=ref,
                        **tab,
                        contribution=tab["delta_sum"] / len(rows),
                        signed_share=tab["delta_sum"] / total if abs(total) > 1e-12 else None,
                    )
                )
    return patterns, scores, policies


def run(root=".", *, source=None):
    root = Path(root)
    mechs, eps, sizes, fc, cert, archived = archive(root if source is None else Path(source))
    cells = {k: cell(k, eps[k], sizes[k[1]], fc, cert[k]) for k in sorted(eps)}
    pairs = [
        decision(k, cells[k + ("coordinator",)], cells[k + ("team",)], archived)
        for k in sorted({k[:2] for k in cells})
    ]
    assert len(pairs) == 96
    rng = np.random.Generator(np.random.PCG64(SEED))
    picks = rng.integers(len(mechs), size=(DRAWS, len(mechs)))
    w = np.column_stack([(picks == i).sum(axis=1) for i in range(len(mechs))])
    assert np.all(w.sum(axis=1) == 12)
    patterns, scores = [], []
    for f in FORMATIONS:
        rows = [r for r in cells.values() if r["formation"] == f]
        ns = Counter(r["stratum"] for r in rows)
        for r in rows:
            r.update(weight=1 / len(rows), within_stratum_weight=1 / ns[r["stratum"]])
        pt, sc, _ = summarize(rows, mechs, w, f)
        patterns.extend(pt)
        scores.extend(sc)
    _, _, policies = summarize(pairs, mechs, w)
    (root / "tables").mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("cells", list(cells.values())),
        ("patterns", patterns),
        ("scores", scores),
        ("decisions", pairs),
        ("policy", policies),
        ("weights", [dict(draw=i, **dict(zip(mechs, r))) for i, r in enumerate(w, 1)]),
    ):
        with (root / "tables" / ("zero_" + name + ".csv")).open(
            "w", encoding="utf-8", newline=""
        ) as f:
            out = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)


if __name__ == "__main__":
    run()
