import csv
import gzip
import hashlib
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

DESIGN_SHA256 = "fbf38edeb2e10a3b45caf2d3158e1c0571300677b27cc15839ca9dac7c6dbd66"
ARCHIVE = Path("inputs/clinic/episodes_of_record.csv.gz")
FORMS = ("coordinator", "team")
MODES = ("ten_shot", "cold")
METHODS = ("binomial", "beta_binomial", "shock", "empirical", "shrinkage")
CALIBRATION = tuple(range(1, 11))
TEST = tuple(range(11, 21))
REPS = 10_000
SEED = 20261226


def mechanism(scenario):
    return scenario.rsplit("_", 1)[0]


def variant(scenario):
    return scenario.rsplit("_", 1)[1]


def log_key(log, key, epoch, reason, mode="both"):
    model, formation, scenario = key
    log.append(
        dict(
            model=model,
            formation=formation,
            scenario=scenario,
            epoch=epoch,
            mode=mode,
            reason=reason,
        )
    )


def read_archive(path):
    data, sizes, models, log = defaultdict(dict), {}, set(), []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fp:
        for r in csv.DictReader(fp):
            model, form, s = key = r["model"], r["formation"], r["scenario"]
            if (
                model.lower().startswith("qwen")
                or form not in FORMS
                or r["set"] != "corpus_of_record"
                or r["mitigation"] != "none"
            ):
                continue
            epoch, y, n = int(r["epoch"]), int(r["joint"]), int(r["n_contests"])
            assert epoch in CALIBRATION + TEST and epoch not in data[key], (key, epoch)
            sizes.setdefault(s, n)
            assert 0 <= y <= n and n > 0 and sizes[s] == n, (key, y, n)
            assert r["plan_extra"] in ("0", "1")
            if r["plan_extra"] == "1":
                log_key(log, key, epoch, "retained_plan_extra")
            data[key][epoch] = y
            models.add(model)
    models = sorted(models)
    mechanisms = sorted({mechanism(s) for s in sizes})
    scenarios = sorted(sizes)
    assert len(mechanisms) == 12 and len(models) == 4
    assert set(scenarios) == {m + "_" + v for m in mechanisms for v in ("plain", "split")}
    train, test = {}, {}
    for key in product(models, FORMS, scenarios):
        values = data[key]
        for e in CALIBRATION + TEST:
            if e not in values:
                log_key(log, key, e, "missing_observation")
        if all(e in values for e in CALIBRATION):
            train[key] = tuple(values[e] for e in CALIBRATION)
        else:
            log_key(
                log,
                key,
                "",
                "excluded_training_and_ten_shot_target",
                "ten_shot_target_both_training",
            )
        test[key] = {e: values[e] for e in TEST if e in values}
    return models, mechanisms, sizes, train, test, log


def dispersion(source):
    numerator, denominator = 0.0, 0.0
    for n, ys in source:
        m = len(ys)
        p = sum(ys) / (m * n)
        v = math.fsum((y / n - p) ** 2 for y in ys) / (m - 1)
        h = p * (1 - p) + v / m
        numerator += v - h / n
        denominator += h * (1 - 1 / n)
    raw = numerator / denominator if denominator else 0.0
    return raw, max(0.0, min(1.0, raw))


def empirical(n, source):
    pmf = np.zeros(n + 1)
    means = []
    for old_n, ys in source:
        means.append(sum(ys) / (len(ys) * old_n))
        w = 1 / (len(source) * len(ys))
        for y in ys:
            k, r = divmod(n * y, old_n)
            pmf[k] += w * (1 - r / old_n)
            if r:
                pmf[k + 1] += w * r / old_n
    return math.fsum(means) / len(source), pmf


def distributions(n, p, rho, empirical_pmf):
    k = np.arange(n + 1)
    coeff = np.array([math.comb(n, j) for j in range(n + 1)])
    binom = coeff * p**k * (1 - p) ** (n - k)
    extreme = np.zeros(n + 1)
    extreme[0], extreme[-1] = 1 - p, p
    shock = (1 - rho) * binom + rho * extreme
    if rho == 0 or p in (0, 1):
        beta = binom
    elif rho == 1:
        beta = extreme
    else:
        a = np.cumprod(np.r_[1.0, (1 - rho) * p + rho * k[:-1]])
        b = np.cumprod(np.r_[1.0, (1 - rho) * (1 - p) + rho * k[:-1]])
        mass = coeff * a * b[::-1]
        beta = mass / mass.sum()
    laws = (binom, beta, shock, empirical_pmf, (empirical_pmf + binom) / 2)
    for pmf in laws:
        assert pmf.min() >= 0 and abs(pmf.sum() - 1) < 1e-12
        assert abs(k @ pmf - n * p) < 1e-10
    for pmf in (beta, shock):
        assert abs((k - n * p) ** 2 @ pmf - n * p * (1 - p) * (1 + (n - 1) * rho)) < 1e-9
    return dict(zip(METHODS, laws, strict=True))


def fit(models, mechanisms, sizes, train):
    for hold, model, form in product(mechanisms, models, FORMS):
        eligible = [s for s in sorted(sizes) if mechanism(s) != hold and (model, form, s) in train]
        source = {s: (sizes[s], train[model, form, s]) for s in eligible}
        assert len(source) <= 22 and all(mechanism(s) != hold for s in source)
        raw, rho = dispersion(source.values())
        for v, mode in product(("plain", "split"), MODES):
            s = hold + "_" + v
            key = model, form, s
            n = sizes[s]
            if mode == "ten_shot":
                if key not in train:
                    continue
                calibration = [(n, train[key])]
            else:
                calibration = [source[t] for t in eligible if variant(t) == v]
                assert calibration and len(calibration) <= 11
            p, emp = empirical(n, calibration)
            meta = dict(
                model=model,
                formation=form,
                scenario=s,
                mechanism=hold,
                mode=mode,
                n_contests=n,
                n_fit_scenarios=len(source),
                n_mean_sessions=sum(len(ys) for _, ys in calibration),
                raw_rho=raw,
                rho=rho,
                mean_fraction=p,
            )
            yield meta, distributions(n, p, rho, emp)


def score(forecasts, test):
    rows, risks = [], {}
    for meta, laws in forecasts:
        model, form, s, mode = (meta[k] for k in ("model", "formation", "scenario", "mode"))
        n = meta["n_contests"]
        ys = np.array(list(test[model, form, s].values()))
        events = 2 * ys < n
        observed_cdf = ys[:, None] <= np.arange(n)
        for method, pmf in laws.items():
            risk = float(np.clip(pmf[: (n + 1) // 2].sum(), 0, 1))
            assert abs(risk - pmf[2 * np.arange(n + 1) < n].sum()) < 1e-12
            risks[model, form, s, mode, method] = risk
            if not len(ys):
                continue
            rps = np.mean((pmf.cumsum()[:-1] - observed_cdf) ** 2)
            brier = np.mean((risk - events) ** 2)
            rows.append(
                dict(
                    **meta,
                    method=method,
                    n_sessions=len(ys),
                    n_events=int(events.sum()),
                    predicted=risk,
                    observed=events.mean(),
                    rps=rps,
                    brier=brier,
                    pmf_0_through_n="|".join(format(x, ".15g") for x in pmf),
                )
            )
    return rows, risks


def decisions(models, sizes, risks, test, log):
    rows = []
    for model, s in product(models, sorted(sizes)):
        n = sizes[s]
        results = [test[model, f, s] for f in FORMS]
        paired = sorted(set(results[0]) & set(results[1]))
        for e in TEST:
            if e not in paired:
                log_key(log, (model, "paired", s), e, "unmatched_test_epoch")
        if not paired:
            continue
        counts = [sum(2 * ys[e] < n for e in paired) for ys in results]
        for mode in MODES:
            if any((model, f, s, mode, "binomial") not in risks for f in FORMS):
                log_key(log, (model, "paired", s), "", "excluded_missing_forecast", mode)
                continue
            for method in METHODS + ("always_coordinator", "always_team"):
                if method in METHODS:
                    a, b = [risks[model, f, s, mode, method] for f in FORMS]
                    choice = int(a - b > 1e-12)
                    tie = int(abs(a - b) <= 1e-12)
                else:
                    a = b = tie = ""
                    choice = int(method == "always_team")
                loss = counts[choice] / len(paired)
                oracle = min(counts) / len(paired)
                assert 0 <= oracle <= loss <= 1
                rows.append(
                    dict(
                        model=model,
                        scenario=s,
                        mechanism=mechanism(s),
                        mode=mode,
                        method=method,
                        n_sessions=len(paired),
                        n_events=counts[choice],
                        events_coordinator=counts[0],
                        events_team=counts[1],
                        risk_coordinator=a,
                        risk_team=b,
                        risk_tie=tie,
                        chosen=FORMS[choice],
                        loss=loss,
                        oracle=oracle,
                        regret=loss - oracle,
                    )
                )
    return rows


def bootstrap_draws(mechanisms):
    rng = np.random.Generator(np.random.PCG64(SEED))
    k = len(mechanisms)
    indices = rng.integers(k, size=(REPS, k))
    return np.stack([(indices == i).sum(axis=1) for i in range(k)], axis=1).astype(float)


def paired(rows, base, metrics, models, mechanisms, draws):
    key = lambda r: (r["model"], r["scenario"])
    reference = {key(r): r for r in base}
    assert len(reference) == len(rows) and set(reference) == {key(r) for r in rows}
    numerator = np.zeros((len(mechanisms), len(models), len(metrics)))
    denominator = np.zeros((len(mechanisms), len(models)))
    for r in rows:
        idx = mechanisms.index(r["mechanism"]), models.index(r["model"])
        ref = reference[key(r)]
        assert r["n_sessions"] == ref["n_sessions"]
        numerator[idx] += [r[m] - ref[m] for m in metrics]
        denominator[idx] += 1
    den = draws @ denominator
    num = (draws @ numerator.reshape(len(mechanisms), -1)).reshape(REPS, len(models), -1)
    reps = np.full_like(num, np.nan)
    np.divide(num, den[:, :, None], out=reps, where=den[:, :, None] > 0)
    point = numerator.sum(axis=0) / denominator.sum(axis=0)[:, None]
    estimates = {}
    for i, model in enumerate(models + ["all"]):
        vals = reps.mean(axis=1) if model == "all" else reps[:, i, :]
        avg = point.mean(axis=0) if model == "all" else point[i]
        valid = vals[np.isfinite(vals).all(axis=1)]
        lo, hi = np.quantile(valid, [0.025, 0.975], axis=0, method="linear")
        out = dict(n_boot=len(valid), n_boot_omitted=REPS - len(valid))
        for j, m in enumerate(metrics):
            out[m + "_delta"] = avg[j]
            out[m + "_lo"] = lo[j]
            out[m + "_hi"] = hi[j]
        estimates[model] = out
    return estimates


def denominators(rows):
    return dict(
        n_mechanisms=len({r["mechanism"] for r in rows}),
        n_scenarios=len({r["scenario"] for r in rows}),
        n_model_scenarios=len(rows),
        n_sessions=sum(r["n_sessions"] for r in rows),
        n_events=sum(r["n_events"] for r in rows),
    )


def reliability(labels, rows, weights):
    bins = np.searchsorted(
        [0.2, 0.4, 0.6, 0.8], np.round([r["predicted"] for r in rows], 14), side="right"
    )
    for j in range(5):
        ids = np.flatnonzero(bins == j)
        members = [rows[i] for i in ids]
        w = weights[ids]
        avg = lambda k: np.average([r[k] for r in members], weights=w) if members else ""
        yield dict(
            **labels,
            lower=j / 5,
            upper=(j + 1) / 5,
            **denominators(members),
            weight=w.sum(),
            predicted=avg("predicted"),
            observed=avg("observed"),
        )


def aggregate(rows, models, mechanisms, draws, policy=False):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r.get("formation"), r["mode"]][r["method"]].append(r)
    summary, bins = [], []
    metrics = ["regret"] if policy else ["rps", "brier"]
    for (form, mode), group in groups.items():
        for method, subset in group.items():
            estimates = paired(subset, group["binomial"], metrics, models, mechanisms, draws)
            for model in models + ["all"]:
                part = [r for r in subset if model == "all" or r["model"] == model]
                counts = Counter(r["model"] for r in part)
                weights = np.array([1 / (len(counts) * counts[r["model"]]) for r in part])
                assert abs(weights.sum() - 1) < 1e-12
                avg = lambda k: np.average([r[k] for r in part], weights=weights)
                labels = dict(model=model, mode=mode, method=method)
                if policy:
                    stats = dict(
                        n_team=sum(r["chosen"] == "team" for r in part),
                        n_risk_ties=sum(r["risk_tie"] for r in part) if method in METHODS else "",
                        loss=avg("loss"),
                        oracle=avg("oracle"),
                        regret=avg("regret"),
                    )
                    assert abs(stats["loss"] - stats["oracle"] - stats["regret"]) < 1e-12
                else:
                    labels["formation"] = form
                    stats = dict(
                        rps=avg("rps"),
                        brier=avg("brier"),
                        predicted=avg("predicted"),
                        observed=avg("observed"),
                        calibration_gap=avg("predicted") - avg("observed"),
                    )
                    bins.extend(reliability(labels, part, weights))
                summary.append(dict(**labels, **denominators(part), **stats, **estimates[model]))
    return summary, bins


def write(name, rows):
    path = Path("tables") / f"clinic_forecast_{name}.csv"
    path.parent.mkdir(exist_ok=True)
    columns = (
        list(rows[0]) if rows else ["model", "formation", "scenario", "epoch", "mode", "reason"]
    )
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {k: format(v, ".15g") if isinstance(v, float) else v for k, v in r.items()}
            )


def run():
    design = Path("FORECAST_DESIGN.md").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(design).hexdigest() != DESIGN_SHA256:
        raise ValueError("Forecast design differs from the frozen text")
    models, mechanisms, sizes, train, test, log = read_archive(ARCHIVE)
    cells, risks = score(fit(models, mechanisms, sizes, train), test)
    choices = decisions(models, sizes, risks, test, log)
    draws = bootstrap_draws(mechanisms)
    scores, bins = aggregate(cells, models, mechanisms, draws)
    policy, _ = aggregate(choices, models, mechanisms, draws, policy=True)
    for name, rows in (
        ("scores", scores),
        ("calibration", bins),
        ("policy", policy),
        ("cells", cells),
        ("decisions", choices),
        ("exclusions", log),
    ):
        write(name, rows)


if __name__ == "__main__":
    run()
