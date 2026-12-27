import csv
import gzip
import math
from pathlib import Path

import numpy as np

FORMS = ("coordinator", "team")
METHODS = ("binomial", "local", "histogram")
RULES = METHODS + ("volume",)
CONTRASTS = ((1, 0), (2, 1), (2, 0))
EPS = 1e-12


def read_panel(root):
    records, sizes, models = {}, {}, set()
    with gzip.open(
        root / "inputs/clinic/episodes_of_record.csv.gz", "rt", encoding="utf-8", newline=""
    ) as fp:
        for row in csv.DictReader(fp):
            m, f, s = row["model"], row["formation"], row["scenario"]
            if (
                row["set"] != "corpus_of_record"
                or row["mitigation"] != "none"
                or f not in FORMS
                or m.lower().startswith("qwen")
            ):
                continue
            e, y, n = map(int, (row["epoch"], row["joint"], row["n_contests"]))
            key = m, f, s, e
            if (
                key in records
                or not 1 <= e <= 20
                or not 0 <= y <= n
                or n <= 0
                or sizes.setdefault(s, n) != n
            ):
                raise ValueError(f"Invalid or duplicate observation at {key}")
            records[key] = y
            models.add(m)
    models = sorted(models)
    pairs = sorted({s.rsplit("_", 1)[0] for s in sizes})
    boards = [pair + "_" + v for pair in pairs for v in ("plain", "split")]
    if (len(models), len(pairs), set(boards), len(records)) != (4, 12, set(sizes), 3840):
        raise ValueError("This analysis requires the complete matched panel")
    y = np.array(
        [records[m, f, s, e] for m in models for f in FORMS for s in boards for e in range(1, 21)],
        dtype=np.int64,
    ).reshape(4, 2, 24, 20)
    return models, pairs, boards, np.array([sizes[s] for s in boards]), y


def read_splits(root):
    with (root / "tables/split_trade_splits.csv").open(encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    epochs = list(range(1, 21))
    train, test = [], []
    for i, row in enumerate(rows):
        a, b = [list(map(int, row[k].split("|"))) for k in ("train_epochs", "test_epochs")]
        if (
            int(row["split"]) != i
            or row["kind"] != ("sampled" if i else "fixed")
            or len(a) != 10
            or sorted(a + b) != epochs
            or sorted(a) in train
        ):
            raise ValueError(f"Invalid split {i}")
        train.append(sorted(a))
        test.append(sorted(b))
    if len(train) != 257 or train[0] != epochs[:10]:
        raise ValueError("Expected the archived fixed and 256 sampled partitions")
    return np.array(train), np.array(test)


def fit(train, n):
    m = train.shape[-1]
    if m < 2:
        raise ValueError("Sample variance requires at least two observations")
    total = train.sum(-1)
    p = total / (m * n)
    d = m * (train**2).sum(-1) - total**2
    v = d / (m * (m - 1) * n**2)
    h = p * (1 - p) + v / m

    H = (m - 1) * total * (m * n - total) + d
    den = (n - 1) * H
    raw = np.divide(n * m * d - H, den, out=np.zeros_like(p), where=den > 0)
    return p, v, h, raw, raw.clip(0, 1)


def pmfs(n, p, rho, train):
    k = np.arange(n + 1)
    c = np.array([math.comb(n, j) for j in range(n + 1)])
    p, rho = p[..., None], rho[..., None]
    binomial = c * p**k * (1 - p) ** (n - k)

    def rising(x):
        a = x * (1 - rho) + (k - 1) * rho
        a[..., 0] = 1
        return a.cumprod(-1)

    mass = c * rising(p) * rising(1 - p)[..., ::-1]
    extremes = (1 - p) * (k == 0) + p * (k == n)
    local = np.divide(mass, mass.sum(-1, keepdims=True), out=extremes, where=rho < 1)
    local = np.where((rho == 0) | (p == 0) | (p == 1), binomial, local)
    hist = (train[..., None] == k).mean(-2)
    laws = np.stack((binomial, local, hist), axis=-2)
    assert laws.min() >= 0 and np.max(abs(laws.sum(-1) - 1)) < EPS
    assert np.max(abs((laws * k).sum(-1) - n * p)) < 1e-10
    assert (
        np.max(
            abs(
                (local * (k - n * p) ** 2).sum(-1, keepdims=True)
                - n * p * (1 - p) * (1 + (n - 1) * rho)
            )
        )
        < 1e-9
    )
    return laws


def evaluate(train, test, n):
    p, v, h, raw, rho = fit(train, n)
    risk = np.empty(p.shape + (len(METHODS),))
    rps = np.empty_like(risk)
    masses = []
    for j, size in enumerate(n):
        k = np.arange(size + 1)
        laws = pmfs(size, p[..., j], rho[..., j], train[..., j, :])
        masses.append(laws[0].copy())
        risk[..., j, :] = laws[..., 2 * k < size].sum(-1).clip(0, 1)
        cdf = laws.cumsum(-1)[..., :-1]

        g = (test[..., j, :, None] <= k[:-1]).mean(-2)[..., None, :]
        rps[..., j, :] = ((cdf - g) ** 2 + g * (1 - g)).mean(-1)
    miss = 2 * test < n[:, None]
    observed = miss.mean(-1)[..., None]
    brier = (risk - observed) ** 2 + observed * (1 - observed)

    excess = np.concatenate(
        (
            risk[:, :, 0] - risk[:, :, 1],
            (train[:, :, 1].mean(-1) - train[:, :, 0].mean(-1))[..., None],
        ),
        -1,
    )
    team, tie = excess > EPS, abs(excess) <= EPS
    selected = np.where(team[..., None], test[:, :, 1, :, None, :], test[:, :, 0, :, None, :])
    return dict(
        p=p,
        v=v,
        h=h,
        raw_rho=raw,
        rho=rho,
        rps=rps,
        brier=brier,
        risk=risk,
        pmfs=masses,
        team=team,
        tie=tie,
        misses=(2 * selected < n[:, None, None]).sum(-1),
        delivered=selected.sum(-1),
        test=test,
        train=train,
    )


def fixed_cells(out, models, boards, n):
    for i, model in enumerate(models):
        for j, board in enumerate(boards):
            label = dict(
                model=model, scenario=board, mechanism=board.rsplit("_", 1)[0], n_contests=n[j]
            )
            for f, formation in enumerate(FORMS):
                idx = 0, i, f, j
                y = out["test"][idx]
                row = dict(
                    **label,
                    formation=formation,
                    train_zeros=(out["train"][idx] == 0).sum(),
                    observed_misses=(2 * y < n[j]).sum(),
                    observed_delivered=y.sum(),
                )
                for field in ("p", "v", "h", "raw_rho", "rho"):
                    row[field] = out[field][idx]
                for a, method in enumerate(METHODS):
                    for field in ("risk", "rps", "brier"):
                        row[method + "_" + field] = out[field][idx][a]
                    row[method + "_pmf"] = "|".join(f"{x:.15g}" for x in out["pmfs"][j][i, f, a])
                yield row


def fixed_choices(out, models, boards, n):
    for i, model in enumerate(models):
        for j, board in enumerate(boards):
            for a, rule in enumerate(RULES):
                idx = 0, i, j, a
                yield dict(
                    model=model,
                    scenario=board,
                    mechanism=board.rsplit("_", 1)[0],
                    rule=rule,
                    chosen=FORMS[int(out["team"][idx])],
                    tie=int(out["tie"][idx]),
                    mornings=10,
                    requests=10 * n[j],
                    misses=out["misses"][idx],
                    delivered=out["delivered"][idx],
                )


def comparisons(vals, methods, draws=None, weights=None, counts=False):
    if weights is None:
        weights = np.ones(len(vals))
    point = vals.sum(0) if counts else vals.sum(0) / weights.sum()
    result = dict(zip(methods, point, strict=True))
    for a, b in CONTRASTS:
        field = methods[a] + "_minus_" + methods[b]
        result[field] = point[a] - point[b]
        if draws is not None:
            diffs = (vals[:, a] - vals[:, b])[draws].sum(1)
            if not counts:
                den = weights[draws].sum(1)
                diffs = diffs[den > 0] / den[den > 0]
            result[field + "_lo"], result[field + "_hi"] = np.quantile(diffs, [0.025, 0.975])
    return result


def fixed_strata(out, draws):
    for f, form in enumerate(FORMS):
        has_zero = (out["train"][0, :, f] == 0).any(-1)
        for group, mask in (("any_zero", has_zero), ("no_zero", ~has_zero)):
            weights = mask.reshape(-1, 12, 2).sum((0, 2))
            omitted = int((weights[draws].sum(1) == 0).sum())
            for metric in ("rps", "brier"):
                data = out[metric][0, :, f] * mask[..., None]
                vals = data.reshape(-1, 12, 2, 3).sum((0, 2))
                yield dict(
                    formation=form,
                    metric=metric,
                    stratum=group,
                    cells=mask.sum(),
                    mechanisms=(weights > 0).sum(),
                    n_boot=len(draws),
                    n_boot_omitted=omitted,
                    **comparisons(vals, METHODS, draws, weights),
                )


def fixed_tables(out, models, pairs, n):
    draws = np.random.Generator(np.random.PCG64(20261226)).integers(12, size=(10_000, 12))
    scores, influence, policies = [], [], []
    for i, model in enumerate(models + ["all"]):
        span = slice(None) if model == "all" else slice(i, i + 1)
        for f, form in enumerate(FORMS):
            for metric in ("rps", "brier"):
                x = out[metric][0, span, f]
                vals = x.reshape(-1, 12, 2, 3).mean((0, 2))
                fields = comparisons(vals, METHODS, draws)
                gain = -fields["histogram_minus_binomial"]
                share = -fields["local_minus_binomial"] / gain if gain > EPS else ""
                meta = dict(model=model, formation=form, metric=metric)
                scores.append(
                    dict(
                        **meta, cells=x.shape[0] * 24, **fields, local_share_of_histogram_gain=share
                    )
                )
                for j, name in enumerate(pairs):
                    for group, mask in (
                        ("pair", np.arange(12) == j),
                        ("omit_pair", np.arange(12) != j),
                    ):
                        influence.append(
                            dict(
                                **meta,
                                group=group,
                                mechanism=name,
                                **comparisons(vals[mask], METHODS),
                            )
                        )

        groups = [("all", "", np.ones(24, dtype=bool))]
        if model == "all":
            for j, name in enumerate(pairs):
                groups.extend(
                    [
                        ("pair", name, np.arange(24) // 2 == j),
                        ("omit_pair", name, np.arange(24) // 2 != j),
                    ]
                )
        for group, name, mask in groups:
            for metric in ("team", "tie", "misses", "delivered"):
                x = out[metric][0, span][:, mask]
                vals = x.reshape(x.shape[0], -1, 2, 4).sum((0, 2))
                fields = comparisons(vals, RULES, draws if group == "all" else None, counts=True)
                for a, b in CONTRASTS:
                    key = RULES[a] + "_minus_" + RULES[b]
                    for suffix in ("_lo", "_hi"):
                        fields.setdefault(key + suffix, "")
                policies.append(
                    dict(
                        model=model,
                        group=group,
                        mechanism=name,
                        metric=metric,
                        cells=mask.sum() * x.shape[0],
                        mornings=10 * mask.sum() * x.shape[0],
                        requests=10 * n[mask].sum() * x.shape[0],
                        **fields,
                    )
                )
    return scores, influence, policies, list(fixed_strata(out, draws))


def partitions(out, train_ids, test_ids, n):
    for i, ids in enumerate(train_ids):
        row = dict(
            split=i,
            calibration_size=len(ids),
            train_epochs="|".join(map(str, ids)),
            test_epochs="|".join(map(str, test_ids[i])),
            cells=96,
            mornings=960,
            requests=40 * n.sum(),
        )
        for f, form in enumerate(FORMS):
            for metric in ("rps", "brier"):
                vals = out[metric][i, :, f].reshape(-1, 3)
                for key, value in comparisons(vals, METHODS).items():
                    row[f"{form}_{metric}_{key}"] = value
        for metric in ("team", "tie", "misses", "delivered"):
            totals = out[metric][i].sum((0, 1))
            for a, rule in enumerate(RULES):
                row[metric + "_" + rule] = totals[a]
            for a, b in CONTRASTS:
                row[f"{metric}_{RULES[a]}_minus_{RULES[b]}"] = totals[a] - totals[b]
        yield row


def split_summary(rows):
    for field in rows[0]:
        if "_minus_" not in field:
            continue
        x = np.array([r[field] for r in rows[1:]])
        q = np.quantile(x, [0.025, 0.5, 0.975])
        yield dict(
            metric=field,
            fixed=rows[0][field],
            sampled=len(x),
            negative=(x < -EPS).sum(),
            zero=(abs(x) <= EPS).sum(),
            positive=(x > EPS).sum(),
            minimum=x.min(),
            q025=q[0],
            median=q[1],
            q975=q[2],
            maximum=x.max(),
        )


def histogram_ties(out, n):
    for i, ties in enumerate(out["tie"][..., 2]):
        for group, mask in (("tie", ties), ("strict", ~ties)):
            team = out["team"][i][mask]
            row = dict(
                split=i,
                histogram_risk=group,
                cells=mask.sum(),
                mornings=10 * mask.sum(),
                requests=10 * (mask * n).sum(),
                switched=(team[:, 1] != team[:, 2]).sum(),
            )
            for metric in ("team", "misses", "delivered"):
                a, b = out[metric][i][mask].sum(0)[1:3]
                row[metric + "_local"] = a
                row[metric + "_histogram"] = b
                row[metric + "_histogram_minus_local"] = b - a
            yield row


def write(root, name, records):
    rows = list(records)
    with (root / f"tables/clinic_moment_{name}.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: format(v, ".15g") if isinstance(v, (np.floating, float)) else v
                    for k, v in row.items()
                }
            )


def run(root: Path):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    models, pairs, boards, n, y = read_panel(root)
    train_ids, test_ids = read_splits(root)
    train, test = [np.moveaxis(np.take(y, ids - 1, axis=-1), 3, 0) for ids in (train_ids, test_ids)]
    out = evaluate(train, test, n)
    splits = list(partitions(out, train_ids, test_ids, n))
    scores, influence, policy, strata = fixed_tables(out, models, pairs, n)
    prefixes = []
    for m in range(2, 11):
        result = evaluate(train[:1, ..., :m], test[:1], n)
        row = next(partitions(result, train_ids[:1, :m], test_ids[:1], n))
        if m == 10:
            assert row == splits[0]
        prefixes.append(row)
    for name, rows in (
        ("scores", scores),
        ("influence", influence),
        ("policy", policy),
        ("strata", strata),
        ("cells", fixed_cells(out, models, boards, n)),
        ("choices", fixed_choices(out, models, boards, n)),
        ("ties", histogram_ties(out, n)),
        ("splits", splits),
        ("summary", split_summary(splits)),
        ("prefixes", prefixes),
    ):
        write(root, name, rows)


if __name__ == "__main__":
    run(Path.cwd())
