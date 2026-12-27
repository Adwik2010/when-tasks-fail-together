import csv
import gzip
import math
import random
from pathlib import Path

import numpy as np

FORMS = ("coordinator", "team")
METHODS = ("binomial", "beta_binomial")
SEED, REPEATS = 1729, 256
TOL = 1e-12


def archive():
    counts, sizes, models = {}, {}, set()
    with gzip.open(
        "inputs/clinic/episodes_of_record.csv.gz", "rt", encoding="utf-8", newline=""
    ) as fp:
        for row in csv.DictReader(fp):
            model, form, s = row["model"], row["formation"], row["scenario"]
            if (
                model.lower().startswith("qwen")
                or form not in FORMS
                or row["set"] != "corpus_of_record"
                or row["mitigation"] != "none"
            ):
                continue
            epoch, n, y = int(row["epoch"]), int(row["n_contests"]), int(row["joint"])
            key = model, form, s, epoch
            assert key not in counts and 1 <= epoch <= 20 and 0 <= y <= n and n > 0
            sizes.setdefault(s, n)
            assert sizes[s] == n
            counts[key] = y
            models.add(model)
    models = sorted(models)
    pairs = sorted({s.rsplit("_", 1)[0] for s in sizes})
    labels = [p + "_" + v for p in pairs for v in ("plain", "split")]
    assert len(models) == 4 and len(pairs) == 12 and set(labels) == set(sizes)
    assert len(counts) == 4 * 2 * 24 * 20
    y = np.array(
        [counts[m, f, s, e] for m in models for f in FORMS for s in labels for e in range(1, 21)],
        dtype=np.int64,
    )
    return models, labels, np.array([sizes[s] for s in labels]), y.reshape(4, 2, 24, 20)


def partitions():
    rng = random.Random(SEED)
    epochs = range(1, 21)
    draws = []
    while len(draws) < REPEATS:
        draw = sorted(rng.sample(epochs, 10))
        if draw not in draws:
            draws.append(draw)
    train = [list(range(1, 11))] + draws
    test = [[e for e in epochs if e not in row] for row in train]
    assert all(sorted(a + b) == list(epochs) for a, b in zip(train, test))
    return np.array(train), np.array(test)


def fit(train, n):
    m = train.shape[-1]
    total = train.sum(-1)
    p = total / (m * n)
    v = (m * (train**2).sum(-1) - total**2) / (m * (m - 1) * n**2)
    h = p * (1 - p) + v / m

    def outside_pair(term):
        pair = np.arange(len(n)) // 2
        values = [term[..., pair != i].sum(-1) for i in range(len(n) // 2)]
        return np.repeat(np.stack(values, axis=-1), 2, axis=-1)

    num = outside_pair(v - h / n)
    den = outside_pair(h * (1 - 1 / n))
    rho = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    return p, rho.clip(0, 1)


def laws(n, k, p, rho):
    coeff = np.array([math.comb(n, int(j)) for j in k])
    binom = coeff * p**k * (1 - p) ** (n - k)

    def rising(x):
        factors = (1 - rho) * x + rho * (k - 1)
        factors[..., 0] = 1.0
        return factors.cumprod(-1)

    mass = coeff * rising(p) * rising(1 - p)[..., ::-1]

    extreme = (1 - p) * (k == 0) + p * (k == n)
    beta = np.divide(mass, mass.sum(-1, keepdims=True), out=extreme, where=rho < 1)
    beta = np.where(rho == 0, binom, beta)
    for law, r in ((binom, 0), (beta, rho)):
        assert law.min() >= 0 and np.max(abs(law.sum(-1) - 1)) < 1e-12
        assert np.max(abs((law * k).sum(-1) - n * p[..., 0])) < 1e-10
        variance = n * p * (1 - p) * (1 + (n - 1) * r)
        assert np.max(abs((law * (k - n * p) ** 2).sum(-1) - variance[..., 0])) < 1e-9
    return binom, beta


def evaluate(p, rho, test, sizes):
    risks = np.empty((2,) + p.shape)
    rps = np.empty((2,) + p[:, :, 0].shape)
    for s, n in enumerate(sizes):
        k = np.arange(n + 1)
        pmfs = laws(n, k, p[..., s, None], rho[..., s, None])
        observed = (test[:, :, 0, s, :, None] <= k[:-1]).mean(-2)
        for i, pmf in enumerate(pmfs):
            risks[i, ..., s] = pmf[..., 2 * k < n].sum(-1).clip(0, 1)
            f = pmf[:, :, 0, :-1].cumsum(-1)

            rps[i, ..., s] = (f**2 + observed * (1 - 2 * f)).mean(-1)
    return risks, rps


def crossing(lost, saved):
    return lost / saved if saved and lost * saved >= 0 else ""


def fixed_cells(models, labels, n, train, test, p, rho, risks, rps, team, ties):
    for i, model in enumerate(models):
        for j, label in enumerate(labels):
            mechanism, variant = label.rsplit("_", 1)
            y = test[i, :, j]
            m = y.shape[-1]
            events = 2 * y < n[j]
            row = dict(
                model=model,
                scenario=label,
                mechanism=mechanism,
                variant=variant,
                n_contests=n[j],
                mornings=m,
                requests=m * n[j],
            )
            for f, form in enumerate(FORMS):
                row[form + "_train_zeros"] = int((train[i, f, j] == 0).sum())
                row[form + "_p"] = p[i, f, j]
                row[form + "_rho"] = rho[i, f, j]
                row[form + "_delivered"] = y[f].sum()
                row[form + "_misses"] = events[f].sum()
            for a, method in enumerate(METHODS):
                chosen = FORMS[int(team[a, i, j])]
                for f, form in enumerate(FORMS):
                    row[method + "_risk_" + form] = risks[a, i, f, j]
                row[method + "_tie"] = int(ties[a, i, j])
                row[method + "_choice"] = chosen
                row[method + "_delivered"] = row[chosen + "_delivered"]
                row[method + "_misses"] = row[chosen + "_misses"]
                row[method + "_coordinator_rps"] = rps[a, i, j]
            b, bb = events[team[:, i, j].astype(int)]
            row["binomial_only_misses"] = (b & ~bb).sum()
            row["beta_binomial_only_misses"] = (bb & ~b).sum()
            row["misses_saved"] = row["binomial_misses"] - row["beta_binomial_misses"]
            row["requests_lost"] = row["binomial_delivered"] - row["beta_binomial_delivered"]
            row["completion_delta"] = -row["requests_lost"] / row["requests"]
            row["rps_delta"] = rps[1, i, j] - rps[0, i, j]
            yield row


def fixed_policy(cells):
    groups = {}
    for c in cells:
        a, b = c["binomial_choice"], c["beta_binomial_choice"]
        tags = [
            ("all", "all"),
            ("model", c["model"]),
            ("variant", c["variant"]),
            ("coordinator_calibration", "any_zero" if c["coordinator_train_zeros"] else "no_zero"),
            ("binomial_tie", str(c["binomial_tie"])),
            ("choice", a + "_to_" + b),
        ]
        for tag in tags:
            groups.setdefault(tag, []).append(c)
    for pair in sorted({c["mechanism"] for c in cells}):
        groups["omit_mechanism", pair] = [c for c in cells if c["mechanism"] != pair]
    for (group, level), rows in groups.items():

        def total(key):
            return sum(c[key] for c in rows)

        for method in METHODS + FORMS:
            forced = method in FORMS
            teams = sum((method if forced else c[method + "_choice"]) == "team" for c in rows)
            ties = "" if forced else total(method + "_tie")
            misses, delivered = total(method + "_misses"), total(method + "_delivered")
            saved = total("binomial_misses") - misses
            lost = total("binomial_delivered") - delivered
            frac = np.mean([c[method + "_delivered"] / c["requests"] for c in rows])
            yield dict(
                group=group,
                level=level,
                method="always_" + method if forced else method,
                cells=len(rows),
                coordinator_choices=len(rows) - teams,
                team_choices=teams,
                risk_ties=ties,
                mornings=total("mornings"),
                requests=total("requests"),
                delivered=delivered,
                pooled_completion=delivered / total("requests"),
                mean_cell_completion=frac,
                misses=misses,
                miss_rate=misses / total("mornings"),
                misses_saved_vs_binomial=saved,
                requests_lost_vs_binomial=lost,
                equal_loss_price_vs_binomial=crossing(lost, saved),
            )


def split_rows(train_ids, test_ids, zero, rps, team, ties, selected, miss, n):
    for i, epochs in enumerate(train_ids):
        z = zero[i]
        assert z.any() and not z.all()
        delta = rps[1, i] - rps[0, i]
        out = dict(
            split=i,
            kind="sampled" if i else "fixed",
            train_epochs="|".join(map(str, epochs)),
            test_epochs="|".join(map(str, test_ids[i])),
            cells=z.size,
            any_zero_cells=z.sum(),
            no_zero_cells=(~z).sum(),
            rps_delta=delta.mean(),
            rps_delta_any_zero=delta[z].mean(),
            rps_delta_no_zero=delta[~z].mean(),
        )
        assert abs(delta.mean() - (delta[z].sum() + delta[~z].sum()) / z.size) < TOL
        out["mornings"] = selected[0, i].size
        out["requests"] = int(n.sum() * selected.shape[2] * selected.shape[-1])
        for a, method in enumerate(METHODS):
            out[method + "_team_choices"] = team[a, i].sum()
            out[method + "_ties"] = ties[a, i].sum()
            out[method + "_misses"] = miss[a, i].sum()
            out[method + "_delivered"] = selected[a, i].sum()
        b, bb = miss[:, i]
        lost = out["binomial_delivered"] - out["beta_binomial_delivered"]
        saved = out["binomial_misses"] - out["beta_binomial_misses"]
        out.update(
            switched_cells=(team[0, i] != team[1, i]).sum(),
            binomial_only_misses=(b & ~bb).sum(),
            beta_binomial_only_misses=(bb & ~b).sum(),
            misses_saved=saved,
            requests_lost=lost,
            equal_loss_price=crossing(lost, saved),
            completion_delta=((selected[1, i] - selected[0, i]) / n[:, None]).mean(),
        )
        assert saved == out["binomial_only_misses"] - out["beta_binomial_only_misses"]
        for key in (
            "rps_delta",
            "rps_delta_any_zero",
            "rps_delta_no_zero",
            "misses_saved",
            "requests_lost",
            "completion_delta",
        ):
            out[key + "_sign"] = int(np.sign(out[key]))
        yield out


def summary(rows):
    for metric in (
        "rps_delta",
        "rps_delta_any_zero",
        "rps_delta_no_zero",
        "misses_saved",
        "requests_lost",
        "completion_delta",
        "any_zero_cells",
        "switched_cells",
        "binomial_only_misses",
        "beta_binomial_only_misses",
    ):
        x = np.array([r[metric] for r in rows if r["kind"] == "sampled"])
        assert len(x) == REPEATS
        q = np.quantile(x, [0.025, 0.25, 0.5, 0.75, 0.975], method="linear")
        yield dict(
            metric=metric,
            fixed=rows[0][metric],
            sampled=len(x),
            negative=(x < 0).sum(),
            zero=(x == 0).sum(),
            positive=(x > 0).sum(),
            minimum=x.min(),
            q025=q[0],
            q25=q[1],
            median=q[2],
            q75=q[3],
            q975=q[4],
            maximum=x.max(),
        )


def write(name, rows):
    path = Path("tables") / f"split_trade_{name}.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: format(v, ".15g") if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def run():
    models, labels, n, y = archive()
    train_ids, test_ids = partitions()

    train, test = [np.moveaxis(np.take(y, ids - 1, axis=-1), 3, 0) for ids in (train_ids, test_ids)]
    p, rho = fit(train, n)
    risks, rps = evaluate(p, rho, test, n)
    gap = risks[:, :, :, 0] - risks[:, :, :, 1]
    team, ties = gap > TOL, abs(gap) <= TOL
    selected = np.where(team[..., None], test[:, :, 1], test[:, :, 0])
    miss = 2 * selected < n[:, None]
    zero = (train[:, :, 0] == 0).any(-1)
    cells = list(
        fixed_cells(
            models,
            labels,
            n,
            train[0],
            test[0],
            p[0],
            rho[0],
            risks[:, 0],
            rps[:, 0],
            team[:, 0],
            ties[:, 0],
        )
    )
    policy = list(fixed_policy(cells))
    splits = list(split_rows(train_ids, test_ids, zero, rps, team, ties, selected, miss, n))
    for row in policy:
        if row["group"] == "all" and row["method"] in METHODS:
            for field in ("misses", "delivered", "team_choices"):
                assert row[field] == splits[0][row["method"] + "_" + field]
    assert len(cells) == 96 and splits[0]["mornings"] == 960 and splits[0]["requests"] == 16720
    assert len({s["train_epochs"] for s in splits}) == 1 + REPEATS
    for name, rows in (
        ("cells", cells),
        ("policy", policy),
        ("splits", splits),
        ("summary", list(summary(splits))),
    ):
        write(name, rows)


if __name__ == "__main__":
    run()
