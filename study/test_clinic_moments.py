import csv
import gzip
import random
import statistics
from fractions import Fraction as Q

import numpy as np

if __package__:
    from . import clinic_moments as audit
else:
    import clinic_moments as audit


FORMS = ("coordinator", "team")
NAMES = ("binomial", "local", "histogram", "volume")
METRICS = ("team", "tie", "misses", "delivered")


def read(suffix):
    with open(f"tables/clinic_moment_{suffix}.csv", encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def close(a, b):
    err = np.max(abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))
    assert err < 3e-12, (err, a, b)


def edge_checks():
    for n in (1, 4, 5):
        x = np.array([[0, 0], [n, n], [0, n], [1, 1]])
        p, _, _, _, rho = audit.fit(x, n)
        close(rho, [0, 0, int(n > 1), 0])
        laws = audit.pmfs(n, p, rho, x)
        close(laws[:3, 1], laws[:3, 2])
        close(laws[3, 1], laws[3, 0])
    a = np.full((1, 1, 2, 1, 2), 2)
    b = audit.evaluate(a, a, np.array([4]))
    assert not b["misses"].any() and b["tie"].all() and not b["team"].any()


def exact_fixed(data):
    rows = read("cells")
    assert len(rows) == len(data) == 192
    for r in rows:
        key = r["model"], r["scenario"], r["formation"]
        n, y = data[key]
        x = [Q(t, n) for t in y[:10]]
        p, v = statistics.mean(x), statistics.variance(x)
        h = p * (1 - p) + v / len(x)
        raw = (v - h / n) / (h - h / n) if h else Q(0)
        rho = min(Q(1), max(raw, Q(0)))
        close([r[k] for k in ("p", "v", "h", "raw_rho", "rho")], [p, v, h, raw, rho])
        w = [Q(1)]
        for i in range(n):
            nxt = [Q(0)] * (i + 2)
            for j, mass in enumerate(w):
                prob = p if not i else (p * (1 - rho) + j * rho) / (1 - rho + i * rho)
                nxt[j] += mass * (1 - prob)
                nxt[j + 1] += mass * prob
            w = nxt
        assert sum(w) == 1 and sum(j * a for j, a in enumerate(w)) == n * p
        close(r["local_pmf"].split("|"), w)
        close(r["local_risk"], sum(w[: (n + 1) // 2]))
        assert sum(2 * t < n for t in y[10:]) == int(r["observed_misses"])
        assert sum(y[10:]) == int(r["observed_delivered"])
    print("Exact rational moment and reinforced-urn checks passed for 192 fixed forecasts.")


def replay(data, rows, fixed):
    train = np.array([list(map(int, r["train_epochs"].split("|"))) for r in rows]) - 1
    test = np.array([list(map(int, r["test_epochs"].split("|"))) for r in rows]) - 1
    keys = sorted({(m, s) for m, s, f in data})
    matrices = {f: {k: np.zeros((len(rows), 3)) for k in ("rps", "brier")} for f in FORMS}
    policy = {k: np.zeros((len(rows), 4), dtype=int) for k in METRICS}
    strata = {label: {} for label in ("tie", "strict")}
    saved = {(r["model"], r["scenario"], r["rule"]): r for r in read("choices")}
    assert len(saved) == 384
    for m, s in keys:
        risk, mu, misses, delivered = [], [], [], []
        for f in FORMS:
            n, y = data[m, s, f]
            x, obs = np.array(y)[train], np.array(y)[test]
            p, v = (x / n).mean(1), (x / n).var(1, ddof=1)
            h = p * (1 - p) + v / x.shape[1]
            rho = np.divide(v - h / n, h - h / n, out=np.zeros_like(v), where=h > 0)
            rho = np.stack([np.zeros_like(p), rho.clip(0, 1)], 1)[..., None]
            w = np.ones((len(rows), 2, 1))
            for i in range(n):
                q = (
                    p[:, None, None]
                    if not i
                    else (p[:, None, None] * (1 - rho) + np.arange(i + 1) * rho)
                    / (1 - rho + i * rho)
                )
                nxt = np.zeros((len(rows), 2, i + 2))
                nxt[..., :-1] = w * (1 - q)
                nxt[..., 1:] += w * q
                w = nxt
            k = np.arange(n + 1)
            freq = np.stack([np.bincount(t, minlength=n + 1) for t in x]) / x.shape[1]
            w = np.concatenate([w, freq[:, None, :]], 1)
            q = w[..., : (n + 1) // 2].sum(-1)
            term1 = (w * abs(k - obs[..., None]).mean(1)[:, None, :]).sum(-1)
            term2 = ((w @ abs(k - k[:, None])) * w).sum(-1)
            matrices[f]["rps"] += (term1 - term2 / 2) / n
            matrices[f]["brier"] += ((q[..., None] - (obs[:, None, :] < n / 2)) ** 2).mean(-1)
            mu.append(x.mean(1))
            risk.append(q)
            misses.append((obs < n / 2).sum(1))
            delivered.append(obs.sum(1))
        gap = np.column_stack([risk[0] - risk[1], mu[1] - mu[0]])
        team = gap > 1e-12
        tie = abs(gap) <= 1e-12
        picked = dict(
            team=team,
            tie=tie,
            misses=np.where(team, misses[1][:, None], misses[0][:, None]),
            delivered=np.where(team, delivered[1][:, None], delivered[0][:, None]),
        )
        for metric in METRICS:
            policy[metric] += picked[metric]
        if fixed:
            for label, mask in (("tie", tie[:, 2]), ("strict", ~tie[:, 2])):
                parts = dict(
                    cells=mask * 1,
                    requests=mask * 10 * n,
                    mornings=mask * 10,
                    switched=mask * (team[:, 2] != team[:, 1]),
                )
                for metric in ("team", "misses", "delivered"):
                    for i in (1, 2):
                        parts[metric + "_" + NAMES[i]] = mask * picked[metric][:, i] * 1
                    parts[metric + "_histogram_minus_local"] = (
                        parts[metric + "_histogram"] - parts[metric + "_local"]
                    )
                for field, vec in parts.items():
                    strata[label][field] = strata[label].get(field, 0) + vec
            for i, rule in enumerate(NAMES):
                r = saved[m, s, rule]
                assert r["chosen"] == FORMS[int(team[0, i])]
                for metric in METRICS[1:]:
                    assert int(r[metric]) == picked[metric][0, i]
    for f in FORMS:
        for metric in ("rps", "brier"):
            for i, name in enumerate(NAMES[:3]):
                close([r[f"{f}_{metric}_{name}"] for r in rows], matrices[f][metric][:, i] / 96)
    for metric in METRICS:
        for i, rule in enumerate(NAMES):
            close([r[f"{metric}_{rule}"] for r in rows], policy[metric][:, i])
    if fixed:
        ties = read("ties")
        assert len(ties) == 514
        for label, fields in strata.items():
            subset = [r for r in ties if r["histogram_risk"] == label]
            assert [int(r["split"]) for r in subset] == list(range(257))
            for field, vec in fields.items():
                close([r[field] for r in subset], vec)
        print("Verified all 514 tie and strict-risk groups.")


def check_ranges():
    draws = np.random.default_rng(20261226).choice(12, size=(10_000, 12))
    cells, influence, scores = read("cells"), read("influence"), read("scores")
    assert (len(influence), len(scores)) == (480, 20)
    pairs = sorted({r["mechanism"] for r in cells})
    for row in scores + read("strata"):
        subset = [
            r
            for r in cells
            if r["formation"] == row["formation"]
            and row.get("model", "all") in (r["model"], "all")
            and row.get("stratum", "all")
            in ("all", "any_zero" if int(r["train_zeros"]) else "no_zero")
        ]
        v = np.array([[float(r[f"{name}_{row['metric']}"]) for name in NAMES[:3]] for r in subset])
        pair = np.array([pairs.index(r["mechanism"]) for r in subset])
        counts = np.stack([(draws == i).sum(1) for i in range(12)], axis=1)[:, pair]
        good = counts.sum(1) > 0
        assert (~good).sum() == int(row.get("n_boot_omitted", 0))
        samples = counts[good] @ v / counts[good].sum(1)[:, None]
        close([row[k] for k in NAMES[:3]], v.mean(0))
        for a, b in ((1, 0), (2, 1), (2, 0)):
            key = NAMES[a] + "_minus_" + NAMES[b]
            close(row[key], (v[:, a] - v[:, b]).mean())
            close(
                [row[key + "_lo"], row[key + "_hi"]],
                np.percentile(samples[:, a] - samples[:, b], [2.5, 97.5]),
            )
        if "model" in row:
            for r in influence:
                if all(row[field] == r[field] for field in ("model", "metric", "formation")):
                    mask = pair == pairs.index(r["mechanism"])
                    expected = v[mask if r["group"] == "pair" else ~mask].mean(0)
                    close([r[k] for k in NAMES[:3]], expected)
    print("Verified fixed score ranges, conditioned strata, all pairs and leave-one-pair-out rows.")


def check_policy():
    rows, choices = read("policy"), read("choices")
    assert len(rows) == 116
    pairs = sorted({r["mechanism"] for r in choices})
    draws = np.random.default_rng(20261226).choice(12, size=(10_000, 12))
    for r in rows:
        subset = [
            x
            for x in choices
            if r["model"] in ("all", x["model"])
            and (
                r["group"] == "all" or (r["group"] == "pair") == (x["mechanism"] == r["mechanism"])
            )
        ]
        assert int(r["cells"]) * 4 == len(subset)
        assert int(r["requests"]) * 4 == sum(int(x["requests"]) for x in subset)
        values = np.zeros((12, 4), dtype=int)
        for x in subset:
            val = x["chosen"] == "team" if r["metric"] == "team" else int(x[r["metric"]])
            values[pairs.index(x["mechanism"]), NAMES.index(x["rule"])] += val
        close([r[k] for k in NAMES], values.sum(0))
        for a, b in ((1, 0), (2, 1), (2, 0)):
            key = NAMES[a] + "_minus_" + NAMES[b]
            diff = values[:, a] - values[:, b]
            close(r[key], diff.sum())
            if r["group"] == "all":
                close(
                    [r[key + "_lo"], r[key + "_hi"]], np.percentile(diff[draws].sum(1), [2.5, 97.5])
                )
    print("Verified policy counts and paired differences for models, pairs and omissions.")


def check_summary(rows):
    summary = read("summary")
    assert len(summary) == 24
    for row in summary:
        key = row["metric"]
        label, b = key.split("_minus_")
        metric, a = label.rsplit("_", 1)
        x = np.array([float(r[metric + "_" + a]) - float(r[metric + "_" + b]) for r in rows])
        close(x, [r[key] for r in rows])
        close(row["fixed"], x[0])
        x = x[1:]
        close(
            [row[k] for k in ("minimum", "q025", "median", "q975", "maximum")],
            np.percentile(x, [0, 2.5, 50, 97.5, 100]),
        )
        close(
            [row[k] for k in ("negative", "zero", "positive")],
            [(x < -1e-12).sum(), (abs(x) <= 1e-12).sum(), (x > 1e-12).sum()],
        )
    print("Verified all 24 split summaries against the 256 alternative partitions alone.")


def run():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    edge_checks()
    records, sizes = {}, {}
    with gzip.open("inputs/clinic/episodes_of_record.csv.gz", "rt", newline="") as fp:
        for r in csv.DictReader(fp):
            key = r["model"], r["scenario"], r["formation"]
            if (
                r["set"] != "corpus_of_record"
                or r["mitigation"] != "none"
                or key[0].lower().startswith("qwen")
                or key[2] not in FORMS
            ):
                continue
            e = int(r["epoch"])
            assert e not in records.setdefault(key, {})
            records[key][e] = int(r["joint"])
            sizes[key] = int(r["n_contests"])
    data = {k: (sizes[k], [records[k][e] for e in range(1, 21)]) for k in records}
    exact_fixed(data)
    rows = read("splits")
    rng = random.Random(1729)
    ids = list(range(1, 21))
    draws = [ids[:10]]
    while len(draws) < 257:
        sample = sorted(rng.sample(ids, 10))
        if sample not in draws:
            draws.append(sample)
    for i, r in enumerate(rows):
        assert list(map(int, r["train_epochs"].split("|"))) == draws[i]
        assert list(map(int, r["test_epochs"].split("|"))) == sorted(set(ids) - set(draws[i]))
    assert len(rows) == 257
    replay(data, rows, True)
    prefixes = read("prefixes")
    assert len(prefixes) == 9 and prefixes[-1] == rows[0]
    for m, r in enumerate(prefixes, 2):
        assert list(map(int, r["train_epochs"].split("|"))) == ids[:m]
        assert r["test_epochs"] == rows[0]["test_epochs"]
        replay(data, [r], False)
    print("Replayed scores, choices, strict misses and volume for 257 splits and 9 prefixes.")
    check_ranges()
    check_policy()
    check_summary(rows)


if __name__ == "__main__":
    run()
