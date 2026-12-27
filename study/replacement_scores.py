import csv
from collections import defaultdict
from fractions import Fraction as F
from gzip import open as gzopen
from itertools import accumulate, product
from math import comb, lcm
from pathlib import Path

FORMS = ("coordinator", "team")
MODES = ("ten_shot", "cold")
BIN, BETA, HIST, LOCAL = "binomial", "beta_binomial", "empirical", "local_beta_binomial"
PAIRS = ((BETA, BIN), (HIST, BIN), (HIST, BETA), (LOCAL, BIN), (LOCAL, BETA), (HIST, LOCAL))
TOL = F(1, 10**12)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def archive(root):
    data, sizes = defaultdict(dict), {}
    with gzopen(
        root / "inputs/clinic/episodes_of_record.csv.gz", "rt", newline="", encoding="utf-8"
    ) as stream:
        for r in csv.DictReader(stream):
            model, form, scenario = key = r["model"], r["formation"], r["scenario"]
            if (
                model.lower().startswith("qwen")
                or form not in FORMS
                or r["set"] != "corpus_of_record"
                or r["mitigation"] != "none"
            ):
                continue
            epoch, y, n = int(r["epoch"]), int(r["joint"]), int(r["n_contests"])
            require(epoch not in data[key] and 0 <= y <= n and n > 0, (key, epoch, y))
            require(sizes.setdefault(scenario, n) == n, scenario)
            data[key][epoch] = y
    models = sorted({key[0] for key in data})
    mechs = {s.rsplit("_", 1)[0] for s in sizes}
    require(
        len(models) == 4
        and len(mechs) == 12
        and set(sizes) == {m + v for m in mechs for v in ("_plain", "_split")},
        "panel",
    )
    panel = {}
    for key in product(models, FORMS, sorted(sizes)):
        require(set(data[key]) == set(range(1, 21)), key)
        y = [data[key][e] for e in range(1, 21)]
        panel[key] = sizes[key[2]], y[:10], y[10:]
    return panel


def local_law(n, train):
    m, total = len(train), sum(train)
    p = F(total, m * n)
    v = F(m * sum(y * y for y in train) - total**2, m * (m - 1) * n * n)
    h = p * (1 - p) + v / m
    den = h * (1 - F(1, n))
    rho = min(F(1), max(F(0), (v - h / n) / den)) if den else F(0)
    if rho == 1:
        pmf = [1 - p] + [F(0)] * (n - 1) + [p]
    else:
        a, b = p.numerator, p.denominator
        c, d = rho.numerator, rho.denominator

        def rising(z):
            out = [1]
            for j in range(n):
                out.append(out[-1] * (z * (d - c) + j * b * c))
            return out

        left, right = rising(a), rising(b - a)
        raw = [comb(n, j) * left[j] * right[n - j] for j in range(n + 1)]
        norm = sum(raw)
        pmf = [F(w, norm) for w in raw]
    require(sum(j * w for j, w in enumerate(pmf)) == n * p, "local mean")
    require(
        sum((j - n * p) ** 2 * w for j, w in enumerate(pmf))
        == n * p * (1 - p) * (1 + (n - 1) * rho),
        "local variance",
    )
    return rho, pmf


def rps_curve(pmf):
    n = len(pmf) - 1
    den = lcm(*(w.denominator for w in pmf))
    cdf = list(accumulate(w.numerator * (den // w.denominator) for w in pmf[:-1]))
    num = sum((den - z) ** 2 for z in cdf)
    scores = [F(num, n * den**2)]
    for z in cdf:
        num += den * (2 * z - den)
        scores.append(F(num, n * den**2))
    return scores


def forecasts(root, panel):
    curves, risks, local = {}, {}, {}
    path = root / "tables/clinic_forecast_cells.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            mode, method = r["mode"], r["method"]
            if method not in (BIN, BETA, HIST):
                continue
            key = r["model"], r["formation"], r["scenario"]
            tag = key, mode, method
            require(tag not in curves and mode in MODES, tag)
            n, train, test = panel[key]
            pmf = [F(w) for w in r["pmf_0_through_n"].split("|")]
            require(
                len(pmf) == n + 1 == int(r["n_contests"]) + 1
                and min(pmf) >= 0
                and abs(sum(pmf) - 1) < TOL
                and int(r["n_sessions"]) == len(test),
                tag,
            )
            p = F(r["mean_fraction"])
            require(abs(sum(j * w for j, w in enumerate(pmf)) / n - p) < TOL, tag)
            if mode == "ten_shot":
                require(abs(p - F(sum(train), n * len(train))) < TOL, tag)
                if method == HIST:
                    require(pmf == [F(train.count(y), len(train)) for y in range(n + 1)], tag)
            curves[tag] = rps_curve(pmf)
            rps = sum(curves[tag][y] for y in test) / len(test)
            risks[tag] = sum(pmf[: (n + 1) // 2])
            require(abs(rps - F(r["rps"])) < TOL and abs(risks[tag] - F(r["predicted"])) < TOL, tag)
    require(set(curves) == set(product(panel, MODES, (BIN, BETA, HIST))), "forecast coverage")
    for key, (n, train, _) in panel.items():
        rho, pmf = local_law(n, train)
        local[key] = rho
        curves[key, "ten_shot", LOCAL] = rps_curve(pmf)
    return curves, risks, local


def reverse(total, changes):
    if not total:
        return [], None, None
    direction = 1 if total < 0 else -1
    selected = []
    for gain, record in sorted(changes, key=lambda x: x[0], reverse=True):
        if gain <= 0:
            break
        before = total
        total += direction * gain
        selected.append((gain, record))
        if direction * total > 0:
            return selected, before, total
    return [], None, None


def compare(panel, curves, local, form, mode, a, b):
    labels = dict(formation=form, mode=mode, method=a, comparator=b)
    cells, choices, witnesses = [], [], []
    for key, (n, _, test) in panel.items():
        model, formation, scenario = key
        if formation != form:
            continue
        ca, cb = (curves[key, mode, method] for method in (a, b))
        diff = [x - y for x, y in zip(ca, cb, strict=True)]
        low = min(range(n + 1), key=diff.__getitem__)
        high = max(range(n + 1), key=diff.__getitem__)
        zeros = test.count(0)
        sa, sb = (sum(c[y] for y in test) for c in (ca, cb))
        cells.append(
            dict(
                **labels,
                model=model,
                scenario=scenario,
                n_contests=n,
                local_rho=local[key] if mode == "ten_shot" else None,
                test_records=len(test),
                test_zeros=zeros,
                method_sum=sa,
                comparator_sum=sb,
                delta_sum=sa - sb,
                delta_at_zero=diff[0],
                y_min=low,
                delta_min=diff[low],
                y_max=high,
                delta_max=diff[high],
            )
        )
        for epoch, y in enumerate(test, 11):
            choices.append(
                ((model, scenario, epoch, n, y), diff[y], low, diff[low], high, diff[high])
            )

    def total(k):
        return sum(c[k] for c in cells)

    count, base = total("test_records"), total("delta_sum")
    row = dict(
        **labels,
        cells=len(cells),
        test_records=count,
        test_zeros=total("test_zeros"),
        method_rps=total("method_sum") / count,
        comparator_rps=total("comparator_sum") / count,
        rps_delta=base / count,
        original_winner=a if base < 0 else b if base > 0 else "tie",
    )
    for side in ("min", "max"):
        change = sum(c["test_zeros"] * (c["delta_" + side] - c["delta_at_zero"]) for c in cells)
        row["zeros_" + side + "_delta"] = (base + change) / count
    require(row["zeros_min_delta"] <= row["rps_delta"] <= row["zeros_max_delta"], labels)
    for subset in ("zeros", "any"):
        changes = []
        for meta, d, low, lo, high, hi in choices:
            if subset == "zeros" and meta[-1] != 0:
                continue
            gain, new = (hi - d, high) if base < 0 else (d - lo, low)
            changes.append((gain, (meta, new)))
        selected, before, after = reverse(base, changes)
        row[subset + "_min_reverse"] = len(selected) or None
        row[subset + "_delta_before"] = before / count if selected else None
        row[subset + "_delta_after"] = after / count if selected else None
        for rank, (gain, ((model, scenario, epoch, n, y), new)) in enumerate(selected, 1):
            witnesses.append(
                dict(
                    **labels,
                    eligible=subset,
                    rank=rank,
                    model=model,
                    scenario=scenario,
                    epoch=epoch,
                    n_contests=n,
                    old_count=y,
                    new_count=new,
                    delta_change=(gain if base < 0 else -gain) / count,
                )
            )
    return row, cells, witnesses


def binomial_gap(n, coord_total, team_total, m=10):
    den = n * m

    def numerator(z):
        return sum(comb(n, j) * z**j * (den - z) ** (n - j) for j in range((n + 1) // 2))

    return F(numerator(coord_total) - numerator(team_total), den**n)


def precision(panel, risks):
    cells, rows = [], []
    for (model, form, scenario), (n, train, test) in panel.items():
        if form != FORMS[0]:
            continue
        keys = [(model, f, scenario) for f in FORMS]
        tc, tt = [sum(panel[key][1]) for key in keys]
        gap = binomial_gap(n, tc, tt, len(train))

        def forecast_gap(method):
            return risks[keys[0], "ten_shot", method] - risks[keys[1], "ten_shot", method]

        beta_gap = forecast_gap(BETA)

        require((gap > 0) == (tt > tc) and (gap == 0) == (tt == tc), keys)
        require(
            (gap > TOL) == (forecast_gap(BIN) > TOL)
            and (abs(gap) <= TOL) == (abs(forecast_gap(BIN)) <= TOL),
            keys,
        )
        row = dict(
            model=model,
            scenario=scenario,
            n_contests=n,
            mornings=len(test),
            coordinator_train_total=tc,
            team_train_total=tt,
            binomial_gap=gap,
            beta_binomial_gap=beta_gap,
        )
        for label, choose_team, tied in (
            ("tolerant", gap > TOL, abs(gap) <= TOL),
            ("strict", tt > tc, tt == tc),
            ("beta", beta_gap > TOL, abs(beta_gap) <= TOL),
        ):
            y = panel[keys[int(choose_team)]][2]
            row[label + "_choice"] = FORMS[int(choose_team)]
            row[label + "_tie"] = int(tied)
            row[label + "_delivered"] = sum(y)
            row[label + "_misses"] = sum(2 * k < n for k in y)
        row["changed"] = int(row["tolerant_choice"] != row["strict_choice"])
        row["delivered_change"] = row["strict_delivered"] - row["tolerant_delivered"]
        row["misses_change"] = row["strict_misses"] - row["tolerant_misses"]
        cells.append(row)
    for rule in ("tolerant", "strict", "beta"):

        def total(field):
            return sum(c[rule + "_" + field] for c in cells)

        teams = sum(c[rule + "_choice"] == "team" for c in cells)
        saved = total("misses") - sum(c["beta_misses"] for c in cells)
        lost = total("delivered") - sum(c["beta_delivered"] for c in cells)
        rows.append(
            dict(
                method=BETA if rule == "beta" else BIN,
                tolerance=0 if rule == "strict" else TOL,
                cells=len(cells),
                coordinator_choices=len(cells) - teams,
                team_choices=teams,
                ties=total("tie"),
                mornings=sum(c["mornings"] for c in cells),
                requests=sum(c["mornings"] * c["n_contests"] for c in cells),
                misses=total("misses"),
                delivered=total("delivered"),
                changed_vs_tolerant=sum(c[rule + "_choice"] != c["tolerant_choice"] for c in cells),
                changed_vs_beta=sum(c[rule + "_choice"] != c["beta_choice"] for c in cells),
                beta_misses_saved=saved,
                beta_requests_lost=lost,
                equal_loss_price=F(lost, saved) if saved and saved * lost >= 0 else None,
            )
        )
    return rows, cells


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: float(v) if isinstance(v, F) else v for k, v in row.items()})


def build(root: Path, out: Path):
    panel = archive(root)
    curves, risks, local = forecasts(root, panel)
    summary, cells, witnesses = [], [], []
    for form, mode, (a, b) in product(FORMS, MODES, PAIRS):
        if mode == "cold" and LOCAL in (a, b):
            continue
        row, group, edits = compare(panel, curves, local, form, mode, a, b)
        summary.append(row)
        cells.extend(group)
        witnesses.extend(edits)
    policy, decisions = precision(panel, risks)
    out.mkdir(parents=True, exist_ok=True)
    for suffix, rows in (
        ("", summary),
        ("_cells", cells),
        ("_witnesses", witnesses),
        ("_policy", policy),
        ("_decisions", decisions),
    ):
        write(out / ("replacement_scores" + suffix + ".csv"), rows)


def run(root: Path = Path(".")):
    root = Path(root)
    build(root, root / "tables")


if __name__ == "__main__":
    run()
