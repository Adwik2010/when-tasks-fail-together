import numpy as np

from .files import put, read


def run():
    cells = read("tables/clinic_cells.csv")
    by = lambda r: (r["model"], r["scenario"], r["formation"])
    data = {by(r): np.fromstring(r["counts"], sep=" ").astype(int) for r in cells}
    records = {by(r): r for r in read("tables/zero_cells.csv")}
    selected = {
        **{
            (x["model"], x["scenario"], x["method"]): x["chosen"]
            for x in read("tables/clinic_forecast_decisions.csv")
            if x["mode"] == "ten_shot"
        },
        **{
            (x["model"], x["scenario"], "hurdle"): x["hurdle_chosen"]
            for x in read("tables/zero_decisions.csv")
        },
    }
    fc = {
        (x["model"], x["scenario"], x["formation"], x["method"]): float(x["predicted"])
        for x in read("tables/clinic_forecast_cells.csv")
        if x["mode"] == "ten_shot"
    }
    policies = ["binomial", "beta_binomial", "shock", "empirical", "shrinkage", "hurdle"]
    keys = sorted({k[:2] for k in data})
    size = np.array([int(records[m, s, "coordinator"]["n"]) for m, s in keys])
    assert size.sum() == 1672 and len(keys) == 96

    arms = ["coordinator", "team"]
    ns = np.array([[data[m, s, a][10:].sum() for a in arms] for m, s in keys])
    ms = np.array(
        [[sum(2 * data[m, s, a][10:] < n) for a in arms] for (m, s), n in zip(keys, size)]
    )
    pred = np.array([[data[m, s, a][:10].mean() for a in arms] for m, s in keys])
    prices = [0, 1, 2, 5, 10, 20, 30, 50, 100, 200, 500, 1000]
    frontier = []
    switches = []
    for method in policies + ["oracle"]:
        if method == "oracle":
            q = ms / 10
            mu = ns / 10
        else:
            mu = pred
            q = np.array(
                [
                    [
                        float(records[m, s, a]["hurdle_risk"])
                        if method == "hurdle"
                        else fc[m, s, a, method]
                        for a in arms
                    ]
                    for m, s in keys
                ]
            )
        for j, (m, s) in enumerate(keys):
            a = mu[j, 0] - mu[j, 1]
            b = q[j, 0] - q[j, 1]
            switches.append(
                dict(
                    model=m,
                    scenario=s,
                    method=method,
                    coordinator_advantage=a,
                    excess_risk=b,
                    tie_price=a / b if b != 0 and a / b > 0 else None,
                )
            )
        for price in prices + [None]:
            if price is None:
                picked = (q[:, 0] - q[:, 1] > 1e-12).astype(int)
                if method != "oracle":
                    assert all(arms[t] == selected[m, s, method] for (m, s), t in zip(keys, picked))
            else:
                picked = (mu[:, 0] - mu[:, 1] < price * (q[:, 0] - q[:, 1]) - 1e-12).astype(int)
            ix = (np.arange(len(keys)), picked)
            delivered = int(ns[ix].sum())
            missed = int(ms[ix].sum())
            total = missed if price is None else 16720 - delivered + price * missed
            optimal = ms.min(1).sum() if price is None else 16720 + (-ns + price * ms).min(1).sum()
            assert total >= optimal
            if method == "oracle":
                assert total == optimal
            frontier.append(
                dict(
                    policy=method,
                    lambda_price="miss_only" if price is None else price,
                    team_choices=int(picked.sum()),
                    delivered=delivered,
                    opportunities=16720,
                    mean_fraction=np.mean(ns[ix] / (10 * size)),
                    misses=missed,
                    mornings=960,
                    cost=total,
                    oracle=optimal,
                    regret=total - optimal,
                )
            )
    put("tables/choice_prices.csv", frontier)
    put("tables/choice_switches.csv", switches)


if __name__ == "__main__":
    run()
