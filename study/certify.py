from collections import defaultdict
from math import comb

import numpy as np

from .counts import product
from .files import put, read


def pav(x):
    stack = []
    for t in x:
        stack.append((float(t), 1))
        while len(stack) > 1 and stack[-1][0] * stack[-2][1] > stack[-2][0] * stack[-1][1]:
            s, m = stack.pop()
            u, k = stack.pop()
            stack.append((s + u, m + k))
    return np.array([s / m for s, m in stack for _ in range(m)])


def cdf(n, p):
    return np.array([comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(n)]).cumsum()


def certify(y, b):
    u = pav(y - b)
    x = y - u
    if min(x) < -1e-12 or max(x) > 1 + 1e-12:

        def root(y, t):
            if t < 1e-14:
                return float(y[-1])
            if t > len(y) - 1e-14:
                return float(y[0] - 1)
            u = (y.sum() - t) / len(y)
            for _ in range(len(y) + 1):
                z = y - u
                neg = z < 0
                pos = z > 1
                if not (neg.any() or pos.any()):
                    break
                if (neg | pos).all():
                    break
                v = (y[~(neg | pos)].sum() + pos.sum() - t) / (~(neg | pos)).sum()
                if abs(u - v) < 1e-14:
                    break
                u = v
            return float(u)

        pos = 0
        u = np.empty_like(y)
        while pos < len(y):
            q, i = max((root(y[pos:j], b[pos:j].sum()), j) for j in range(pos + 1, len(y) + 1))
            u[pos:i] = q
            pos = i
        x = np.clip(y - u, 0.0, 1.0)
    slack = (b - x).cumsum()
    assert slack.min() > -1e-11 and abs(slack[-1]) < 1e-11
    assert np.min(np.diff(np.r_[0.0, x, 1.0])) >= -1e-11
    assert abs(u @ (b - x)) < 1e-10 and np.diff(u).max() < 1e-11
    assert np.max(np.abs(x - np.clip(y - u, 0, 1))) < 1e-11
    return float(np.mean(y * (1 - y) + (y - x) ** 2)), x, u


def relax(y, p, eps):
    n = len(y)
    bl = cdf(n, max(0.0, p - eps))
    bu = cdf(n, min(1.0, p + eps))
    a = np.maximum(0.0, pav(y - bl))
    z = np.minimum(0.0, pav(y - bu))
    assert abs(a @ z) < 1e-11
    u = a + z

    assert abs(u @ (y - u) - a @ bl - z @ bu) < 1e-10
    return float(np.mean(y * (1 - y) + u * u))


def block(y, t):
    d = len(y)
    if d == 1:
        return y[0] - t
    if sum(y) >= t:
        pts = y[::-1]
        sign = 1
    else:
        pts = [1 - v for v in y]
        sign = -1
        t = d - t
    s = 0.0
    for i, v in enumerate(pts):
        if i and s - t >= i * v:
            break
        s += v
    else:
        i = d
    return sign * ((s - t) / i)


def shifts(y, b):
    stack = []
    for j in range(len(y)):
        start = j
        t = b[j]
        u = y[j] - t
        while stack and stack[-1][0] < u:
            _, start, prev = stack.pop()
            t += prev
            u = block(y[start : j + 1], t)
        stack.append((u, start, t))
    return np.repeat([e[0] for e in stack], np.diff([e[1] for e in stack] + [len(y)]))


def bin_cdf(n, p):
    return np.cumsum([comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(n)])


def secant(y, b0, b1):
    delta = b0 - b1
    lo, hi = 0.0, 1.0
    best = -1.0
    for it in range(38):
        w = 0.0 if it == 0 else 1.0 if it == 1 else 0.5 * (lo + hi)
        b = b1 + w * delta
        u = shifts(y, b)
        assert np.max(np.diff(u)) <= 1e-13
        x = np.clip(y - u, 0.0, 1.0)
        bound = np.mean(y * (1 - y) + (x - y) ** 2)
        gap = 2 * (max(u @ b0, u @ b1) - u @ x) / len(y)
        best = max(best, bound - gap)
        if gap < 1.0e-12:
            break
        if u @ delta > 0:
            lo = w
        else:
            hi = w
    return best


def stronger(y, p, eps, steps=1):
    a = max(0.0, p - eps)
    b = min(1.0, p + eps)
    bb = [bin_cdf(len(y), q) for q in np.linspace(a, b, steps + 1)]
    return min(secant(y, b0, b1) for b0, b1 in zip(bb, bb[1:]))


def score_bound(universal):
    cells = {
        (r["model"], r["formation"], r["scenario"]): np.array(list(map(int, r["counts"].split())))[
            10:
        ]
        for r in read("tables/clinic_cells.csv")
    }
    rows = read("tables/clinic_forecast_cells.csv")
    keys = ["model", "formation", "scenario", "mode"]
    d = defaultdict(dict)
    for r in rows:
        d[tuple(r[x] for x in keys)][r["method"]] = r
    out = []
    scores = []
    details = []
    for key, group in d.items():
        k = cells[key[:3]]
        r = group["binomial"]
        n = int(r["n_contests"])
        y = (k[:, None] <= np.arange(n)).mean(0)
        p = float(r["mean_fraction"])
        b = cdf(n, p)
        assert abs(np.mean(y * (1 - y) + (b - y) ** 2) - float(r["rps"])) < 1e-11
        bound, proj, dual = certify(y, b)
        entry = {f: v for f, v in zip(keys, key)}
        base = dict(**entry, mechanism=r["mechanism"], p=p, n=n, bound=bound)
        assert relax(y, p, 0.0) <= bound + 1e-10
        for eps in [0.01, 0.05, 0.1, 1.0]:
            base["range_" + str(int(100 * eps))] = relax(y, p, eps)
        for eps, steps in [(0.01, 1), (0.05, 4), (0.1, 4), (1.0, 20)]:
            base["dual_" + str(int(100 * eps))] = stronger(y, p, eps, steps)
        base["any_mean"] = universal[r["formation"], r["model"], r["scenario"]]

        if r["mode"] == "ten_shot":
            h = (n + 1) // 2
            t = round(10 * p * n)
            a = product(n, 10, t, h)
            event = float((k < h).mean())
            base["brier_bound"] = (
                event * (1 - event) + (event - np.clip(event, a["prod_min"], a["prod_max"])) ** 2
            )
        for j in range(n):
            details.append(
                dict(
                    **entry,
                    cutoff=j,
                    empirical=y[j],
                    binomial=b[j],
                    projected=proj[j],
                    slack=(b - proj)[: j + 1].sum(),
                    dual=dual[j],
                )
            )
        for method, v in group.items():
            assert abs(float(v["mean_fraction"]) - p) < 1e-12
            base[method] = float(v["rps"])
            base[method + "_brier"] = float(v["brier"])
        out.append(base)
    methods = tuple(group)
    draw = np.random.default_rng(20261226).integers(0, 12, (10000, 12))
    for f in ("coordinator", "team"):
        for mode in ("ten_shot", "cold"):
            full = [x for x in out if x["formation"] == f and x["mode"] == mode]
            for m in ["all"] + sorted(set(x["model"] for x in full)):
                part = [x for x in full if m == "all" or x["model"] == m]
                columns = [
                    "bound",
                    "range_1",
                    "range_5",
                    "range_10",
                    "range_100",
                    "dual_1",
                    "dual_5",
                    "dual_10",
                    "dual_100",
                    "any_mean",
                ]
                if mode == "ten_shot":
                    columns += ["brier_bound"]
                names = sorted(set(x["mechanism"] for x in part))
                assert len(names) == 12
                for col in columns:
                    for method in methods:
                        var = method + ("_brier" if col == "brier_bound" else "")
                        board = np.array(
                            [
                                np.mean([x[var] - x[col] for x in part if x["mechanism"] == j])
                                for j in names
                            ]
                        )
                        lo, hi = np.quantile(board[draw].mean(1), [0.025, 0.975])
                        scores.append(
                            dict(
                                formation=f,
                                mode=mode,
                                system=m,
                                method=method,
                                comparator=col,
                                cells=len(part),
                                sessions=len(part) * 10,
                                score=np.mean([x[var] for x in part]),
                                floor=np.mean([x[col] for x in part]),
                                minus_floor=board.mean(),
                                p025=lo,
                                p975=hi,
                                mechanisms_better=int(sum(board < -1e-12)),
                                leave_out_worst=max((board.sum() - board) / 11),
                            )
                        )
    put("tables/score_certificate.csv", scores)
    put("tables/score_certificate_cells.csv", out)
    put("tables/score_certificate_cdf.csv", details)


def deletions():
    from itertools import combinations

    ans = []
    cells = []
    for f in ["coordinator", "team"]:
        for d in [0, 1, 2, 4]:
            retain = np.array(list(combinations(range(20), 20 - d)))
            r = 20 - d
            for x in read("tables/clinic_cells.csv"):
                if x["formation"] != f:
                    continue
                n = int(x["n"])
                k = np.array(list(map(int, x["counts"].split())))[retain]
                t = k.sum(1)
                v = (r * (k * k).sum(1) - t**2) / (r * (r - 1) * n * n)
                q, a = divmod(t, n)
                high = ((n - a) * q * (r - q) + a * (q + 1) * (r - q - 1)) / (r * (r - 1) * n * n)
                row = dict(
                    formation=f, model=x["model"], scenario=x["scenario"], discard=d, tried=len(v)
                )
                for label, g in [("lower", 1.0), ("exceed15", 1.5), ("exceed20", 2.0)]:
                    l = v - g * high
                    i = int(l.argmin())
                    row[label] = l[i]
                    row[label + "_drop"] = " ".join(
                        str(a + 1) for a in range(20) if a not in retain[i]
                    )
                cells.append(row)
            part = [x for x in cells if x["formation"] == f and x["discard"] == d]
            ans.append(
                dict(
                    formation=f,
                    discard=d,
                    retained=len(part) * r,
                    removed=d * len(part),
                    **{
                        field: np.mean([x[field] for x in part])
                        for field in ("lower", "exceed15", "exceed20")
                    },
                )
            )
    put("tables/clinic_deletions.csv", ans)
    put("tables/clinic_deletion_cells.csv", cells)


def exact(y, eps=2.0e-6):
    import heapq

    n = len(y)
    cache = {}

    def endpoint(a):
        if a not in cache:
            b = bin_cdf(n, a)
            u = shifts(y, b)
            x = np.clip(y - u, 0.0, 1.0)
            assert (
                (b - x).cumsum().min() > -1e-11
                and abs((b - x).sum()) < 1e-11
                and np.diff(x).min() > -1e-11
            )
            assert abs(u @ (b - x)) < 1e-11
            cache[a] = (b, np.mean(y * (1 - y) + (y - x) ** 2))
        return cache[a]

    def push(a, b):
        u = endpoint(a)[0]
        v = endpoint(b)[0]
        heapq.heappush(h, (secant(y, u, v), a, b))

    h = []
    for a in range(8):
        push(a / 8, (a + 1) / 8)
    while min(z[1] for z in cache.values()) - h[0][0] > eps:
        val, a, b = heapq.heappop(h)
        m = (a + b) / 2
        push(a, m)
        push(m, b)
        assert len(cache) < 400
    high, q = min((t[1], p) for p, t in cache.items())
    return h[0][0], high, q, len(cache)


def unrestricted():
    out = []
    for r in read("tables/clinic_cells.csv"):
        k = np.fromstring(r["counts"], sep=" ")[10:]
        y = (k[:, None] <= np.arange(int(r["n"]))).mean(0)
        lo, hi, q, used = exact(y)
        assert -1e-11 <= hi - lo <= 2.001e-6
        out.append(
            dict(
                formation=r["formation"],
                model=r["model"],
                scenario=r["scenario"],
                mechanism=r["mechanism"],
                floor=lo,
                relaxed_upper=hi,
                q_witness=q,
                grid=used,
            )
        )
    put("tables/clinic_unrestricted.csv", out)
    return {(r["formation"], r["model"], r["scenario"]): r["floor"] for r in out}


def run():
    score_bound(unrestricted())
    deletions()


if __name__ == "__main__":
    run()
