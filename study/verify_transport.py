import json
from fractions import Fraction as F
from pathlib import Path


def check(cert):
    threshold, answer, U, price = [
        F(cert[k]) for k in ("threshold", "maximum", "moment_ceiling", "ceiling_price")
    ]
    w = list(map(F, cert["weights"]))
    laws = [{F(x): F(p) for x, p in d.items()} for d in cert["marginals"]]
    assert len(laws) == len(w) and min(w) > 0 and sum(w) == 1
    assert all(min(d.values()) > 0 and sum(d.values()) == 1 for d in laws)
    assert price >= 0 and 0 < answer <= U <= 1

    paths = [(F(y["mass"]), list(map(F, y["minimum"]))) for y in cert["demands"]]
    assert sum(v for v, q in paths) == answer
    for v, q in paths:
        assert v > 0 and len(q) == len(w) and all(x in d for x, d in zip(q, laws))
        assert sum(b * x for b, x in zip(w, q)) >= threshold
    for j, law in enumerate(laws):
        for t in law:
            assert sum(v for v, q in paths if q[j] >= t) <= sum(p for x, p in law.items() if x >= t)

    if U < 1:
        slope = intercept = F(0)
        for b, law in zip(w, laws):
            tail = 0
            for x, p in sorted(law.items(), reverse=True):
                tail += p
                if tail > U:
                    break
            slope += b * x
            intercept += b * sum(p * max(0, z - x) for z, p in law.items())
        assert slope < threshold and U * (threshold - slope) >= intercept

    fees = [{x: F(0) for x in law} for law in laws]
    for r in cert["prices"]:
        i = r["cell"]
        cost = F(r["price"])
        cut = F(r["cut"])
        assert 0 <= i < len(laws) and cost > 0 and cut in laws[i]
        for x in fees[i]:
            if x >= cut:
                fees[i][x] += cost
    upper = price * U + sum(sum(p * fee[x] for x, p in law.items()) for fee, law in zip(fees, laws))
    assert upper == answer
    states = {F(0): F(0)}
    for b, fee in zip(w, fees):
        more = {}
        for prior, value in states.items():
            for x, c in fee.items():
                v = value + b * x
                k = prior + c
                if k not in more or more[k] < v:
                    more[k] = v
        states = {}
        high = None
        for cost, val in sorted(more.items()):
            if high is None or high < val:
                states[cost] = val
                high = val
    assert all(cost + price >= 1 or val < threshold for cost, val in states.items())
    return answer


if __name__ == "__main__":
    records = json.loads(Path("audit/transport_certificates.json").read_bytes())
    for k, cert in records.items():
        print(k, check(cert))
    print("PASS", len(records), "exact primal and dual certificates on untruncated laws")
