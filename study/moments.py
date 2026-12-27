from .files import save


def run():
    import csv
    import json
    from math import fsum
    from pathlib import Path

    def rows(file):
        with open("tables/" + file + ".csv", encoding="utf8", newline="") as f:
            return [r for r in csv.DictReader(f) if r["frame"] == "primary"]

    c = rows("cells")
    distributions = rows("distributions")
    w = {(z["arm"], z["wid"]): float(z["weight"]) for z in c}
    ave = lambda field: fsum(w[z["arm"], z["wid"]] * float(z[field]) for z in c)
    between = fsum(w[z["arm"], z["wid"]] * (float(z["mean"]) - ave("mean")) ** 2 for z in c)
    out = {"between_cell_means": between}
    for name, key in [("observed_mass", "V_obs"), ("reference_mass", "V_ind")]:
        mix = fsum(
            w[z["arm"], z["wid"]] * float(z[name]) * (float(z["fraction"]) - ave("mean")) ** 2
            for z in distributions
        )
        assert abs(mix - (between + 2 * ave(key) / 3)) < 1e-13
        mass = fsum(
            w[z["arm"], z["wid"]] * float(z[name])
            for z in distributions
            if z["n"] == "9" and z["k"] == "5"
        )

        def gap_set(z):
            k = int(z["k"])
            n = int(z["n"])
            return 2 * k >= n and 5 * k < 3 * n

        v = fsum(w[z["arm"], z["wid"]] * float(z[name]) for z in distributions if gap_set(z))
        out[name] = dict(mixture_variance=mix, five_of_nine=mass, from_half_to_three_fifths=v)
    x, y = out["observed_mass"], out["reference_mass"]
    out["mixture_ratio"] = x["mixture_variance"] / y["mixture_variance"]
    out["share_of_change"] = (x["five_of_nine"] - y["five_of_nine"]) / (
        x["from_half_to_three_fifths"] - y["from_half_to_three_fifths"]
    )
    from collections import Counter
    from fractions import Fraction
    from statistics import variance

    conflict = set(json.loads(Path("config/locked.json").read_bytes())["conflict"])
    with open("tables/primary_columns.csv", encoding="utf8", newline="") as f:
        columns = list(csv.DictReader(f))

    def block_reference():
        B = miss = 0.0
        pair_cells = both_vary = 0
        for row in c:
            wid, arm = row["wid"], row["arm"]
            ys = {
                u["slot"]: tuple(map(int, u["binary_ordered"]))
                for u in columns
                if u["wid"] == wid and u["arm"] == arm
            }
            pair = conflict.intersection(ys)
            n = len(ys)
            assert n == int(row["n"]) and len(pair) <= 2
            blocks = [col for key, col in ys.items() if key not in pair]
            if pair:
                totals = tuple(sum(vals) for vals in zip(*(ys[k] for k in pair)))
                blocks.append(totals)
                if len(pair) == 2:
                    pair_cells += 1
                    if all(len(set(ys[k])) == 2 for k in pair):
                        both_vary += 1
                        assert totals == (1, 1, 1)
            dist = Counter({0: 1})
            for v in blocks:
                d = Counter()
                for x, num in dist.items():
                    for y in v:
                        d[x + y] += num
                dist = d
            assert sum(dist.values()) == 3 ** len(blocks)
            B += w[arm, wid] * float(sum(variance(list(map(Fraction, v))) for v in blocks) / n**2)
            miss += (
                w[arm, wid] * sum(num for k, num in dist.items() if 2 * k < n) / sum(dist.values())
            )
        return dict(
            pair_cells=pair_cells,
            both_vary=both_vary,
            sample_variance=B,
            ratio=ave("V_obs") / B,
            shortfall=miss,
            gap=ave("tail") - miss,
        )

    out["output_pair_check"] = block_reference()
    save("tables/row_moments.json", out)
    return out
