import csv
from math import comb
from pathlib import Path
from struct import iter_unpack

REPEATS = (3, 4, 5, 10, 20)
SLOTS = (10, 20, 30)


def _base(r, t):
    if r == 0:
        return 0
    x, rem = divmod(t, r)
    return r * x * (x - 1) // 2 + x * rem


def _dp(repeats, slots):
    r_max, n_max = max(repeats), max(slots)

    if comb(r_max + n_max, r_max) >= 1 << 64:
        raise ValueError("Grid exceeds the packing bound")
    dp = [[0] * (r * n_max + 1) for r in range(r_max + 1)]
    offsets = [[_base(r, t) for t in range(len(row))] for r, row in enumerate(dp)]

    for row in dp:
        row[0] = 1
    for k in range(1, n_max + 1):
        cost = k * (k - 1) // 2
        for r in range(1, r_max + 1):
            old, new = dp[r - 1], dp[r]
            lo, hi = offsets[r - 1], offsets[r]
            for t in range(k, r * k + 1):
                shift = lo[t - k] + cost - hi[t]
                new[t] += old[t - k] << (64 * shift)
        if k in slots:
            for r in repeats:
                yield r, k, dp[r], offsets[r]


def _counts(packed):
    data = packed.to_bytes(8 * ((packed.bit_length() + 63) // 64), "little")
    return (c for (c,) in iter_unpack("<Q", data))


def atlas_rows(repeats=REPEATS, slots=SLOTS):
    for r, n, state, offsets in _dp(repeats, slots):
        most_t = most_tq = total = 0
        for t in range(r * n + 1):
            counts = list(_counts(state[t]))
            size = sum(counts)
            total += size
            if size > most_t:
                most_t, witness_t = size, t
            largest = max(counts)
            if largest > most_tq:
                most_tq, joint_t = largest, t
                joint_q = t + 2 * (offsets[t] + counts.index(largest))
        if total != comb(n + r, r):
            raise ArithmeticError("Histogram count failed the stars-and-bars check")
        yield dict(
            repeats=r,
            slots=n,
            all_histograms=total,
            max_histograms_T=most_t,
            bits_T=(most_t - 1).bit_length(),
            witness_T=witness_t,
            max_histograms_TQ=most_tq,
            bits_TQ=(most_tq - 1).bit_length(),
            witness_T_for_TQ=joint_t,
            witness_Q_for_TQ=joint_q,
        )


def run(output_dir=None):
    dest = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).resolve().parents[1] / "tables"
    )
    dest.mkdir(parents=True, exist_ok=True)
    rows = sorted(atlas_rows(), key=lambda row: (row["repeats"], row["slots"]))
    with (dest / "reporting_atlas.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    run()
