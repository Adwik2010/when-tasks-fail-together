import argparse
import csv
import gzip
import hashlib
import itertools
import json
import os
import sys
from collections import Counter, defaultdict, namedtuple
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np

EPISODES = "episodes_of_record.csv.gz"
PUBLISHED = "reference.json"
HASHES = {
    EPISODES: "f2e30ae61d603a9d5c11b4602a09dd48137a4ac98878b3cbfc70a4248b63ad3d",
    PUBLISHED: "aa5bfbdc1796186af943471745e759b88f94c209db173dae48d29620b552b744",
}
CORPUS, SILENT, MIT = "corpus_of_record", "silent_e1_5", "mitigations_e1_10"
MODELS = ["claude-opus-5", "claude-sonnet-5", "gpt-5.6-sol", "gpt-5.6-terra", "qwen3.8-max"]
FORMS = ["coordinator", "team"]
CONDS = ["assembled", "scattered", "both"]
SUFFIXES = ["plain", "split"]
SEED = 20260908
REPS = 2000
Episode = namedtuple("Episode", "epoch n met joint instrument source plan_extra")


def require(condition, diagnostic):
    if not condition:
        raise ValueError(diagnostic)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_counts(row):
    require(row.n > 0 and 0 <= row.joint <= row.met <= row.n, row)


def read_data(base):
    folder = Path(base) / "inputs" / "clinic"
    for filename, expected in HASHES.items():
        require(digest(folder / filename) == expected, f"unexpected contents of {filename}")
    ref = json.loads((folder / PUBLISHED).read_bytes())
    sets = Counter()
    groups = defaultdict(lambda: defaultdict(list))
    with gzip.open(folder / EPISODES, "rt", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            scheme, model, form, arm, board = (
                r[k] for k in ("set", "model", "formation", "mitigation", "scenario")
            )
            episode = Episode(
                int(r["epoch"]),
                int(r["n_contests"]),
                int(r["met"]),
                int(r["joint"]),
                r["instrument"],
                r["source"],
                int(r["plan_extra"]),
            )
            check_counts(episode)
            sets[scheme] += 1
            groups[scheme, model, form, arm][board].append(episode)
            if scheme == CORPUS and model in MODELS[:2] and episode.epoch <= 10:
                groups[MIT, model, form, arm][board].append(episode)
    require(dict(sets) == {s: v["episodes"] for s, v in ref["sets"].items()}, sets)
    for group, boards in groups.items():
        require(len(boards) == 24, group)
        for board, rows in boards.items():
            require(len({r.epoch for r in rows}) == len(rows), (group, board))
            require(len({r.n for r in rows}) == 1, (group, board, "varying n"))
            boards[board] = tuple(sorted(rows))
    return ref, groups, sets


def shortened(rows):
    runs = []
    for _, run in itertools.groupby(enumerate(rows), key=lambda x: x[1].epoch - x[0]):
        epochs = [r.epoch for i, r in run]
        runs.append(str(epochs[0]) if len(epochs) == 1 else f"{epochs[0]}-{epochs[-1]}")
    return ",".join(runs)


def condition_of(board):
    return SUFFIXES.index(board.rsplit("_", 1)[1])


def boards_for(boards, ci, scheme):
    selected = sorted(b for b in boards if ci == 2 or condition_of(b) == ci)
    if scheme == CORPUS and ci == 2:
        selected.sort(key=lambda b: (condition_of(b), b.rsplit("_", 1)[0]))
    return selected


def rng(*indices):
    return np.random.default_rng([SEED, *indices])


def draws(gen, size):
    return gen.integers(0, size, (REPS, size))


def sample(rows, indices, scheme, percent=False):
    order = sorted(rows, key=lambda r: str(r.epoch)) if scheme == CORPUS else rows
    success = np.array([r.joint for r in order], dtype=np.int64)[indices].sum(axis=1)
    trials = np.array([r.n for r in order], dtype=np.int64)[indices].sum(axis=1)
    return (100 * success if percent else success) / trials


def bounds(rates, multiplier=1):
    return tuple(round(multiplier * float(x), 2) for x in np.percentile(rates, [2.5, 97.5]))


def counts(rows):
    return dict(
        episodes=len(rows),
        n=sum(r.n for r in rows),
        met=sum(r.met for r in rows),
        joint=sum(r.joint for r in rows),
    )


def cell(group, boards, board):
    scheme, model, form, arm = group
    mi, bi = MODELS.index(model), sorted(boards).index(board)
    rows = boards[board]
    if scheme == CORPUS:
        families = sorted({b.rsplit("_", 1)[0] for b in boards})
        gen = rng(
            mi, FORMS.index(form), condition_of(board), families.index(board.rsplit("_", 1)[0])
        )
    elif scheme == SILENT:
        gen = rng(mi, 90, bi)
    else:
        gen = rng(mi, bi)
    rates = sample(rows, draws(gen, len(rows)), scheme, percent=scheme != CORPUS)
    lo, hi = bounds(rates, 100 if scheme == CORPUS else 1)
    c = counts(rows)
    return dict(
        **c,
        epochs=shortened(rows),
        lo=lo,
        hi=hi,
        joint_pct=round(100 * c["joint"] / c["n"], 2),
        met_pct=round(100 * c["met"] / c["n"], 2),
        sim_instruments=dict(Counter(r.instrument for r in rows)),
    )


def pooled(group, boards, ci):
    scheme, model, form, arm = group
    mi = MODELS.index(model)
    selected = boards_for(boards, ci, scheme)
    k = len(selected)
    if scheme == CORPUS:
        gen = rng(mi, FORMS.index(form), ci, 1)
    elif scheme == SILENT:
        gen = rng(mi, 10, ci)
    else:
        idx = FORMS.index(form) if arm == "none" else ["s1", "s2", "s3"].index(arm) + 2
        gen = rng(mi, idx, ci)

        require(all(len(boards[b]) == 10 for b in selected), group)
        blocks = gen.integers(0, 10, (REPS, k, 10))
    totals = np.zeros(REPS)
    joint, met = [], []
    for i, b in enumerate(selected):
        rows = boards[b]
        c = counts(rows)
        joint.append(c["joint"] / c["n"])
        met.append(c["met"] / c["n"])
        indices = blocks[:, i] if scheme == MIT else draws(gen, len(rows))
        totals += sample(rows, indices, scheme)
    lo, hi = bounds(totals / k, 100) if scheme == CORPUS else bounds(100 * totals / k)
    c = counts([r for b in selected for r in boards[b]])

    def avg(values):
        return round(100 * (sum(values) / k if scheme == MIT else float(np.mean(values))), 2)

    return dict(
        **c,
        n_scenarios=k,
        lo=lo,
        hi=hi,
        joint_pct=avg(joint),
        met_pct=avg(met),
        met_pooled_pct=round(100 * c["met"] / c["n"], 2),
    )


def paired(groups, model, form, ci):
    s = groups[SILENT, model, "team_silent", "none"]
    c = groups[CORPUS, model, form, "none"]
    seed = [SEED, MODELS.index(model), 0 if form == "team" else 2, ci]
    gen = np.random.default_rng(seed)
    boot = np.zeros((2, REPS))
    means = [[], []]
    n_pairs = 0
    for board in boards_for(s, ci, SILENT):
        by_epoch = [{r.epoch: r for r in side[board]} for side in (s, c)]
        common = sorted(by_epoch[0].keys() & by_epoch[1].keys())
        if not common:
            continue
        require(max(common) <= 5, common)
        n_pairs += len(common)
        indices = draws(gen, len(common))
        for i in (0, 1):
            matched = [by_epoch[i][e] for e in common]
            board_counts = counts(matched)
            means[i].append(board_counts["joint"] / board_counts["n"])
            boot[i] += sample(matched, indices, SILENT)
    k = len(means[0])
    x, y = 100 * boot / k
    a, b = [100 * float(np.mean(v)) for v in means]
    d = np.subtract(*means)
    sl, sh = bounds(x)
    rl, rh = bounds(y)
    lo, hi = bounds(x - y)
    return dict(
        n_scenarios=k,
        n_pairs=n_pairs,
        silent_pct=round(a, 2),
        reference_pct=round(b, 2),
        silent_lo=sl,
        silent_hi=sh,
        reference_lo=rl,
        reference_hi=rh,
        diff_pp=round(a - b, 2),
        lo=lo,
        hi=hi,
        silent_ahead=int(sum(d > 1e-12)),
        reference_ahead=int(sum(d < -1e-12)),
        ties=int(sum(abs(d) <= 1e-12)),
        seed=seed,
    )


def index_rows(rows, keys):
    result = {
        tuple(row[k] for k in keys): {k: v for k, v in row.items() if k not in keys} for row in rows
    }
    require(len(result) == len(rows), "duplicate reference rows")
    return result


def baseline(ref, groups):
    identifiers = ["instrument", "model", "formation", "mitigation"]
    cells = index_rows(ref["cells"], identifiers + ["scenario"])
    pools = index_rows(ref["pooled"], identifiers + ["condition"])
    pairs = index_rows(ref["paired"], ["model", "reference_formation", "condition"])
    require(
        len(cells) == sum(map(len, groups.values())) and len(pools) == 3 * len(groups), "table size"
    )
    require(len(pairs) == 3 * len(MODELS) * len(FORMS), "pair table size")
    for g, boards in groups.items():
        for b in boards:
            actual = cell(g, boards, b)
            require(actual == cells[g + (b,)], (g, b, actual, cells[g + (b,)]))
        for ci, label in enumerate(CONDS):
            actual = pooled(g, boards, ci)
            require(actual == pools[g + (label,)], (g, label, actual, pools[g + (label,)]))
    for m, f, label in itertools.product(MODELS, FORMS, CONDS):
        actual = paired(groups, m, f, CONDS.index(label))
        actual.update(
            set=SILENT,
            reference_set=CORPUS,
            formation="team_silent",
            contrast="team_silent-" + f,
            paper_label="silent_minus_" + f,
        )
        require(actual == pairs[m, f, label], (m, f, label, actual, pairs[m, f, label]))
    for name, value in ref["anchors"].items():
        require(abs(pools[tuple(name.split(" | "))]["joint_pct"] - value) <= 0.050000001, name)
    for name, targets in ref["paired_anchors"].items():
        row = pairs[tuple(name.split(" | "))]
        for field, target in zip(
            ("silent_pct", "reference_pct", "diff_pp", "lo", "hi"), targets, strict=True
        ):
            require(abs(row[field] - target) <= 0.050000001, (name, field))
    return cells, pools


def replay(groups, cells, pools, witness):
    key, initial, proposed, control, delta, new_met = witness
    model, form, board = key
    group = (CORPUS, model, form, "none")
    boards = groups[group].copy()
    old = boards[board]
    other_form = FORMS[1 - FORMS.index(form)]
    other = groups[CORPUS, model, other_form, "none"][board]
    epochs = list(range(1, 21))
    require(all([r.epoch for r in rows] == epochs for rows in (old, other)), key)
    require(len({r.n for r in old + other}) == 1, key)
    require(len(delta) == len(new_met) == 10 and any(delta) and sum(delta) == 0, key)
    require(all(type(dx) is int and abs(dx) <= 1 for dx in delta), key)
    require(all(type(v) is int for v in [*new_met, initial, proposed, control]), key)
    alt = old[:10] + tuple(
        r._replace(joint=r.joint + dx, met=met)
        for r, dx, met in zip(old[10:], delta, new_met, strict=True)
    )
    for r in alt:
        check_counts(r)
    require(counts(old) == counts(alt), key)
    require(sum(r.joint**2 for r in old) == sum(r.joint**2 for r in alt), (key, "second moment"))
    require(sorted(r.joint for r in old) != sorted(r.joint for r in alt), (key, "permutation"))
    require(all(r.epoch > 10 for r, s in zip(old, alt) if r != s), key)
    require(
        [sum(2 * r.joint < r.n for r in rows) for rows in (old, alt, other)]
        == [initial, proposed, control],
        (key, "half-miss metadata"),
    )

    if model in MODELS[:2]:
        require(groups[MIT, model, form, "none"][board] == alt[:10], key)
    require(max(r.epoch for r in groups[SILENT, model, "team_silent", "none"][board]) <= 5, key)
    boards[board] = alt
    problems = []

    def compare(label, actual, expected):
        require(actual.keys() == expected.keys(), label)
        for field in actual:
            if actual[field] != expected[field]:
                problems.append([label, field, actual[field], expected[field]])

    compare(board, cell(group, boards, board), cells[group + (board,)])
    for ci in (condition_of(board), 2):
        label = CONDS[ci]
        compare(label, pooled(group, boards, ci), pools[group + (label,)])
    return problems, old, alt, other


def effect(a, b, c):
    if a == b:
        return "unchanged"
    if a == c:
        return "break_tie"
    if b == c:
        return "create_tie"
    return "strict_reversal" if (a - c) * (b - c) < 0 else "same_order"


def summarize(rows, half):
    buckets = defaultdict(list)
    for index, key, old, alt, other in rows:
        n = old[0].n
        for cutoff in [(n + 1) // 2] if half else range(1, n + 1):
            a, b, c = (sum(r.joint < cutoff for r in data) for data in (old, alt, other))
            label = effect(a, b, c)
            if label != "unchanged":
                entry = (index, key, cutoff, n, a, b, c)
                buckets[label].append(entry)
                buckets["changed"].append(entry)

    def per_bucket(entries):
        keys = set(x[1] for x in entries)
        return dict(
            witness_cutoffs=len(entries),
            witnesses=len(set(x[0] for x in entries)),
            triples=len(keys),
            model_scenario_pairs=len({(m, s) for m, _, s in keys}),
            scenario_names=len({k[2] for k in keys}),
            triple_cutoffs=len({(k, f) for _, k, f, *_ in entries}),
            model_scenario_cutoffs=len({(k[0], k[2], f) for _, k, f, *_ in entries}),
        )

    categories = ["changed", "same_order", "create_tie", "break_tie", "strict_reversal"]
    report = {label: per_bucket(buckets[label]) for label in categories}
    report["order_or_tie_changed"] = per_bucket(
        buckets["break_tie"] + buckets["create_tie"] + buckets["strict_reversal"]
    )
    report["reversal_examples"] = list(dict.fromkeys(x[1:] for x in buckets["strict_reversal"]))
    if half:
        report["changes"] = list(dict.fromkeys(x[1:] for x in buckets["changed"]))
    return report


def main(base=".", witnesses=None):
    ref, groups, sets = read_data(base)
    cells, pools = baseline(ref, groups)
    report = dict(
        python=sys.version.split()[0],
        numpy=np.__version__,
        sha256=HASHES,
        episodes=sets,
        matched={
            section: len(ref[section])
            for section in ("cells", "pooled", "paired", "anchors", "paired_anchors")
        },
    )
    if witnesses is None:
        return report
    path = Path(witnesses)
    values = json.loads(path.read_bytes())
    require(isinstance(values, list) and values, "expected nonempty JSON array")
    accepted, rejected, seen = [], [], set()
    for index, w in enumerate(values, 1):
        failures, old, alt, other = replay(groups, cells, pools, w)
        key = tuple(w[0])
        require((key, alt) not in seen, (index, "duplicate witness"))
        seen.add((key, alt))
        if failures:
            rejected.append(dict(index=index, key=key, differences=failures))
        else:
            accepted.append((index, key, old, alt, other))
    keys = {row[1] for row in accepted}
    report.update(
        witness_sha256=digest(path),
        candidates=len(values),
        rejected=rejected,
        verified=len(accepted),
        verified_triples=len(keys),
        verified_model_scenario_pairs=len({(m, b) for m, _, b in keys}),
        verified_scenario_names=len({k[2] for k in keys}),
        scenarios_recomputed=len(values),
        pools_recomputed=2 * len(values),
        half=summarize(accepted, True),
        all_cutoffs=summarize(accepted, False),
    )

    report["sensitivity"] = {}
    for label, test in {
        "same_met_per_episode": lambda r, s: r.met == s.met,
        "same_gap_per_episode": lambda r, s: r.met - r.joint == s.met - s.joint,
        "met_change_at_most_one": lambda r, s: abs(r.met - s.met) <= 1,
        "joint_feasible_at_original_met": lambda r, s: s.joint <= r.met,
        "gap_can_be_held_fixed": lambda r, s: s.joint + r.met - r.joint <= r.n,
        "flagged_rows_unchanged": lambda r, s: not r.plan_extra or r == s,
    }.items():
        subset = [x for x in accepted if all(test(r, s) for r, s in zip(x[2], x[3]))]
        report["sensitivity"][label] = dict(
            witnesses=len(subset),
            triples=len({x[1] for x in subset}),
            half=summarize(subset, True)["changed"],
            reversals=summarize(subset, False)["strict_reversal"],
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Offline check of the clinic reference tables and optional single-cell alternatives.\n\nEach witness is checked separately against the same frozen baseline. All affected\nbootstrap draws are regenerated. No imports from the benchmark or candidate code.\n"
    )
    parser.add_argument("base", nargs="?", default=".", help="folder containing inputs/clinic")
    parser.add_argument(
        "witnesses", nargs="?", help="optional JSON array of single-cell alternatives"
    )
    parser.add_argument(
        "--witnesses", dest="witness_file", help="optional JSON array when base defaults to cwd"
    )
    args = parser.parse_args()
    if args.witness_file and args.witnesses:
        parser.error("supply witnesses once")
    result = main(args.base, args.witness_file or args.witnesses)
    print(json.dumps(result, indent=2))
    sys.exit(1 if result.get("rejected") else 0)
