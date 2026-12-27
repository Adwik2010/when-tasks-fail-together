import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import test_published as p


def unrounded(rates, multiplier=1):
    return tuple(multiplier * float(x) for x in p.np.percentile(rates, [2.5, 97.5]))


def endpoints(group, boards, board, rows):
    current = dict(boards)
    current[board] = rows
    with patch.object(p, "bounds", unrounded):
        blocks = [p.cell(group, current, board)]
        blocks.extend(p.pooled(group, current, ci) for ci in (p.condition_of(board), 2))
    return [block[k] for block in blocks for k in ("lo", "hi")]


def main(base, path):
    ref, groups, _ = p.read_data(base)
    cells, pools = p.baseline(ref, groups)
    alternatives = json.loads(Path(path).read_bytes())
    cache = {}
    fixed_gap = []
    changes = []
    for index, w in enumerate(alternatives, 1):
        key, a, b, c, delta, _ = w
        model, form, board = key
        group = p.CORPUS, model, form, "none"
        boards = groups[group]
        errors, original, alt, other = p.replay(groups, cells, pools, w)
        p.require(not errors, (index, errors))
        if tuple(key) not in cache:
            cache[tuple(key)] = endpoints(group, boards, board, original)
        baseline = cache[tuple(key)]
        changed = endpoints(group, boards, board, alt)
        changes.append([abs(x - y) for x, y in zip(baseline, changed, strict=True)])
        new_met = [r.met + dx for r, dx in zip(original[10:], delta, strict=True)]
        if all(y <= r.n for r, y in zip(original[10:], new_met)):
            revised = [key, a, b, c, delta, new_met]
            errors, _, fixed, _ = p.replay(groups, cells, pools, revised)
            p.require(not errors, (index, errors))
            p.require(
                all(r.met - r.joint == s.met - s.joint for r, s in zip(original, fixed)), index
            )
            fixed_gap.append((index, tuple(key), original, fixed, other))
    raw = p.np.array(changes)
    return dict(
        witness_sha256=p.digest(Path(path)),
        alternatives=len(alternatives),
        raw_cell_endpoints_identical=int((raw[:, :2].max(axis=1) == 0).sum()),
        all_raw_endpoints_within_1e_minus_9_pp=int((raw.max(axis=1) <= 1e-9).sum()),
        min_largest_change_pp=float(raw.max(axis=1).min()),
        max_largest_change_pp=float(raw.max(axis=1).max()),
        fixed_gap_replayed=len(fixed_gap),
        fixed_gap_half=p.summarize(fixed_gap, True),
        fixed_gap_all_cutoffs=p.summarize(fixed_gap, False),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Optional sensitivity checks for the supplied final alternatives."
    )
    parser.add_argument("base")
    parser.add_argument("witnesses")
    args = parser.parse_args()
    print(json.dumps(main(args.base, args.witnesses), indent=2))
