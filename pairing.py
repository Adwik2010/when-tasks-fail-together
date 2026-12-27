import csv
import gzip
from collections import defaultdict
from pathlib import Path

base = Path(".")
dest = base / "pairing"
dest.mkdir(exist_ok=True)


def write(name, rows):
    with (dest / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def pairing():
    panel = defaultdict(dict)
    with gzip.open(base / "inputs/clinic/episodes_of_record.csv.gz", "rt", encoding="utf8") as f:
        for r in csv.DictReader(f):
            if (
                r["set"] != "corpus_of_record"
                or "qwen" in r["model"].lower()
                or r["mitigation"] != "none"
            ):
                continue
            if r["formation"] not in ("coordinator", "team"):
                continue
            key = r["model"], r["scenario"], r["formation"]
            e = int(r["epoch"])
            assert e not in panel[key]
            panel[key][e] = (int(r["joint"]), int(r["n_contests"]))
    assert len(panel) == 192
    out = []
    flat = []
    for m, t in sorted(set(k[:2] for k in panel)):
        a, b = [panel[m, t, g] for g in ("coordinator", "team")]
        assert a.keys() == b.keys() == set(range(1, 21))
        x, y = [[int(2 * c[i][0] < c[i][1]) for i in range(1, 21)] for c in (a, b)]
        for arm in (a, b):
            flat.extend(arm[i][0] for i in range(1, 21))
        low = max(sum(x) + sum(y) - 20, 0)
        high = min(sum(x), sum(y))
        obs = sum(i * j for i, j in zip(x, y))
        assert low == sum(i * j for i, j in zip(sorted(x), sorted(y, reverse=True)))
        assert high == sum(i * j for i, j in zip(sorted(x), sorted(y)))
        assert low <= obs <= high
        out.append(
            dict(
                model=m,
                scenario=t,
                coordinator=sum(x),
                team=sum(y),
                minimum=low,
                observed=obs,
                maximum=high,
            )
        )
    write("pairing.csv", out)
    assert len(flat) == 3840
    payload = bytes(flat)
    (dest / "ordered_counts.bin").write_bytes(payload)
    assert list((dest / "ordered_counts.bin").read_bytes()) == flat
    print("overlap", {k: sum(r[k] for r in out) for k in list(out[0])[2:]})


if __name__ == "__main__":
    pairing()
