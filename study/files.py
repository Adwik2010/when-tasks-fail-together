import csv
import datetime
import gzip
import hashlib
import json
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def signature(x):
    return digest(json.dumps(x, sort_keys=True, separators=(",", ":")).encode())


def jsonstr(x):
    return (
        json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False, default=lambda t: t.item())
        + "\n"
    )


def save(file, x):
    dest = Path(file)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(jsonstr(x).encode())


def put(file, rows, fields=None):
    rows = list(rows)
    path = Path(file)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for x in rows for k in x))
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(file):
    with open(file, encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def readjs(file):
    return json.loads(Path(file).read_bytes())


def readgz(file):
    return [json.loads(l) for l in gzip.decompress(Path(file).read_bytes()).splitlines()]


def writegz(file, rows):
    data = b"".join(
        (json.dumps(x, sort_keys=True, separators=(",", ":")) + "\n").encode() for x in rows
    )
    Path(file).write_bytes(gzip.compress(data, mtime=0))


def seal(cfg):
    from .compute import fixtures

    tests = fixtures(cfg["fixture_seed"])
    save("audit/fixtures.json", tests)
    lock = {
        s: digest(Path(s).read_bytes())
        for s in [
            "LOCK.md",
            "config/locked.json",
            "literature/evidence.md",
            "literature/related.md",
            "literature/methods.md",
            "audit/fixtures.json",
        ]
    }
    f = Path("config/freeze.json")
    if f.exists():
        assert readjs(f)["hashes"] == lock, "freeze mismatch"
    else:
        save(
            f,
            dict(
                utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                hashes=lock,
                combined=signature(lock),
            ),
        )
    print("Lock verified", readjs(f)["combined"])
