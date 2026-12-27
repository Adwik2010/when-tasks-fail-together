import collections
import hashlib
import json
import os
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests

H = "cc35ed6f5e637c165568e5ecdffae2c8458f047d"
G = "d82c1d44c903b895b45b9f96a1358664f453c69a"
T = "4ca28c04172c51018f59dc220f7826a251f5071e"
D = "AOS-Bench/AOS-Bench-Trajectories-v2"
base = "https://huggingface.co/datasets/" + D + "/resolve/" + H + "/"
api = "https://huggingface.co/api/datasets/" + D + "/tree/" + H + "/"
gh = "https://raw.githubusercontent.com/AOS-Bench/AOS-Bench"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def rawdir():
    return Path(os.environ.get("AOS_CACHE", "../../work/raw")).resolve()


def raw(key):
    return rawdir() / sha(key.encode())[:26]


def get(key):
    return raw(key).read_bytes()


def obj(key):
    return json.loads(get(key))


def manifest():
    return list(map(json.loads, get("manifest.jsonl").splitlines()))


guard = threading.Lock()
local = threading.local()


def logrec(r):
    with guard, (rawdir() / "log.jsonl").open("a", encoding="utf8") as f:
        print(json.dumps(r), file=f)


def init():
    global state, received
    rawdir().mkdir(exist_ok=True, parents=True)
    a = rawdir() / "log.jsonl"
    log = list(map(json.loads, a.read_text().splitlines())) if a.exists() else []
    state = {r["file"]: r for r in log if r["status"] == 200}
    received = sum(x["bytes"] for x in log)


def grab(spec):
    global received
    key, url, limit, *etc = spec
    dest = raw(key)
    if dest.exists() and key in state:
        if sha(dest.read_bytes()) != state[key]["sha256"]:
            raise ValueError(key)
        return state[key]
    if not hasattr(local, "http"):
        local.http = requests.Session()
    for i in range(6):
        r = dict(file=key, url=url, bytes=0, sha256="", status=0, link="")
        try:
            with guard:
                if received + limit > 800_000_000:
                    raise ArithmeticError("download budget")
            with local.http.get(url, timeout=(8, 35), stream=True) as resp:
                r["status"] = resp.status_code
                if int(resp.headers.get("content-length", 0)) > limit:
                    raise ValueError("length cap")
                data = resp.raw.read(limit + 1, decode_content=True)
                n = len(data)
                with guard:
                    received += n
                r["bytes"] = n
                if n > limit:
                    raise ValueError("body cap")
                resp.raise_for_status()
                if etc and int(etc[0]) != n:
                    raise ValueError(f"expected {etc[0]}, got {n}")
                if url.startswith(base) and resp.headers.get("x-repo-commit", H) != H:
                    raise ValueError("revision")
                link = resp.links.get("next", {}).get("url", "")
                if link and not link.startswith(api):
                    raise ValueError("pagination")
                r.update(sha256=sha(data), link=link)
                dest.write_bytes(data)
                dest.chmod(stat.S_IREAD)
                logrec(r)
                state[key] = r
                return r
        except (requests.RequestException, ValueError, TimeoutError) as e:
            if r["status"] == 200:
                r["status"] = -1
            r["error"] = str(e)[:100]
            logrec(r)
            if r["status"] == 404:
                break
            if r["status"] == 429:
                retry = resp.headers.get("Retry-After", "")
                seconds = int(retry) + 5 if retry.isdigit() else 310
                print("Server throttle. Pausing", seconds, "s", flush=True)
                time.sleep(seconds)
                continue
            time.sleep(1 + 3 * i)
    print("missing", key, r["status"], r["error"][:80], flush=True)
    return r


def many(specs):
    specs = list({s[0]: s for s in specs}.values())
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, r in enumerate(pool.map(grab, specs)):
            if i % 400 == 399:
                print(i + 1, "/", len(specs), received, flush=True)
    print("stage", len(specs), "cumulative bytes", received, flush=True)


def listing(job):
    link = api + job + "?recursive=true"
    i = 0
    rows = {}
    while link:
        k = f"listing/{job}/{i}"
        res = grab((k, link, 4_000_000))
        if res["status"] != 200:
            raise ValueError(k)
        for a in obj(k):
            if a["type"] == "file" and a["path"].startswith(job + "/"):
                rows[a["path"]] = a["size"]
        link = res["link"]
        i += 1
        if i > 100:
            raise ValueError("pages")
    return rows


def load_paths():
    paths = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for rows in pool.map(
            listing, sorted(set(x["setting"] + "/" + x["job"] for x in manifest()))
        ):
            paths.update(rows)
    return paths


def code():
    for suffix, rev, k in [("", G, "code"), ("-Task", T, "task")]:
        u = (
            "https://api.github.com/repos/AOS-Bench/AOS-Bench"
            + suffix
            + "/git/trees/"
            + rev
            + "?recursive=1"
        )
        grab((k + "/tree", u, 4_000_000))
        assert obj(k + "/tree")["sha"] == rev and not obj(k + "/tree")["truncated"]
        specs = []
        for a in obj(k + "/tree")["tree"]:
            name = a["path"]
            if (
                name
                in [
                    "LICENSE",
                    "README.md",
                    ".gitmodules",
                    "SOURCES.md",
                    "scripts/data/audit_v1_0_trajectories.py",
                    "docs/framework/resource_monitor.md",
                    "docs/framework/verification.md",
                    "docs/tasks/task_design.md",
                    "aos_bench/monitor/resources.py",
                ]
                or (
                    k == "code"
                    and name.startswith(("aos_bench/traj_analysis/", "aos_bench/verifier/"))
                    and name.endswith(".py")
                    and "/tests/" not in name
                )
                or (
                    k == "task"
                    and name.endswith(("/stream.toml", "/instruction.md"))
                    and "/valid-0917" in name
                )
            ):
                specs.append(
                    (
                        k + "/" + name,
                        gh + suffix + "/" + rev + "/" + quote(name),
                        1_000_000,
                        a["size"],
                    )
                )
        many(specs)


def fetch():
    init()
    many([(k, base + k, 1_000_000) for k in ["manifest.jsonl", "README.md"]])
    assert (
        sha(get("manifest.jsonl"))
        == "ca5106b862f4643792fea04c748cdb027818313a7774a106c4e9ba00116d7d86"
    )
    code()
    paths = load_paths()
    suff = collections.defaultdict(set)
    specs = []
    for key, size in paths.items():
        bits = key.split("/")
        root = "/".join(bits[:3])
        f = "/".join(bits[3:])
        if f in ["result.json", "verifier/reward.json"] or (
            bits[0] == "stream"
            and f
            in [
                "agent/.harbor-cgroup-resources.tsv",
                "dispatcher/events.jsonl",
                "dispatcher/tasks.json",
            ]
        ):
            specs.append((key, base + quote(key), 3_000_000, size))
            suff[root].add(f)
    print(
        "listed",
        len(paths),
        "files",
        collections.Counter(tuple(sorted(v)) for v in suff.values()),
        "retrieval plan",
        len(specs),
        sum(x[-1] for x in specs),
        flush=True,
    )
    specs.sort(
        key=lambda x: (
            0
            if x[0].startswith("stream/") and "stream-medium" in x[0]
            else 1
            if x[0].startswith("stream/")
            else 2,
            x[0],
        )
    )
    many(specs)
    print(
        "missing",
        sum(len(suff[x["path"]]) != (2 if x["setting"] == "individual" else 5) for x in manifest()),
    )


if __name__ == "__main__":
    fetch()
