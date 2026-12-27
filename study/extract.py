import collections
import json
import re
import tomllib
from pathlib import Path

from . import acquire as a
from .files import digest, put, read, readjs, save, signature, writegz


def defs():
    tasks = []
    inds = []
    for entry in a.obj("task/tree")["tree"]:
        k = entry["path"]
        bits = k.split("/")
        if "individual-dedup" in k and k.endswith("/instruction.md"):
            inds.append(
                dict(
                    tier=bits[3],
                    package=bits[-2],
                    slot=bits[-2][9:],
                    instruction_sha256=digest(a.get("task/" + k)),
                )
            )
        if not k.endswith("/stream.toml"):
            continue
        pkg = tomllib.loads(a.get("task/" + k).decode())
        w = pkg["metadata"]["name"]
        assert pkg["environment"]["cpus"] == 4 and pkg["environment"]["memory_mb"] == 8192
        items = pkg["arrivals"]
        names = {e["task_id"] for e in items}
        assert len(names) == len(items) and w == bits[-2]
        rows = []
        for i, t in enumerate(items):
            key = t["task_id"]
            base = re.sub(r"-(?:[2-9]|[1-9]\d+)$", "", key)
            inst = "task/" + k.removesuffix("stream.toml") + "tasks/" + key + "/instruction.md"
            rows.append(
                dict(
                    tier=bits[3],
                    wid=w,
                    ordinal=i + 1,
                    slot=key,
                    family=base if base in names else key,
                    instruction_sha256=digest(a.get(inst)),
                    release=t["arrive_wall_time"],
                    workload_sha256=digest(a.get("task/" + k)),
                )
            )
        for x in rows:
            x["siblings"] = sum(z["family"] == x["family"] for z in rows) - 1
            tasks.append(x)
    assert len(tasks) == 230 and len(inds) == 58
    return tasks, inds


def memory(b):
    rows = b.splitlines()
    prefix = rows[0].startswith(b"sample\tmemory_current\tmemory_max")
    ix = []
    limits = set()
    cpu = set()
    pairs = []
    bad = 0
    for row in rows[int(prefix) :]:
        try:
            t = row.split(b"\t")
            i, v, m, c, p = map(int, (t[0], t[1], t[2], t[18], t[19]))
            if i < 0 or v < 0:
                raise ValueError()
        except (ValueError, IndexError):
            bad += 1
            continue
        if m > 0:
            limits.add(m)
        if c > 0 and p > 0:
            cpu.add(c / p)
        ix.append(i)
        pairs.append([i, v])
    return dict(
        header=prefix,
        mem_samples=len(ix),
        mem_start=min(ix, default=None),
        mem_stop=max(ix, default=None),
        mem_bad=bad,
        memory_limit=sorted(limits),
        cpu_quota=sorted(cpu),
        mem_complete=bool(prefix and ix and ix == list(range(len(ix))) and not bad),
        mem_max=max((v for i, v in pairs), default=None),
        mem_first=next((i for i, v in pairs if v > 2**33), None),
    ), pairs


def packet(x, paths):
    k = x["path"] + "/"
    d = a.obj(k + "result.json")
    c = d["config"]
    ag = c["agent"]
    env = c["environment"]
    assert x["trial"] == d["trial_name"] == c["trial_name"]
    clock = d["agent_execution"]

    fields = ["name", "import_path", "override_timeout_sec", "max_timeout_sec", "kwargs"]
    shape = {g: ag.get(g) for g in fields}
    shape["resources"] = {k: env.get(k) for k in ("override_cpus", "override_memory_mb")}
    shape["limits"] = {
        k: env["kwargs"].get(k) for k in ("request_timeout", "ttl", "queue_wait_max")
    }
    shape["flags"] = {
        g: v
        for g, v in c.items()
        if g.startswith("aos_") or g.endswith("multiplier") or g == "stream_preamble_version"
    }
    shape["service"] = signature(
        [ag.get("model_name"), ag.get("env"), env.get("kwargs"), env.get("env")]
    )
    shape["task_checksum"] = d["task_checksum"]
    rawscore = a.get(k + "verifier/reward.json")
    reward = json.loads(rawscore)
    assert reward == d["verifier_result"]["rewards"]
    tr = {
        **x,
        "task_name": d["task_name"],
        "checksum": d["task_checksum"],
        "config_id": signature(shape),
        "design_id": signature({k: v for k, v in shape.items() if k != "service"}),
        "request_sec": shape["limits"]["request_timeout"],
        "agent_sec": ag["override_timeout_sec"],
        "burst_flag": c.get("aos_all_ready"),
        "harness_version": ag["kwargs"].get("version"),
        "max_in_flight": ag["kwargs"].get("max_in_flight"),
        "setup_start": d["agent_setup"]["started_at"],
        "trial_end": d["finished_at"],
        "start": clock["started_at"],
        "end": clock["finished_at"],
        "exception": (d.get("exception_info") or {}).get("exception_type"),
        "trajectory_listed": k + "agent/trajectory.json" in paths,
        "raw_json": rawscore.decode(),
        "score_sha256": digest(rawscore),
        "result_agrees": True,
        "missing_child": [j for j in reward if k + "verifier/" + j + "/reward.txt" not in paths],
        "ctrf": [j for j in reward if paths.get(k + "verifier/" + j + "/ctrf.json", 0) > 0],
    }
    pairs = []
    if x["setting"] == "stream":
        meta, pairs = memory(a.get(k + "agent/.harbor-cgroup-resources.tsv"))
        tr.update(meta)
        tr["tasks"] = [
            {
                q: z.get(q)
                for q in ["task_id", "at_sec", "ready_at", "claimed_at", "completed_at", "status"]
            }
            for z in a.obj(k + "dispatcher/tasks.json")["tasks"]
        ]
        tr["events"] = [
            {q: z[q] for q in ["event", "ts", "task_id", "at_sec", "status"] if q in z}
            for z in map(json.loads, a.get(k + "dispatcher/events.jsonl").splitlines())
        ]
    return tr, pairs


def proof(tr, paths):
    base = tr["path"] + "/verifier/"
    for slot, reward in json.loads(tr["raw_json"]).items():
        if reward != 0:
            continue
        k = base + slot + "/stdout.txt"
        if k not in paths and tr["setting"] == "individual":
            k = base + "test-stdout.txt"
        logkey = "tail8192/" + k if paths.get(k, 0) > 128000 else k
        raw = a.get(logkey).decode("utf8", "replace") if a.raw(logkey).exists() else None

        hits = bool(
            raw
            and re.search(r"\b\d+\s+(?:passed|failed|errors?|skipped|xfailed|xpassed)\b", raw, re.I)
        )
        missing = bool(
            raw
            and re.search(
                r'pytest: (?:command )?not found|No module named [\x27"]?pytest|No such file or directory: .{0,60}pytest',
                raw,
                re.I,
            )
        )
        startup_failure = bool(
            raw and "pytest_cmdline_parse" in raw and "Could not deserialize ATN" in raw
        )
        custom = bool(
            raw
            and re.search(
                r'(?i)(?:^|\n)\s*(?:FAIL[: ]|FAIL$|missing\s*:)|"overall_score"\s*:|(?:wrong answer|tests? failed|tests? passed)',
                raw,
                re.M,
            )
        )
        orphan = (
            tr["setting"] == "stream"
            and slot in tr["missing_child"]
            and not hits
            and slot not in tr["ctrf"]
        )
        interrupted = bool(raw and re.search(r"\bKilled\s*$", raw, re.M))
        breakdown = None
        if tr["setting"] == "stream" and slot in tr["missing_child"]:
            breakdown = a.obj(base + "reward_breakdown.json")["tasks"][slot]["score"]
        yield dict(
            trial=tr["trial"],
            slot=slot,
            setting=tr["setting"],
            stdout_size=paths.get(k),
            read=raw is not None,
            origin=k[len(base) :],
            pytest_result=hits,
            pytest_missing=missing,
            ctrf=slot in tr["ctrf"],
            child_missing=slot in tr["missing_child"],
            tail_only=k != logkey,
            interrupted=interrupted,
            startup_failure=startup_failure,
            custom_result=custom,
            breakdown=breakdown,
            unresolved_child=orphan,
            no_test_evidence=(missing or orphan or startup_failure)
            and not hits
            and slot not in tr["ctrf"],
        )


def extract(partial=False):
    a.init()
    paths = a.load_paths()
    tasks, ind = defs()
    Path("inputs").mkdir(exist_ok=True)
    put("inputs/tasks.csv", tasks)
    put("inputs/individual.csv", ind)
    data = []
    memorylog = []
    checks = []
    for x in a.manifest():
        if partial and not all(
            a.raw(x["path"] + "/" + f).exists()
            for f in ["result.json", "verifier/reward.json"]
            + (
                [
                    "dispatcher/tasks.json",
                    "dispatcher/events.jsonl",
                    "agent/.harbor-cgroup-resources.tsv",
                ]
                if x["setting"] == "stream"
                else []
            )
        ):
            continue
        tr, pairs = packet(x, paths)
        data.append(tr)
        if pairs:
            memorylog.append([tr["trial"], pairs])
        checks.extend(proof(tr, paths))
    assert len({t["trial"] for t in data}) == len(data)
    print(
        "extracted",
        len(data),
        len(memorylog),
        len(checks),
        sum(r["read"] for r in checks),
        flush=True,
    )
    writegz("inputs/records.jsonl.gz", data)
    writegz("inputs/memory.jsonl.gz", memorylog)
    put("inputs/zero_screen.csv", checks)
    Path("inputs/manifest.jsonl").write_bytes(a.get("manifest.jsonl"))
    Path("inputs/NOTICE.txt").write_bytes(a.get("code/LICENSE"))
    print(
        "exclusions to inspect",
        collections.Counter(r["slot"] for r in checks if r["no_test_evidence"]),
    )
    print(
        "memory",
        collections.Counter(
            (
                d["mem_complete"],
                bool(d["mem_first"]),
                tuple(d["memory_limit"]),
                tuple(d["cpu_quota"]),
            )
            for d in data
            if d["setting"] == "stream"
        ),
    )
    if not partial:
        assert len(data) == 1774
        prov = [
            dict(
                file=k,
                url=r["url"],
                length=r["bytes"],
                sha256=r["sha256"],
                byte_range="last 8192 bytes" if k.startswith("tail8192/") else "full",
                license="MIT repository / upstream instructions retain source licenses"
                if k.startswith("task/")
                else "MIT",
            )
            for k, r in sorted(a.state.items())
        ]
        put("inputs/source_files.csv", prov)
        persist_manifest()


def persist_manifest():
    src = read("inputs/source_files.csv")
    ref = dict(
        trajectories=a.H,
        framework=a.G,
        task_repository=a.T,
        arxiv="2610.33178v2",
        website="d9e71fa40af05e327c61a0920dae9d4a5482e10b",
    )
    save(
        "data_manifest.json",
        dict(
            revisions=ref,
            checked_utc="2026-12-26",
            trials=1774,
            stream=414,
            individual=1360,
            license="MIT per dataset card. Framework MIT. Task contents retain upstream terms. See AOS-Bench-Task/SOURCES.md. No prompts redistributed.",
            source_files="inputs/source_files.csv",
            n_success=len(src),
            selected_bytes=sum(int(x["length"]) for x in src),
            offline={
                f.name: {"length": f.stat().st_size, "sha256": digest(f.read_bytes())}
                for f in sorted(Path("inputs").iterdir())
                if f.is_file()
            },
        ),
    )


def verify_inputs():
    man = readjs("data_manifest.json")
    for name, expected in man["offline"].items():
        blob = (Path("inputs") / name).read_bytes()
        if len(blob) != expected["length"] or digest(blob) != expected["sha256"]:
            raise ValueError("offline digest mismatch " + name)
    print("Verified offline subset", man["revisions"]["trajectories"])
