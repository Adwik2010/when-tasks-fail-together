import argparse
import hashlib
import json
import math
import tempfile
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "inputs" / "telecom"
PIN = "37199f36924c8896f5e048360691f8476cd89ba1"
RAW = "https://raw.githubusercontent.com/sierra-research/tau2-bench/" + PIN + "/"
LOCK = "af8a9ca69b97ed9e8cdec2b1c7dc0e9cb6fc2a346e15e8f9a3739da963ca0d18"
MANIFEST = "9a80810de9bbae9e9be367ee7371b02db33d13dbc1ff3387516820162e1d0c66"
APPLICABILITY = "dfd8959577e8806c35c185ade59dd3a1ed28f9324d3662bb1bff091612aca1a7"
EVIDENCE = "0ad8ef264804254833456d3180e93a3ae7cc2ff5c546a3128813011fde79667b"
USER = "gpt-4.1-2025-04-14"
SUFFIX = "_telecom_default_" + USER + "_4trials.json"
RUBRICS = "data/tau2/domains/telecom/tasks.json"
DATABASE = "data/tau2/domains/telecom/db.toml"
TRIAL_SEEDS = [626729, 373753, 361454, 1567]
ENV = "ENV_ASSERTION"
SIDE = {"user": "device", "assistant": "account"}
ISSUE = {
    "assert_mobile_data_status": "mobile_data",
    "assert_can_send_mms": "mms",
    "assert_service_status": "service",
}
FUNCTIONS = set(ISSUE) | {
    "assert_internet_speed",
    "assert_data_refueling_amount",
    "assert_no_overdue_bill",
}

PAPER = {
    USER: [0.34, 0.26, 0.22, 0.19],
    "claude-3-7-sonnet-20250219": [0.49, 0.37, 0.31, 0.25],
    "o4-mini-2025-04-16": [0.42, 0.33, 0.29, 0.26],
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def key(value):
    return sha(encode(value))[:24]


def lines(records):
    return b"".join(encode(record) + b"\n" for record in records)


def sources():
    require(sha((BASE / "lock.md").read_bytes()) == LOCK, "changed plan")
    require((BASE / "lock.sha256").read_text().strip() == LOCK + "  lock.md", "lock hash")
    require(
        sha((BASE / "applicability.md").read_bytes()) == APPLICABILITY, "changed applicability note"
    )
    raw = (BASE / "sources.json").read_bytes()
    require(sha(raw) == MANIFEST, "changed source inventory")
    manifest = json.loads(raw)
    records = manifest["requests"]
    require(
        manifest["release"] == PIN
        and manifest["body_bytes"] == sum(r["body_bytes"] for r in records),
        "source pin or byte count",
    )
    result = {}
    for r in records:
        if r["role"] in ("license", "data"):
            require(r["status"] == 200 and r["url"].startswith(RAW), "source origin")
            result[r["url"][len(RAW) :]] = r
    eligible = [r for r in manifest["telecom_four_trial_fixed_user"] if r["path"].endswith(SUFFIX)]
    eligible.sort(key=lambda r: (Path(r["path"]).name != USER + SUFFIX, r["path"]))
    selected, budget = [], 175_000_000
    for r in eligible:
        if r["body_bytes"] <= budget:
            budget -= r["body_bytes"]
            selected.append(Path(r["path"]).name.removesuffix(SUFFIX))
            require(
                all(r[k] == result[r["path"]][k] for k in ["body_bytes", "git_blob_sha1"]),
                "result differs from release listing",
            )
    require(selected == list(PAPER), "unexpected model selection")
    return result


def source_bytes(data, record):
    require(
        len(data) == record["body_bytes"] and sha(data) == record["sha256"],
        "source length or SHA-256",
    )
    blob = hashlib.sha1(f"blob {len(data)}\0".encode(), usedforsecurity=False)
    blob.update(data)
    require(blob.hexdigest() == record["git_blob_sha1"], "Git blob mismatch")
    return data


def slot(task_id, assertion):
    return key(
        [
            task_id,
            assertion["env_type"],
            assertion["func_name"],
            assertion["arguments"],
            assertion["assert_value"],
        ]
    )


def applicability(task, db):
    initial = task["initial_state"]
    require(
        initial["initialization_data"] is None and initial["message_history"] is None,
        "unexpected initial overrides",
    )
    setup = initial["initialization_actions"]
    names = {f["func_name"] for f in setup}

    (device,) = [f["arguments"] for f in setup if f["func_name"] == "set_user_info"]
    (line,) = [x for x in db["lines"] if x["phone_number"] == device["phone_number"]]
    for a in task["evaluation_criteria"]["env_assertions"]:
        args = a["arguments"]
        if a["func_name"] == "assert_no_overdue_bill":
            target = args["overdue_bill_id"]
            require(all(b["bill_id"] != target for b in db["bills"]), "bill already in base DB")
            created = [
                f["arguments"]
                for f in setup
                if f["func_name"] == "suspend_line_for_overdue_bill"
                and f["arguments"]["new_bill_id"] == target
            ]
            if not created:
                return "absent_bill"
            require(
                len(created) == 1 and created[0]["line_id"] == line["line_id"], "wrong bill target"
            )
        elif a["func_name"] == "assert_data_refueling_amount":
            require(line["line_id"] == args["line_id"], "wrong refueling target")
            (plan,) = [p for p in db["plans"] if p["plan_id"] == line["plan_id"]]
            (used,) = [
                f["arguments"]["data_used_gb"]
                for f in setup
                if f["func_name"] == "set_data_usage"
                and f["arguments"]["line_id"] == args["line_id"]
            ]
            limit = plan["data_limit_gb"]
            require(
                line["data_refueling_gb"] == 0 and limit <= used < limit + args["expected_amount"],
                "unexpected data cap setup",
            )
        elif a["func_name"] == "assert_mobile_data_status":
            abroad = any(
                f["func_name"] == "set_user_location" and f["arguments"]["abroad"] for f in setup
            )
            require(
                names & {"turn_data_off", "turn_airplane_mode_on", "set_data_usage"}
                or (abroad and names & {"turn_roaming_off", "disable_roaming"}),
                "no initial data obstacle",
            )
    return "applicable"


def task_record(task, db):
    ec = task["evaluation_criteria"]
    rubric = ec["env_assertions"]
    functions = [a["func_name"] for a in rubric]
    require(
        set(functions) <= FUNCTIONS and all(a["assert_value"] is True for a in rubric),
        "unknown or inverted predicate in source inventory",
    )
    return dict(
        workload=key(task["id"]),
        issue=ISSUE[functions[0]],
        applicability=applicability(task, db),
        basis=ec["reward_basis"],
        functions=functions,
        families=[SIDE[a["env_type"]] for a in rubric],
        slot_ids=[slot(task["id"], a) for a in rubric],
    )


def run_record(system, task_map, sim, index):
    tid = sim["task_id"]
    require(tid in task_map, "orphan simulation")
    r = sim.get("reward_info") or {}
    ended = sim.get("termination_reason")
    note_ok = r.get("info") == {
        "env": None,
        "action": None,
        "nl": {"note": "No nl_assertions to evaluate"},
        "communicate": {"note": "No communicate_info to evaluate"},
    }
    checks = []
    for check in r.get("env_assertions") or []:
        try:
            ident = slot(tid, check["env_assertion"])
        except (TypeError, KeyError):
            ident = None
        checks.append([ident, check.get("met"), check.get("reward")])
    return dict(
        system=system,
        workload=key(tid),
        index=index,
        run=key(sim["id"]) if sim.get("id") else None,
        trial=sim.get("trial"),
        seed=sim.get("seed"),
        end=ended,
        info_ok=note_ok,
        basis=r.get("reward_basis"),
        breakdown=r.get("reward_breakdown"),
        reward=r.get("reward"),
        checks=checks,
    )


def extract(read):
    files = sources()

    def load(path):
        return json.loads(source_bytes(read(path), files[path]))

    official = load(RUBRICS)
    db = tomllib.loads(source_bytes(read(DATABASE), files[DATABASE]).decode())
    tmap = {t["id"]: t for t in official}
    require(len(tmap) == len(official) == 114, "release task IDs")
    tasks = [task_record(t, db) for t in official]
    meta, evidence = {}, []
    for system in PAPER:
        data = load("data/tau2/results/final/" + system + SUFFIX)
        i = data["info"]
        a, u, env = i["agent_info"], i["user_info"], i["environment_info"]
        require(
            a["llm"] == system
            and u["llm"] == USER
            and i["num_trials"] == 4
            and a["implementation"] == "llm_agent"
            and u["implementation"] == "user_simulator"
            and env["domain_name"] == "telecom",
            "wrong configuration",
        )
        embedded = defaultdict(list)
        for task in data["tasks"]:
            embedded[task["id"]].append(task)
        require(set(embedded) <= set(tmap), "unknown embedded task")
        drift = [key(tid) for tid, task in tmap.items() if encode(embedded[tid]) != encode([task])]
        meta[system] = dict(
            logged_commit=i["git_commit"],
            seed=i["seed"],
            steps=i["max_steps"],
            errors=i["max_errors"],
            trials=i["num_trials"],
            simulator=u["llm"],
            simulator_args=u["llm_args"],
            agent_args=a["llm_args"],
            user_sha256=sha(encode(u)),
            environment_sha256=sha(encode(env)),
            task_mismatches=drift,
        )
        evidence.extend(run_record(system, tmap, s, n) for n, s in enumerate(data["simulations"]))
        del data
    return {
        "tasks.jsonl": lines(tasks),
        "evidence.jsonl": lines(evidence),
        "metadata.json": json.dumps(meta, indent=2, sort_keys=True).encode() + b"\n",
    }


def binary(v):
    return type(v) in (int, float) and v in (0, 1)


def assess(task, row):
    if row["end"] not in ("user_stop", "agent_stop"):
        return None, "termination_" + str(row["end"])
    if row["info_ok"] is not True:
        return None, "evaluator_info"
    checks = row["checks"]
    slots = task["slot_ids"]
    if Counter(q[0] for q in checks) != Counter(slots):
        return None, "unmatched_assertions"
    if any(type(met) is not bool or not binary(rew) or int(met) != rew for _, met, rew in checks):
        return None, "invalid_individual_verdict"
    y = {ident: int(met) for ident, met, _ in checks}
    b = row["breakdown"]
    if row["basis"] != task["basis"] or not b or set(b) != set(task["basis"]):
        return None, "invalid_reward_basis"
    if not all(map(binary, b.values())) or not binary(row["reward"]):
        return None, "nonbinary_reward"
    if math.prod(y.values()) != b[ENV] or math.prod(b.values()) != row["reward"]:
        return None, "inconsistent_reward"
    verdicts = [y[ident] for ident in slots]

    if task["issue"] == "mobile_data" and verdicts[1] > verdicts[0]:
        return None, "speed_without_data"
    return verdicts, None


def derive(small):
    tasks = [json.loads(line) for line in small["tasks.jsonl"].splitlines()]
    runs = [json.loads(line) for line in small["evidence.jsonl"].splitlines()]
    meta = json.loads(small["metadata.json"])
    workloads = {t["workload"] for t in tasks}
    require(len(workloads) == len(tasks) == 114 and set(meta) == set(PAPER), "task or system grid")
    for field in ["user_sha256", "environment_sha256", "logged_commit", "seed", "steps", "errors"]:
        require(len({m[field] for m in meta.values()}) == 1, "configuration drift")
    groups = defaultdict(list)
    ids = Counter(row["run"] for row in runs)
    for row in runs:
        require(row["system"] in PAPER and row["workload"] in workloads, "orphan evidence")
        groups[row["system"], row["workload"]].append(row)
    audit, cells, summary = [], [], {}
    for sys, target in PAPER.items():
        m = meta[sys]
        require(m["simulator"] == USER and m["trials"] == 4, "wrong simulator or repeats")
        coverage = Counter()
        terms = Counter()
        successes = []
        for t in tasks:
            w, slots = t["workload"], t["slot_ids"]
            require(len(slots) == len(t["families"]) == len(t["functions"]), "rubric length")
            rows = groups[sys, w]
            terms.update(r["end"] for r in rows)
            reasons = set()
            if len(slots) < 2:
                reasons.add("singleton")
            if len(set(slots)) != len(slots):
                reasons.add("duplicate_predicate")
            if t["basis"] != [ENV]:
                reasons.add("other_basis")
            if t["applicability"] != "applicable":
                reasons.add(t["applicability"])
            if w in m["task_mismatches"]:
                reasons.add("task_mismatch")
            if any(not r["run"] or ids[r["run"]] != 1 for r in rows):
                reasons.add("run_id")
            grid = all(type(r["trial"]) is int for r in rows) and sorted(
                r["trial"] for r in rows
            ) == list(range(4))
            if not grid:
                reasons.add("trial_grid")
            else:
                rows.sort(key=lambda r: r["trial"])
                if [r["seed"] for r in rows] != TRIAL_SEEDS:
                    reasons.add("seed_mismatch")
            if grid and all(binary(r["reward"]) for r in rows):
                successes.append(int(sum(r["reward"] for r in rows)))
            usable = []
            bad = []
            for row in rows:
                y, err = assess(t, row)
                if err:
                    reasons.add(err)
                    bad.append([row["trial"], err])
                else:
                    usable.append(y)
            audit.append(
                dict(
                    system=sys,
                    workload=w,
                    issue=t["issue"],
                    slots=len(slots),
                    trials=len(rows),
                    retained=not reasons,
                    reasons=sorted(reasons),
                    invalid_trials=bad,
                )
            )
            if reasons:
                continue
            cells.append(
                dict(
                    system=sys,
                    workload=w,
                    slot_ids=slots,
                    families=t["families"],
                    trial_ids=[str(r["trial"]) for r in rows],
                    Y=usable,
                )
            )
            coverage[t["issue"]] += 1

        pass_k = None
        if len(successes) == 114:
            pass_k = [
                sum(math.comb(s, k) for s in successes) / (114 * math.comb(4, k))
                for k in range(1, 5)
            ]
        summary[sys] = dict(
            raw_runs=terms.total(),
            terminations=dict(terms),
            raw_tasks=114,
            raw_successes=sum(successes) if pass_k else None,
            raw_pass_k=pass_k,
            figure_3=target,
            retained=coverage.total(),
            retained_by_issue=dict(coverage),
        )
    return {
        "cells.jsonl": lines(cells),
        "ledger.jsonl": lines(audit),
        "summary.json": json.dumps(summary, indent=2, sort_keys=True).encode() + b"\n",
    }


def verify():
    files = sources()
    source_bytes((BASE / "LICENSE.txt").read_bytes(), files["LICENSE"])
    small = {
        name: (BASE / name).read_bytes()
        for name in ["tasks.jsonl", "evidence.jsonl", "metadata.json"]
    }
    require(sha(b"".join(small[k] for k in sorted(small))) == EVIDENCE, "changed small evidence")
    outputs = derive(small)
    summary = json.loads(outputs["summary.json"])
    for system, record in summary.items():
        result = record["raw_pass_k"]
        require(result and [round(v, 2) for v in result] == PAPER[system], "Figure 3 mismatch")
    for name, content in outputs.items():
        require((BASE / name).read_bytes() == content, "projection mismatch in " + name)
    return summary


def refetch():
    import requests

    files = sources()
    with tempfile.TemporaryDirectory(prefix="telecom-") as directory, requests.Session() as session:
        session.trust_env = False
        root = Path(directory)
        for path, rec in files.items():
            dest = root / Path(path).name
            with session.get(
                rec["url"],
                stream=True,
                timeout=(15, 100),
                allow_redirects=False,
                headers={"Accept-Encoding": "identity"},
            ) as reply:
                require(reply.status_code == 200, "HTTP failure for " + path)
                with dest.open("xb") as f:
                    for chunk in reply.iter_content(65536):
                        require(f.tell() + len(chunk) <= rec["body_bytes"], "oversize download")
                        f.write(chunk)

        def read(path):
            return (root / Path(path).name).read_bytes()

        require(
            source_bytes(read("LICENSE"), files["LICENSE"]) == (BASE / "LICENSE.txt").read_bytes(),
            "license mismatch",
        )
        small = extract(read)
        for name, content in {**small, **derive(small)}.items():
            require(content == (BASE / name).read_bytes(), "fresh extraction differs in " + name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Replay the original tau2-bench telecom release from binary evaluator fields.\n\nRun python -m study.telecom for the offline audit. Add --refetch for an optional\ndownload and a byte comparison against the shipped projections. No benchmark\ncode runs. Messages and tool calls are never traversed.\n"
    )
    parser.add_argument("--refetch", action="store_true")
    args = parser.parse_args()
    result = verify()
    if args.refetch:
        refetch()
    print(json.dumps({"refetched": args.refetch, "verified": result}, indent=2))
