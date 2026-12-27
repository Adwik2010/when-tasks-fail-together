import itertools
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

from .files import digest, put, read, readgz


def epoch(z):
    return datetime.fromisoformat(z).timestamp()


def group(rows, *keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def frac(a, b):
    return a / b if b else None


def yes(x):
    return x is not None


def census(cfg):
    D = readgz("inputs/records.jsonl.gz")
    manifest = list(map(json.loads, Path("inputs/manifest.jsonl").read_bytes().splitlines()))
    assert len(set(r["path"] for r in manifest)) == len(manifest) == len(D) == 1774
    assert all(all(r[k] == v for k, v in x.items()) for r, x in zip(D, manifest))
    assert Counter(x["setting"] for x in D) == dict(stream=414, individual=1360)
    tasks = read("inputs/tasks.csv")
    al = group(tasks, "wid")
    for t in tasks:
        t["excluded"] = t["slot"] in cfg["excluded"]
    assert Counter(t["tier"] for t in tasks if not t["excluded"]) == {
        "medium": 87,
        "heavy": 79,
        "heavy-plus": 27,
    }
    telemetry = dict(readgz("inputs/memory.jsonl.gz"))
    files = {x["file"]: x for x in read("inputs/source_files.csv")}
    health = []
    for x in D:
        k = x["trial"]
        rewards = json.loads(x["raw_json"])
        assert (
            digest(x["raw_json"].encode())
            == x["score_sha256"]
            == files[x["path"] + "/verifier/reward.json"]["sha256"]
        )
        assert x["result_agrees"]
        if x["setting"] == "stream":
            w = x["task_name"]
            tr = al[w,]
            assert w == k.split("__")[0] and all(t["tier"] == x["tier"] for t in tr)
            assert [t["slot"] for t in tr] == [d["task_id"] for d in x["tasks"]] == list(rewards)
            assert all(
                (float(t["release"]) if x["policy"] != "burst" else 0) == d["at_sec"]
                for t, d in zip(tr, x["tasks"])
            )
            assert x["burst_flag"] == (x["policy"] == "burst")
            assert (x["request_sec"], x["agent_sec"]) == (
                (36000, 43200)
                if x["policy"] == "serial-10h"
                else {
                    "medium": (9000, 28800),
                    "heavy": (14400, 43200),
                    "heavy-plus": (21600, 57600),
                }[x["tier"]]
            )
            assert x["memory_limit"] == [2**33] and x["cpu_quota"] == [4.0]
            assert x["max_in_flight"] == {"serial": 1, "serial-10h": 1, "fixed-k2": 2}.get(
                x["policy"]
            )
            mm = telemetry[k]
            assert x["mem_first"] == next((j for j, v in mm if v > 2**33), None)
            assert x["mem_complete"] == (
                x["header"] and x["mem_bad"] == 0 and [i for i, v in mm] == list(range(len(mm)))
            )
        else:
            assert len(rewards) == 1
        health.append(
            {
                key: x.get(key)
                for key in [
                    "trial",
                    "setting",
                    "job",
                    "trajectory_listed",
                    "result_agrees",
                    "exception",
                    "mem_complete",
                    "mem_bad",
                    "header",
                    "mem_start",
                    "mem_stop",
                    "mem_samples",
                    "missing_child",
                ]
            }
            | dict(
                reward_map=len(rewards), transcript_steps_and_error_screen="release attested only"
            )
        )
    put("audit/health.csv", health)
    put("audit/slot_catalog.csv", tasks)
    overlap = []
    for i, j in itertools.combinations(sorted(al), 2):
        a, b = al[i], al[j]

        def ids(t):
            return {(u["slot"], u["instruction_sha256"]) for u in t if not u["excluded"]}

        shared = ids(a) & ids(b)
        overlap.append(
            dict(
                left=i[0],
                right=j[0],
                n_shared=len(shared),
                shared="|".join(sorted(k for k, h in shared)),
                shared_families=len(
                    {z["family"] for z in a if not z["excluded"]}
                    & {z["family"] for z in b if not z["excluded"]}
                ),
            )
        )
    put("audit/overlap.csv", overlap)
    return D, al


def reason(s, cfg):
    if s not in cfg["excluded"]:
        return ""
    if s == cfg["excluded"][-1]:
        return "C1_broken_judge"
    if s == cfg["excluded"][-2]:
        return "C1_R1_and_R3"
    return "C1_R3"


def individual(D, cat, cfg, invalid):
    pkg = {x["package"]: x["instruction_sha256"] for x in read("inputs/individual.csv")}
    keyed = defaultdict(set)
    families = {}
    for entries in cat.values():
        for t in entries:
            keyed[t["slot"]].add(t["instruction_sha256"])
            families[t["slot"]] = t["family"]
    records = []
    for x in D:
        if x["setting"] != "individual":
            continue
        ((s, v),) = json.loads(x["raw_json"]).items()
        package = x["task_name"]
        h = pkg.get(package, "")
        assert re.sub("-v[12]$", "", package[9:]) == s or package[9:] == s
        assert not h or h in keyed[s]
        status = reason(s, cfg)
        if (x["trial"], s) in invalid:
            status = status or "verifier_unresolved"
        if v is None:
            status = status or "missing_verifier"
        records.append(
            dict(
                setting="individual",
                system=x["system"],
                arm=x["arm"],
                tier=x["tier"],
                policy=x["policy"],
                workload_id=package[:8],
                trial_id=x["trial"],
                workload_task_instance_id=s,
                logical_task_id=s,
                instruction_sha256=h,
                family=families.get(s, s),
                package=package,
                job=x["job"],
                config_id=x["config_id"],
                checksum=x["checksum"],
                eligible=int(not status),
                exclusion=status,
                raw=v,
                official_reward=v if not status else None,
                full=int(v == 1) if not status else None,
                start=x["start"],
                exception=x["exception"],
                repair="refix" in x["job"],
                record_status="valid" if not status else status,
                match="hash" if h else "ID_only" if len(keyed[s]) == 1 else "unmatched",
            )
        )
    freq = {}
    base = []
    for u in records:
        u["isolate_block"] = u["job"] if u["repair"] else "base"
    for (arm, slot, h, package, repair, blk), items in group(
        records,
        "arm",
        "logical_task_id",
        "instruction_sha256",
        "package",
        "repair",
        "isolate_block",
    ).items():
        choices = sorted(
            (u for u in items if u["eligible"]),
            key=lambda z: ("redo" in z["job"], z["start"], z["trial_id"]),
        )[:3]
        for u in items:
            u["chosen"] = int(u in choices)
        if not choices:
            continue

        compatible = [
            z
            for z in choices
            if (z["config_id"], z["checksum"]) == (choices[0]["config_id"], choices[0]["checksum"])
        ]
        a = dict(
            arm=arm,
            slot=slot,
            package=package,
            hash=h,
            match=choices[0]["match"],
            repair=repair,
            block=blk,
            available=len(items),
            config_count=len({x["config_id"] for x in choices}),
            checksum_count=len({x["checksum"] for x in choices}),
            fixed_triplet=len(compatible) == len(choices) == 3,
            first_p=mean(z["full"] for z in compatible),
            first_used=len(compatible),
            first_trials="|".join(z["trial_id"] for z in compatible),
            used=len(choices),
            mean=mean(z["raw"] for z in choices),
            p=mean(z["full"] for z in choices),
            trials="|".join(z["trial_id"] for z in choices),
        )
        base.append(a)
        if not repair and a["match"] != "unmatched":
            key = arm, slot, h or next(iter(keyed[slot]))
            assert key not in freq, key
            freq[key] = a
    put("tables/isolated_margins.csv", base)
    return records, freq


def process(cfg):
    D, cat = census(cfg)
    zero = read("inputs/zero_screen.csv")
    invalid = {(t["trial"], t["slot"]) for t in zero if t["no_test_evidence"] == "True"}
    ind, freq = individual(D, cat, cfg, invalid)
    trials = []
    rows = []
    examples = {}
    grid = defaultdict(list)
    for x in D:
        if x["setting"] != "stream":
            continue
        arm = x["arm"]
        w = x["task_name"]
        p = x["policy"]
        tid = x["trial"]
        tier = x["tier"]
        repaired = "refix-pretrain" in x["job"]
        ident = dict(
            system=x["system"],
            arm=arm,
            tier=tier,
            policy=p,
            workload_id=w,
            trial_id=tid,
            job=x["job"],
            repair=repaired,
        )
        ev = x["events"]
        start = epoch(x["start"])
        end = epoch(x["end"])
        elapsed = end - start
        assert ev[0]["event"] == "pool_start"
        origin = ev[0]["ts"]
        rel = start - origin
        limit = min(end, start + x["request_sec"]) - origin
        half = start + x["request_sec"] / 2 - origin
        post = [u for u in ev if u["ts"] > end]
        f = x["mem_first"]
        over = f is not None
        nominal = 5 * f if over else None
        stretched = elapsed * f / x["mem_stop"] if over else None

        setup = epoch(x["setup_start"])
        whole = (
            setup + (epoch(x["trial_end"]) - setup) * f / x["mem_stop"] - start if over else None
        )
        if whole is not None and whole > elapsed:
            whole = None
        a = dict(
            **ident,
            setting="stream",
            checksum=x["checksum"],
            config_id=x["config_id"],
            design_id=x["design_id"],
            harness_version=x["harness_version"],
            limit_s=x["request_sec"],
            agent_cap=x["agent_sec"],
            start=x["start"],
            end=x["end"],
            elapsed=elapsed,
            pool_to_start=rel,
            mem_first_sample=f,
            overrun=int(over),
            mem_complete=x["mem_complete"],
            peak_current_bytes=x["mem_max"],
            nominal_cut=nominal,
            scaled_cut=stretched,
            diagnostic_cut=whole,
            post_events=len(post),
            post_seconds=max([t["ts"] - end for t in post], default=0.0),
            exception=x["exception"],
        )
        items = []
        rew = json.loads(x["raw_json"])
        by = group([e for e in ev if "task_id" in e], "task_id")
        for d, t in zip(x["tasks"], cat[w,]):
            s = d["task_id"]
            v = rew.get(s)
            status = reason(s, cfg)
            if (tid, s) in invalid:
                status = status or "verifier_unresolved"
            if v is None or not 0 <= v <= 1:
                status = status or "missing_or_invalid_verifier"
            events = by[s,]
            ready = next((z["at_sec"] for z in events if z["event"] == "ready"), None)
            claim = next((z["at_sec"] for z in events if z["event"] == "claimed"), None)
            done = next(
                (
                    z["at_sec"]
                    for z in events
                    if z["event"] == "update" and z.get("status") == "completed"
                ),
                None,
            )

            def within(u, cut):
                return int(yes(u) and u <= cut)

            terminal = d["completed_at"]
            rr = within(ready, limit)
            ch = within(claim, limit)
            dn = within(done, limit)
            state = (
                "unreleased"
                if not rr
                else "never_claimed"
                if not ch
                else "reported_done"
                if dn
                else "reported_failed"
                if d["status"] == "failed" and within(terminal, limit)
                else "claimed_unfinished"
            )

            def cut(c, missing=False):
                if status and status != "verifier_unresolved":
                    return None
                if c is not None and (
                    (yes(terminal) and terminal - rel > c) or (terminal is None and missing)
                ):
                    return 0.0
                return v

            iso = freq.get((arm, s, t["instruction_sha256"]), {})
            rec = dict(
                **ident,
                setting="stream",
                workload_task_instance_id=s,
                ordinal=int(t["ordinal"]),
                logical_task_id=s,
                family=t["family"],
                siblings=int(t["siblings"]),
                instruction_sha256=t["instruction_sha256"],
                planned_release=d["at_sec"],
                ready_s=ready,
                claim_s=claim,
                done_s=done,
                terminal_s=terminal,
                dispatcher_status=d["status"],
                by_limit_state=state,
                released=rr,
                claimed=ch,
                done=dn,
                released_half=within(ready, half),
                claimed_half=within(claim, half),
                final_claimed=int(yes(claim)),
                claim_disagreement=int(yes(claim) != yes(d["claimed_at"])),
                raw=v,
                eligible=int(not status),
                exclusion=status,
                record_status=status
                or ("timeout_scored" if x["exception"] == "AgentTimeoutError" else "verified"),
                missing_child=int(s in x["missing_child"]),
                ctrf=int(s in x["ctrf"]),
                nominal=cut(nominal),
                scaled=cut(stretched),
                conservative=cut(nominal, True),
                scaled_conservative=cut(stretched, True),
                whole=cut(whole),
                whole_conservative=cut(whole, True),
                official_reward=cut(None)
                if not status and not over and x["mem_complete"]
                else None,
                full=int(v == 1) if not status and not over and x["mem_complete"] else None,
                unresolved_r2=int(over or not x["mem_complete"]),
                post_events=len(post),
                exception=x["exception"],
                isolated_p=iso.get("p"),
                isolated_mean=iso.get("mean"),
                isolated_n=iso.get("used", 0),
                isolated_match=iso.get("match", "none"),
                isolated_fixed=iso.get("fixed_triplet", False),
                isolated_first_p=iso.get("first_p"),
                isolated_first_n=iso.get("first_used", 0),
                isolated_configs=iso.get("config_count"),
                isolated_checksums=iso.get("checksum_count"),
                checksum=x["checksum"],
            )
            items.append(rec)
            rows.append(rec)
            for label, cond in [
                ("full_credit", not status and rec["full"] == 1),
                ("unclaimed_zero", not status and state == "never_claimed" and v == 0),
                ("partial", not status and v is not None and 0 < v < 1),
                ("excluded", bool(status) and v == 0),
                ("overrun", not status and over and v and rec["nominal"] == 0),
                ("post_finish", yes(done) and done + origin > end),
                ("done_zero", not status and dn and v == 0),
                ("no_child_file", s in x["missing_child"]),
            ]:
                if cond and label not in examples:
                    examples[label] = dict(
                        example=label, **rec, finish_from_pool=end - origin, nominal_cut=nominal
                    )
        good = [z for z in items if z["eligible"]]
        a["paper_map_n"] = sum(not reason(z["logical_task_id"], cfg) for z in items)
        a.update(
            expected=len(items),
            observed=len(rew),
            eligible=len(good),
            excluded=len(items) - len(good),
            valid_mask=int(all(z["exclusion"] == reason(z["logical_task_id"], cfg) for z in items)),
            released=sum(t["released"] for t in items),
            claims=sum(t["claimed"] for t in items),
            released_half=sum(t["released_half"] for t in items),
            claims_half=sum(t["claimed_half"] for t in items),
            final_claims=sum(t["final_claimed"] for t in items),
            official_mean=mean(t["official_reward"] for t in good)
            if not over and x["mem_complete"]
            else None,
        )
        a["claim_fraction"] = frac(a["claims"], a["released"])
        a["half_fraction"] = frac(a["claims_half"], a["released_half"])
        a["final_claim_fraction"] = frac(a["final_claims"], sum(yes(t["ready_s"]) for t in items))
        for c in [
            "raw",
            "nominal",
            "scaled",
            "conservative",
            "scaled_conservative",
            "whole",
            "whole_conservative",
        ]:
            a[c] = mean(t[c] for t in good)
            a["paper_map_" + c] = mean(t[c] for t in items if not reason(t["logical_task_id"], cfg))
            a[c + "_full"] = mean(int(t[c] == 1) for t in good)
        for label in [
            "unreleased",
            "never_claimed",
            "reported_done",
            "reported_failed",
            "claimed_unfinished",
        ]:
            a[label] = sum(t["by_limit_state"] == label for t in items)
        trials.append(a)
        grid[tier, arm, p, w, repaired].append((a, good))
    assert len(
        {
            (
                r["setting"],
                r["system"],
                r["policy"],
                r["tier"],
                r["workload_id"],
                r["trial_id"],
                r["workload_task_instance_id"],
            )
            for r in rows + ind
        }
    ) == len(rows) + len(ind)
    put("audit/examples.csv", examples.values())
    put("tables/tasks.csv", rows + ind)
    put(
        "tables/trials.csv",
        trials
        + [
            {
                k: x[k]
                for k in (
                    "setting",
                    "system",
                    "arm",
                    "tier",
                    "policy",
                    "workload_id",
                    "trial_id",
                    "job",
                    "config_id",
                    "checksum",
                    "start",
                    "eligible",
                    "exception",
                    "raw",
                )
            }
            | dict(
                expected=1,
                observed=1,
                excluded=1 - x["eligible"],
                official_mean=x["official_reward"],
            )
            for x in ind
        ],
    )
    put("audit/excluded_tasks.csv", [t for t in rows + ind if not t["eligible"]])
    return grid, cat, ind
