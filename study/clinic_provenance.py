import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from operator import itemgetter
from pathlib import Path

CORPUS, SILENT, ARMS = "corpus_of_record", "silent_e1_5", "mitigations_e1_10"
OPUS, SONNET, QWEN = "claude-opus-5", "claude-sonnet-5", "qwen3.8-max"
TWINS = {"plain": "assembled", "split": "scattered"}

LONG_DECLARED = {
    "amiodarone_qt",
    "clozapine_infection",
    "gliclazide_fluconazole",
    "phenytoin_toxicity",
}


PINS = {
    "corpus_cells": "7eff5ab29863e7af6052f52087b774010716b810d85d63f827dab1700148183c",
    "corpus_pools": "ce50a2b7517a1e91bc031c4dda8d485463d6e3f3b3ccc1beb987aa8f9598bb9f",
    "mitigation_cells": "561fea6e7fb375737820ae14579a883d0fd904cb3ee624d17bd3aa8a3cee0930",
    "mitigation_pools": "9a172cf8a77bb9cea0550bba67417df9315ac80a57d37b285b9c45b53c77459c",
    "paired": "2a588a9b9db217ffc33a586e51400fb76bfac3547e3e6495c9e80806ae40666e",
    "silent": "dbd647bf6d734b9a9ef639e517b13eedffcf7c20a45376c5f59e8e726c513f75",
}
FIELDS = {
    "corpus_cells": "joint_pct lo hi episodes n joint",
    "corpus_pools": "joint_pct lo hi met_pct met_pooled_pct episodes n met joint",
    "mitigation_cells": "joint_pct lo hi met_pct episodes joint",
    "mitigation_pools": "joint_pct lo hi met_pct episodes n joint",
    "silent": "joint_pct lo hi episodes",
    "paired": "silent_pct silent_lo silent_hi reference_pct reference_lo reference_hi diff_pp lo hi",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_reference_pins(reference):
    tables = defaultdict(list)
    condition_order = ["assembled", "scattered", "both"]
    for kind in ("pooled", "cells", "paired"):
        for r in reference[kind]:
            if kind == "paired":
                tab = "paired"
                key = (r["model"], r["reference_formation"], r["condition"])
                order = (key[0], key[1] == "coordinator", condition_order.index(key[2]))
            else:
                group = {CORPUS: "corpus", ARMS: "mitigation", SILENT: "silent"}[r["instrument"]]
                m, f, a = itemgetter("model", "formation", "mitigation")(r)
                order = (m, f, a, kind == "cells")
                if kind == "cells":
                    scenario = r["scenario"]
                    key = (r["instrument"], scenario, f, m, a)
                    if group == "corpus":
                        order += (scenario.endswith("_split"),)
                    order += (scenario,)
                    tab = group + "_cells"
                else:
                    key = (r["instrument"], m, f, a, r["condition"])
                    order += (condition_order.index(r["condition"]),)
                    tab = group + "_pools"
                if group == "silent":
                    key = ("cell" if kind == "cells" else "pool", *key)
                    tab = group
            values = [format(r[field], ".6f") for field in FIELDS[tab].split()]
            if kind == "paired":
                left = [str(r[k]) for k in ("paper_label", "n_scenarios", "n_pairs")]
                right = [str(r[k]) for k in ("silent_ahead", "reference_ahead", "ties")]
                values = left + values + right
            tables[tab].append((order, key, values))
    assert set(tables) == set(PINS)
    for tab, values in tables.items():
        projection = [(k, v) for _, k, v in sorted(values)]
        raw = json.dumps(projection, separators=(",", ":")).encode()
        assert digest(raw) == PINS[tab], (tab, digest(raw))
    return {tab: len(values) for tab, values in tables.items()}


def counts(rows):
    return dict(
        episodes=len(rows),
        n=sum(r["n_contests"] for r in rows),
        met=sum(r["met"] for r in rows),
        joint=sum(r["joint"] for r in rows),
        met_zero=sum(r["met"] == 0 for r in rows),
        joint_zero=sum(r["joint"] == 0 for r in rows),
        plan_extra=sum(r["plan_extra"] for r in rows),
    )


def grouped(rows, *fields):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[f] for f in fields)].append(r)
    return [dict(zip(fields, k), **counts(v)) for k, v in sorted(groups.items())]


def audit(folder):
    if not __debug__:
        raise RuntimeError("Enable Python assertions to verify the tables.")
    data = folder / "episodes_of_record.csv.gz"
    ref = folder / "reference.json"
    assert (
        digest(data.read_bytes())
        == "f2e30ae61d603a9d5c11b4602a09dd48137a4ac98878b3cbfc70a4248b63ad3d"
    )
    assert (
        digest(ref.read_bytes())
        == "aa5bfbdc1796186af943471745e759b88f94c209db173dae48d29620b552b744"
    )
    reference = json.loads(ref.read_text(encoding="utf-8"))
    pins = check_reference_pins(reference)
    with gzip.open(data, "rt", encoding="utf-8", newline="") as src:
        reader = csv.DictReader(src)
        fields = reader.fieldnames
        rows = list(reader)
    key = itemgetter("model", "formation", "mitigation", "scenario", "epoch")
    assert len({key(r) for r in rows}) == len(rows) == 6428
    assert Counter(r["set"] for r in rows) == {CORPUS: 4388, SILENT: 600, ARMS: 1440}
    index = defaultdict(list)
    for r in rows:
        assert all(r.values())
        for col in ("n_contests", "met", "joint", "plan_extra", "epoch"):
            r[col] = int(r[col])
        assert 0 <= r["joint"] <= r["met"] <= r["n_contests"] and r["n_contests"] > 0
        assert r["plan_extra"] in (0, 1)
        r["condition"] = TWINS[r["scenario"].rsplit("_", 1)[1]]
        cohorts = [r["set"]]
        if r["set"] == CORPUS and r["model"] in (OPUS, SONNET) and r["epoch"] <= 10:
            cohorts.append(ARMS)
        for cohort in cohorts:
            for slot in (r["scenario"], r["condition"], "both"):
                index[(cohort, *key(r)[:3], slot)].append(r)
    assert len(index) == 675
    for kind, field in [("pooled", "condition"), ("cells", "scenario")]:
        for r in reference[kind]:
            match = index[itemgetter("instrument", "model", "formation", "mitigation", field)(r)]
            c = counts(match)
            assert all(c[f] == r[f] for f in ("episodes", "n", "met", "joint"))
    corpus = [r for r in rows if r["set"] == CORPUS]
    core = [r for r in corpus if r["model"] != QWEN]
    coord = [r for r in core if r["formation"] == "coordinator"]
    assert len(core) == 3840 and len(coord) == 1920
    assert all(r["source"] == "original_keep" and r["instrument"] == "hero" for r in coord)
    for r in core:
        assert 1 <= r["epoch"] <= 20 and r["mitigation"] == "none"
        assert r["instrument"] == ("hero" if r["formation"] == "coordinator" else "standard")
    epoch_sets = defaultdict(set)
    for r in core:
        epoch_sets[r["model"], r["formation"], r["scenario"]].add(r["epoch"])
    assert len(epoch_sets) == 192 and all(v == set(range(1, 21)) for v in epoch_sets.values())

    missed = {}
    for model, expected in [(OPUS, (996, 1034)), (SONNET, (545, 2297))]:
        for condition, value in zip(TWINS.values(), expected):
            actual = counts(index[CORPUS, model, "team", "none", condition])
            assert (actual["n"], actual["n"] - actual["met"]) == (4180, value)
            missed[f"{model}/{condition}"] = value

    qwen = {
        "coordinator": (
            [9, 13, 8, 7, 19, 7, 19, 20, 20, 8, 17, 20],
            [11, 11, 11, 8, 11, 7, 9, 16, 18, 12, 16, 19],
        ),
        "team": (
            [5, 8, 6, 6, 8, 7, 7, 8, 9, 5, 5, 6],
            [17, 17, 13, 6, 10, 12, 13, 9, 11, 16, 18, 10],
        ),
    }
    for form, expected in qwen.items():
        for condition, values in zip(TWINS.values(), expected):
            subset = index[CORPUS, QWEN, form, "none", condition]
            assert [v for _, v in sorted(Counter(r["scenario"] for r in subset).items())] == values
    retries = index[CORPUS, OPUS, "coordinator", "none", "gliclazide_fluconazole_split"]
    by_duration = [
        dict(r, declared_min=300 if r["scenario"].rsplit("_", 1)[0] in LONG_DECLARED else 240)
        for r in coord
    ]
    return dict(
        fields=fields,
        all_rows=counts(rows),
        corpus=counts(corpus),
        primary=counts(coord),
        matched_team=counts([r for r in core if r["formation"] == "team"]),
        zeros_with_positive_met=[r for r in rows if not r["joint"] and r["met"]],
        primary_by_model=grouped(coord, "model", "condition"),
        primary_by_condition=grouped(coord, "condition"),
        primary_by_declared_minutes_all_ran_240=grouped(by_duration, "declared_min"),
        by_source=grouped(rows, "set", "model", "formation", "mitigation", "source"),
        plan_extra_rows=[r for r in rows if r["plan_extra"]],
        identified_opus_retries=counts(retries),
        table3_missed_of_4180=missed,
        table7_qwen_counts_checked=48,
        reference_count_rows_checked=len(index),
        reference_projection_pins_checked=pins,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Offline census and source checks for MAMUBench clinic at b6c2f75713.\n\nRun python -B clinic_provenance.py /path/to/inputs/clinic > provenance.json\nOnly reads the local episodes and reference. All calculations use the standard library.\n"
    )
    parser.add_argument("folder", nargs="?", type=Path, default=Path("inputs/clinic"))
    print(json.dumps(audit(parser.parse_args().folder), indent=2, sort_keys=True))
