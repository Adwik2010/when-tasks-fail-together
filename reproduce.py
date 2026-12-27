import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference"


def verify_inputs():
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"File differs from the recorded digest: {name}")


def close(name, actual, expected):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10):
        raise SystemExit(f"{name} mismatch: {actual} versus {expected}")


def verify_primary(directory):
    tables = directory / "tables"
    summary = json.loads((tables / "primary.json").read_bytes())["estimate"]
    with (tables / "cells.csv").open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["frame"] == "primary"]

    systems = sorted({row["arm"] for row in rows})
    groups = [[row for row in rows if row["arm"] == arm] for arm in systems]

    def pooled(column):
        return math.fsum(
            math.fsum(float(row[column]) for row in group) / len(group) for group in groups
        ) / len(groups)

    for key, value in {
        "cells": len(rows),
        "systems": len(groups),
        "workloads": len({row["wid"] for row in rows}),
        "trials": sum(int(row["R"]) for row in rows),
        "observations": sum(int(row["R"]) * int(row["n"]) for row in rows),
        "misses_unweighted": sum(int(row["misses"]) for row in rows),
    }.items():
        close(key, value, summary[key])

    observed = pooled("V_obs")
    independent = pooled("V_ind")
    excess = observed - independent
    close("Covariance identity", excess, pooled("cov_check"))
    close("Mean cell difference", excess, pooled("delta"))
    for key in ("V_obs", "V_ind", "delta", "tail", "ref"):
        close(key, pooled(key), summary[key])
    close("Variance ratio", observed / independent, summary["ratio"])
    print(f"AOS-Bench    {len(rows)} cells, {summary['trials']} sessions")
    print(f"Variance     {observed:.6f} observed, {independent:.6f} matched, {excess:.6f} excess")
    print(f"Ratio        {observed / independent:.3f}x")
    print(f"Below half   {pooled('tail'):.2%} observed, {pooled('ref'):.2%} matched")


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description="Reproduce the shared workload analysis.")
    parser.add_argument(
        "--check", action="store_true", help="Check the frozen files and primary estimates only."
    )
    args = parser.parse_args()
    verify_inputs()
    verify_primary(REFERENCE)
    if args.check:
        return
    run("-m", "study", "reproduce", "--config", "config/locked.json")
    run("pairing.py")
    run("-m", "unittest", "discover", "-s", "study", "-t", ".", "-p", "test_*.py")
    verify_primary(ROOT)


if __name__ == "__main__":
    main()
