import argparse
import os
import time
from pathlib import Path

from .files import digest, put, readgz, readjs, save, seal

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


def main():
    order = ["fetch", "audit", "fixtures", "lock", "score", "report"]
    p = argparse.ArgumentParser(
        description="Reproduce the workload reliability study from pinned public records."
    )
    p.add_argument(
        "stage",
        choices=order + ["reproduce"],
        help="Use reproduce to run every stage offline in order.",
    )
    p.add_argument("--config", default="config/locked.json")
    p.add_argument(
        "--online",
        action="store_true",
        help="build a separate fresh extract and compare with packaged evidence",
    )
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    root = Path.cwd()
    cfg = readjs(args.config)
    assert (
        digest(Path(args.config).read_bytes())
        == readjs("config/freeze.json")["hashes"]["config/locked.json"]
    )
    from . import acquire, analysis, compute, extract, records

    assert [cfg["hf"], cfg["repo"], cfg["tasks"]] == [acquire.H, acquire.G, acquire.T]
    from . import clinic, telecom

    stages = order if args.stage == "reproduce" else [args.stage]
    for stage in stages:
        start = time.perf_counter()
        print(stage, flush=True)
        if stage == "fetch":
            if args.online:
                from .evidence import fetch_evidence, tails

                work = Path(os.environ.get("AOS_REBUILD", "work/reacquired")).resolve()
                if work == root:
                    raise ValueError("use an empty rebuild area")
                os.environ["AOS_CACHE"] = str(
                    acquire.rawdir() if "AOS_CACHE" in os.environ else work / "cache"
                )
                acquire.fetch()
                fetch_evidence()
                tails()
                work.mkdir(parents=True, exist_ok=True)
                os.chdir(work)
                try:
                    extract.extract()
                finally:
                    os.chdir(root)
                if not (root / "inputs").exists():
                    import shutil

                    shutil.copytree(work / "inputs", root / "inputs")
                    shutil.copyfile(work / "data_manifest.json", root / "data_manifest.json")
                for k in [
                    "records.jsonl.gz",
                    "memory.jsonl.gz",
                    "individual.csv",
                    "tasks.csv",
                    "zero_screen.csv",
                    "manifest.jsonl",
                ]:
                    if k.endswith(".gz"):
                        assert readgz(work / "inputs" / k) == readgz(root / "inputs" / k), k
                    else:
                        assert (work / "inputs" / k).read_bytes() == (
                            root / "inputs" / k
                        ).read_bytes(), k
                print("Fresh numerical extract agrees")
            extract.verify_inputs()
            clinic.verify()
            telecom.verify()
            if args.online:
                clinic.refetch()
                telecom.refetch()
        elif stage == "audit":
            extract.verify_inputs()
            D, _ = records.census(cfg)
            print("Manifest, schedules, reward hashes and sampled telemetry checked", len(D))
        elif stage == "fixtures":
            save("audit/fixtures.json", compute.fixtures(cfg["fixture_seed"]))
            from .external_checks import run

            run()
        elif stage == "lock":
            seal(cfg)
            clinic.verify()
            telecom.verify()
        elif stage == "score":
            extract.verify_inputs()
            for file, sha in readjs("config/freeze.json")["hashes"].items():
                assert digest(Path(file).read_bytes()) == sha, file
            analysis.run(cfg)
            from . import (
                bounds,
                decision,
                moments,
                prediction,
                release,
                smoothing,
                transport,
            )

            release.run()
            moments.run()
            bounds.self_test()
            bounds.run()
            prediction.run()
            decision.run()
            smoothing.run()
            transport.run()
            from . import atlas, reporting

            reporting.run()
            atlas.run()
            from . import precision_check

            precision_check.run()
            from . import certify, clinic_forecast, transfer, witness

            clinic.run()
            clinic_forecast.run()
            certify.run()
            transfer.run()
            put("tables/hindsight_witness.csv", witness.run())
            from . import (
                epoch_pairs,
                hurdle_certificate,
                split_trade,
                unrestricted,
                zero_check,
            )

            epoch_pairs.run()
            unrestricted.run()
            zero_check.run()
            split_trade.run()
            hurdle_certificate.run()
            from . import clinic_provenance, pricing

            save("audit/clinic_validity.json", clinic_provenance.audit(Path("inputs/clinic")))
            pricing.run()
            from . import (
                clinic_moments,
                frontier,
                histogram,
                recovery,
                replacement,
                replacement_scores,
            )

            frontier.run(root)
            clinic_moments.run(root)
            replacement_scores.run(root)
            recovery.run()
            histogram.run()
            replacement.run()
            from . import (
                arms,
                auxiliary,
                check_sensitivity,
                compare,
                published,
                test_published,
                utility,
            )

            arms.run(root)
            auxiliary.run(root)
            published.run()
            utility.run()
            compare.run()
            witnesses = "tables/report_alternatives.json"
            verification = test_published.main(".", witnesses)
            assert not verification.get("rejected")
            save("audit/report_fields.json", verification)
            save("audit/report_precision.json", check_sensitivity.main(".", witnesses))
            from . import orderstudy

            orderstudy.run()
        elif stage == "report":
            from . import figures, paperfig, report

            figures.draw()
            report.generate(cfg)
            paperfig.draw()
            from . import external_plots, external_report

            external_plots.draw()
            external_report.run()
            from . import split_plot

            split_plot.draw()
            from . import recovery_plot

            recovery_plot.draw()
            from . import orderplot

            orderplot.draw()
        print("OK", stage, round(time.perf_counter() - start, 2), "s", flush=True)


if __name__ == "__main__":
    main()
