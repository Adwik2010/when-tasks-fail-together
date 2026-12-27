from pathlib import Path

from .files import put, read, readjs


def run():
    rows = read("CLAIMS.csv")
    rows = [r for r in rows if not r["id"].startswith("EXT-")]

    def add(code, estimand, source, scope, ref, effect, n, uncertainty, status):
        rec = dict(
            zip(
                "id estimand source filter comparator effect N uncertainty claim_status".split(),
                [f"EXT-{code}", estimand, source, scope, ref, effect, n, uncertainty, status],
            )
        )
        assert all(Path(p).is_file() for p in source.split(" + "))
        rows.append(rec)

    a = {r["group"]: r for r in read("tables/clinic_summary.csv")}
    bands = {(x["group"], x["metric"]): x for x in read("tables/clinic_mechanism_bootstrap.csv")}

    def band(g, k):
        r = bands[g, k]
        return f"95% composition [{float(r['p025']):.7f}, {float(r['p975']):.7f}]"

    src = "tables/clinic_summary.csv + tables/clinic_mechanism_bootstrap.csv"
    for label in ["coordinator", "team"]:
        d = a[label]
        n = f"{d['cells']} cells, {d['sessions']} mornings, {d['slots']} contests"
        for key, measure, ref in [
            ("lower", "Sharp lower Δ", "Largest sample B"),
            ("ratio_lower", "Historical lower ratio", "A / maximum B"),
            (
                "gap_lower",
                "Miss rate minus largest product miss rate",
                "Independent at fixed mean per cell",
            ),
        ]:
            add(
                label + "-" + key,
                measure,
                src,
                label,
                ref,
                d[key],
                n,
                band(label, key),
                "External lower bound, primary dispersion"
                if key == "lower" and label == "coordinator"
                else "External diagnostic",
            )
    add(
        "masked",
        "AOS Δ from totals only",
        src,
        "AOS masked",
        "Observed Δ with known counts",
        f"[{a['AOS masked']['lower']}, {a['AOS masked']['upper']}]",
        "34 cells",
        "Sharp binary bounds",
        "Scope check",
    )
    p = readjs("audit/clinic.json")["diagnostics"][0]
    add(
        "test",
        "Any nonproduct cell",
        "audit/clinic.json + tables/clinic_cells.csv",
        "coordinator",
        "conditional homogeneous reference",
        p["bonferroni"],
        "96 cells",
        "10,000 draws/cell, Bonferroni",
        "Model-based iid within cells",
    )
    for row in read("tables/clinic_forecast_scores.csv"):
        if row["model"] != "all" or row["method"] not in ["empirical", "beta_binomial"]:
            continue
        scope = row["formation"] + "-" + row["mode"] + "-" + row["method"]
        for k in ["rps", "brier"]:
            add(
                scope + "-" + k,
                k + " difference",
                "tables/clinic_forecast_scores.csv",
                scope,
                "binomial",
                row[k + "_delta"],
                row["n_sessions"] + " held-out mornings",
                f"descriptive 95% [{row[k + '_lo']}, {row[k + '_hi']}]",
                "Locked external forecast comparison"
                if scope == "coordinator-ten_shot-beta_binomial" and k == "rps"
                else "Secondary",
            )
    for z in read("tables/score_certificate.csv"):
        if (
            z["system"] != "all"
            or z["method"] != "empirical"
            or z["mode"] != "ten_shot"
            or z["comparator"] not in ["bound", "any_mean"]
        ):
            continue
        add(
            z["formation"] + "-" + z["comparator"],
            "Histogram minus RPS bound",
            "tables/score_certificate.csv",
            z["formation"] + " ten_shot",
            z["comparator"],
            z["minus_floor"],
            "960 test epochs",
            f"descriptive 95% [{z['p025']}, {z['p975']}]",
            "Exploratory hindsight bound, no forecasting guarantee",
        )
    pc = read("tables/clinic_forecast_policy.csv")
    z = next(
        r
        for r in pc
        if r["model"] == "all" and r["mode"] == "ten_shot" and r["method"] == "beta_binomial"
    )
    add(
        "choice",
        "Regret difference",
        "tables/clinic_forecast_policy.csv + tables/clinic_forecast_decisions.csv",
        "ten_shot beta",
        "binomial",
        z["regret_delta"],
        "960 paired test episodes",
        f"descriptive 95% [{z['regret_lo']}, {z['regret_hi']}]",
        "Observational and sparse",
    )
    for z in read("tables/telecom_summary.csv"):
        if z["system"] == "pooled":
            add(
                "component-" + z["panel"],
                "Cross-component Δ",
                "tables/telecom_summary.csv",
                z["panel"],
                "per-check product",
                z["delta"],
                z["runs"] + " interactions",
                f"task sensitivity [{z['delta_lo']}, {z['delta_hi']}]",
                "Separate endpoint, shared trial labels",
            )
    extra = [
        (
            "zero",
            "Calibration-stratum concentration",
            "tables/zero_scores.csv",
            "coordinator any_zero, empirical",
            "fixed mean bound",
            "0.88155 of net signed advantage",
            "15 of 96 cells",
            "Stratum selected post exposure",
        ),
        (
            "zero-beta",
            "Calibrated score difference",
            "tables/zero_scores.csv",
            "coordinator no_zero",
            "binomial",
            "beta-binomial +.000840",
            "81 cells",
            "sign reversed versus full sample",
        ),
        (
            "hurdle",
            "Calibration histogram RPS minus stronger bound",
            "tables/hurdle_summary.csv",
            "coordinator",
            "positive truncated product, mean and zero frequency fixed",
            "-.00188969",
            "960 tests",
            "composition [-.004664,.000591]",
        ),
        (
            "volume",
            "Deliveries under miss-oriented choices",
            "tables/split_trade_policy.csv",
            "beta_binomial",
            "binomial",
            "13616 vs 13861, -245",
            "16720 opportunities",
            "observed paired trade-off",
        ),
        (
            "splits",
            "RPS and delivery change",
            "tables/split_trade_summary.csv",
            "beta_binomial",
            "binomial",
            "256 lower coordinator RPS, 256 lower deliveries",
            "256 alternative splits",
            "overlapping, descriptive only",
        ),
        (
            "prices",
            "Chosen risk and volume",
            "tables/choice_prices.csv",
            "calibrated, illustrative penalty 30",
            "binomial",
            "beta-binomial 88 vs 95 misses and 13861 vs 13864 delivered",
            "960 paired tests",
            "illustrative prices only",
        ),
        (
            "truncation",
            "Whole-system sensitivity",
            "tables/epoch_omissions.csv",
            "omit both Claude models",
            "maximum possible B",
            "lower ratio 5.1090",
            "48 cells",
            "board selection remains",
        ),
        (
            "free",
            "Free-mean static product minimum",
            "tables/free_bracket.csv",
            "coordinator",
            "empirical .07475548",
            "[.074874,.075182]",
            "960 test records",
            "arithmetic bounds, no population claim",
        ),
        (
            "epoch",
            "Repeat-level lower ratio",
            "tables/epoch_assumptions.csv",
            "coordinator",
            "independent component at true means",
            "lower limits 2.51954, 1.56096, .48033",
            "20 epochs, 96 cells",
            "nominal 95%, iid blocks 1/2/5, post hoc",
        ),
        (
            "retry",
            "Documented longer harness pass",
            "literature/clinic_validity.md",
            "Opus coordinator",
            "original_keep code",
            "41 longer completions",
            "480 Opus mornings",
            "21 exact IDs unavailable",
        ),
    ]
    extra.extend(
        [
            (
                "formation",
                "Mean served difference",
                "tables/clinic_frontier_summary.csv + tables/clinic_frontier_reweight.csv",
                "joint, all",
                "coordinator minus team",
                "+13.78 pp",
                "1920 pairs",
                "composition [+9.05,+18.23] pp",
            ),
            (
                "formation-zero",
                "Zero morning difference",
                "tables/clinic_frontier_summary.csv + tables/clinic_frontier_reweight.csv",
                "joint, all",
                "coordinator minus team",
                "141 vs 29, +5.83 pp",
                "1920 pairs",
                "composition [+2.08,+10.00] pp",
            ),
            (
                "formation-half",
                "Half miss difference",
                "tables/clinic_frontier_summary.csv + tables/clinic_frontier_reweight.csv",
                "joint, all",
                "coordinator minus team",
                "195 vs 364, -8.80 pp",
                "1920 pairs",
                "composition [-14.01,-3.75] pp",
            ),
            (
                "ordering",
                "Smallest possible historical A/B separation",
                "tables/clinic_frontier_summary.csv + tables/clinic_frontier_reweight.csv",
                "joint, all",
                "coordinator lower minus team upper",
                "1.7719",
                "96 matched cells",
                "paired composition [.29679,3.67184]",
            ),
            (
                "switch",
                "Historical crossover",
                "tables/clinic_frontier_intervals.csv",
                "joint, all",
                "coordinator minus team",
                "4/15",
                "1920 pairs",
                "first ten 1/4, last ten tie over (2/7,3/10]",
            ),
            (
                "masked-half",
                "Half miss difference given T and Q",
                "tables/recovery_floors.csv + tables/recovery_witness.csv",
                "1/2",
                "coordinator minus team",
                "-354 to +33 vs -169",
                "1920 pairs",
                "integer sharp endpoints",
            ),
            (
                "masked-zero",
                "Half miss difference given T,Q,z",
                "tables/recovery_floors.csv + tables/recovery_witness.csv",
                "1/2",
                "coordinator minus team",
                "-346 to -2",
                "1920 pairs",
                "integer sharp endpoints",
            ),
            (
                "message",
                "Fixed bit length of all histograms",
                "tables/histogram_size.json + tables/histogram_codes.csv",
                "192 conditions with known order",
                "dimensions, add moments, add zeros",
                "6350 / 1207 / 1119 bits",
                "3840 mornings",
                "exact, excludes side information",
            ),
            (
                "replace-positive",
                "Smallest edit budget for A/B lower endpoint <=1.5",
                "tables/replacement_margin.csv + tables/replacement_witness.csv",
                "coordinator any",
                "unaltered",
                "90",
                "1920 mornings",
                "integer optimization, archived scores",
            ),
            (
                "replace-zero",
                "Worst historical lower ratio",
                "tables/replacement_margin.csv + tables/replacement_witness.csv",
                "coordinator zeros",
                "all positive scores fixed",
                "(2.1340,2.1341)",
                "141 zeros",
                "exact sign checks",
            ),
            (
                "local",
                "Local beta minus binomial RPS",
                "tables/clinic_moment_scores.csv",
                "coordinator all",
                "binomial",
                "-.0108322",
                "960 test mornings",
                "composition [-.01641,-.00547]",
            ),
            (
                "histogram",
                "Histogram minus local beta RPS",
                "tables/clinic_moment_scores.csv",
                "coordinator all",
                "two moments",
                "-.00062036",
                "960 test mornings",
                "composition [-.001954,+.000400]",
            ),
            (
                "histogram-team",
                "Histogram minus local beta RPS",
                "tables/clinic_moment_scores.csv",
                "team all",
                "two moments",
                "+.00107366",
                "960 test mornings",
                "composition [-.000554,+.002524]",
            ),
            (
                "ties",
                "Local vs histogram choice disagreement",
                "tables/clinic_moment_ties.csv",
                "ordered, tie",
                "strict agreement elsewhere",
                "14, all ties",
                "96 cells",
                "46 histogram risk ties",
            ),
            (
                "change",
                "Min arbitrary changes to reverse histogram lead",
                "tables/replacement_scores.csv + tables/replacement_scores_witnesses.csv",
                "coordinator empirical ten_shot",
                "local beta",
                "6",
                "960 test mornings",
                "exact for fixed forecast probabilities",
            ),
            (
                "tolerance",
                "Volume loss beta over binomial",
                "tables/replacement_scores_policy.csv",
                "ordered test",
                "strict binomial",
                "248 vs 245",
                "960 test choices",
                "near-tie tolerance 1e-12",
            ),
        ]
    )
    extra.extend(
        [
            (
                "nested-record",
                "Half misses difference",
                "tables/auxiliary_comparisons.csv",
                "pooled TQM",
                "ordinary team",
                "-169",
                "1920 per arm",
                "sharp [-205,-135]",
            ),
            (
                "nested-small",
                "Half misses difference",
                "tables/auxiliary_comparisons.csv",
                "assembled TQZ",
                "ordinary team",
                "-10",
                "960 per arm",
                "sharp [-82,+51]",
            ),
            (
                "nested-large",
                "Half misses difference",
                "tables/auxiliary_comparisons.csv",
                "scattered TQZ",
                "ordinary team",
                "-159",
                "960 per arm",
                "sharp [-264,-53]",
            ),
            (
                "nested-full",
                "Half misses difference",
                "tables/auxiliary_comparisons.csv",
                "assembled TQM",
                "ordinary team",
                "-10",
                "960 per arm",
                "sharp [-23,-1]",
            ),
            (
                "nested-omissions",
                "Strict historical sign after omission",
                "tables/auxiliary_comparisons.csv",
                "omit_pair",
                "TQ / TQZ / TQM",
                "0 / 7 / 12",
                "12 omissions",
                "shared observations",
            ),
            (
                "numeric-report",
                "Different joint histograms preserving published summary",
                "audit/report_fields.json + tables/report_alternatives.json",
                "late single-cell search",
                "published reference",
                "259 verified in 53 conditions",
                "192 cells",
                "witness lower bound",
            ),
            (
                "numeric-half",
                "Alternative miss counts",
                "audit/report_fields.json + tables/report_witness.csv",
                "half",
                "ordinary counterpart",
                "65 witnesses / 13 conditions",
                "259 altered summaries of counts",
                "14 ties and no strict reversal",
            ),
            (
                "numeric-extreme",
                "Strict reversal at other cutoffs",
                "tables/report_thresholds.csv",
                "all floors",
                "ordinary counterpart",
                "11 witnesses in 3 conditions",
                "259 altered records",
                "selected examples",
            ),
            (
                "precision-report",
                "Raw interval invariant across all six endpoints",
                "audit/report_precision.json",
                "precision 1e-9 pp",
                "published two decimals",
                "0",
                "259 alternatives",
                "255 can keep gap fixed at printed precision",
            ),
            (
                "instruction-panel",
                "Half misses",
                "tables/arm_summary.csv",
                "both models both variants",
                "coordinator and team",
                "S1 4 S2 2 S3 0 vs 61 and 85",
                "480 per design",
                "reused controls",
            ),
            (
                "instruction-floor",
                "Worst normalized increasing utility advantage",
                "tables/utility_worst.csv + tables/compare_example.json",
                "S3 TQ pooled",
                "coordinator",
                "0.025",
                "480 per design",
                "sharp with incomplete integer summaries",
            ),
            (
                "instruction-contrary",
                "Full service misses",
                "tables/arm_summary.csv",
                "Sonnet S3",
                "coordinator",
                "148 vs 127",
                "240 per design",
                "subset",
            ),
            (
                "instruction-mix",
                "Sonnet weights certifying strict dominance",
                "tables/utility_mix.csv",
                "S3 moments",
                "coordinator",
                "(0,65/118)",
                "2 models",
                "other dimensions uniform",
            ),
            (
                "instruction-resample",
                "Strict dominance from moments",
                "tables/utility_reweight.csv",
                "S3 moments",
                "coordinator",
                "5641 strict, 172 ties, 4187 allow loss",
                "10000 pair reweightings",
                "composition only",
            ),
        ]
    )
    extra.extend(
        [
            (
                "all-intake",
                "Ratio of variances for claims by cutoff",
                "tables/order_claims.csv",
                "released all",
                "independent released slots",
                "4.67622",
                "1020 slots",
                "eligible-only 3.95303",
            ),
            (
                "double-omit",
                "Range of full-credit variance ratio",
                "tables/order_aos_omit.csv",
                "all pairs omitted",
                "1.5",
                "1.42408 to 2.75564",
                "45 overlapping deletions",
                "3 below 1.5, min shortfall gap +1.82 pp",
            ),
            (
                "feasible-omit",
                "Product minus histogram RPS",
                "tables/order_product.csv",
                "coordinator free mean, omit one family",
                "histogram",
                "3 negative of 12",
                "880 held-out per omission",
                "-0.000865 without clozapine/infection",
            ),
            (
                "zero-choice",
                "Zero service under rule selected for half",
                "tables/order_rules.csv",
                "ten_shot beta_binomial",
                "binomial",
                "57 vs 42",
                "960 matched test",
                "half 86 vs 95",
            ),
            (
                "zero-choice-splits",
                "More zeros despite lower half risk",
                "tables/order_zero_splits.csv + tables/order_summary.json",
                "shared re-splits",
                "binomial",
                "195 / 225",
                "256 overlapping splits",
                "217 / 256 more zeros",
            ),
            (
                "exposure",
                "Requests in a below-half morning",
                "tables/order_exposures.csv",
                "assembled coordinator",
                "team",
                "739 vs 623",
                "16720 per formation",
                "sessions 32 vs 42",
            ),
            (
                "cal-ordered",
                "Full-zero opposed rankings",
                "tables/order_reversals.csv + tables/order_bounds.csv",
                "both default formations, largest n",
                "shared order and product within mornings",
                "20 requests",
                "3840 mornings",
                "union upper 0.00039250 under assumed model",
            ),
            (
                "cal-robust",
                "Largest guaranteed reversal after one arbitrary corruption",
                "tables/order_reversals.csv + tables/order_bounds.csv",
                "both formations",
                "shared order and product within morning",
                "16 requests",
                "3840 mornings",
                "union upper 0.00649602",
            ),
            (
                "cal-invert",
                "Minimum calendar by model interaction needed",
                "tables/order_bounds.csv",
                "nominal inversion if product",
                "max min opposite mean difference",
                "0.263 or 0.128 with one contamination",
                "3840 mornings",
                "post-exposure nominal bounds only",
            ),
        ]
    )
    for claim in extra:
        add(*claim, "Exploratory secondary audit")
    assert len(set(z["id"] for z in rows)) == len(rows)
    put("CLAIMS.csv", rows)
    assert abs(float(a["coordinator"]["ratio_lower"]) - 4.763896) < 1e-6
    assert abs(float(a["team"]["ratio_lower"]) - 1.02017) < 1e-5
    print("Wrote", len(rows), "auditable claims")
