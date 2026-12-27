from pathlib import Path

from .figures import arms, names
from .files import put, read, readjs


def generate(cfg):
    S = {k["frame"]: k for k in read("tables/summary.csv")}
    B = {
        r["key"]: (float(r["lo"]), float(r["hi"]))
        for r in read("tables/bootstrap_summary.csv")
        if r["cluster"] == "workload"
    }
    P = S["primary"]
    V = {x["arm"]: x for x in read("tables/systems.csv") if x["frame"] == "primary"}
    out = []

    def num(x):
        return float(x)

    def claim(identifier, est, table, f, base, effect, n, unc, status):
        out.append(
            dict(
                id=identifier,
                estimand=est,
                source=table,
                filter=f,
                comparator=base,
                effect=effect,
                N=n,
                uncertainty=unc,
                claim_status=status,
            )
        )

    def N(x):
        return f"{x['cells']} cells / {x['trials']} runs / {x['observations']} task outcomes"

    def bi(k):
        return f"descriptive workload bootstrap 95% [{B[k][0]:.8f}, {B[k][1]:.8f}]"

    for k, label, reference in [
        (
            "delta",
            "Difference in mean within-cell variance, fraction²",
            "Sample variance contribution from individual stream task margins",
        ),
        ("ratio", "Ratio of pooled components", "1.5 operating tolerance"),
        (
            "tail_gap",
            "Risk difference, fewer than half earn full credit",
            "Exact Poisson-binomial at fitted stream frequencies",
        ),
    ]:
        claim(
            "P" + str(len(out) + 1),
            label,
            "tables/summary.csv + tables/bootstrap_summary.csv",
            "primary",
            reference,
            f"{float(P[k]):.10f}",
            N(P),
            bi(k)
            + (
                ""
                if k == "ratio"
                else ", upper permutation tail " + P["tail_p" if k == "tail_gap" else "p_upper"]
            ),
            "Primary directional comparison"
            if k == "delta"
            else "Operating tolerance unresolved"
            if k == "ratio"
            else "Secondary in-sample diagnostic",
        )
    for k in ["mean", "V_obs", "V_ind", "tail", "ref"]:
        claim(
            "P" + str(len(out) + 1),
            k,
            "tables/summary.csv",
            "primary",
            "Measured component or matched reference",
            P[k],
            N(P),
            bi(k),
            "Fixed systems",
        )
    for s, v in V.items():
        claim(
            "SYS_" + s,
            "Full-credit delta",
            "tables/systems.csv",
            "primary / " + s,
            "Same-cell task margins",
            v["delta"],
            N(v),
            "Three repeats per cell",
            "Descriptive, no system inference",
        )
    for frame, x in S.items():
        if frame == "primary" or not int(x["cells"]):
            continue
        claim(
            frame,
            "Excess variance of "
            + x["metric"]
            + (" (binary)" if x["binary"] == "True" else " (continuous)"),
            "tables/summary.csv",
            frame,
            "Within-cell independent component",
            x["delta"],
            N(x),
            "Upper conditional permutation tail " + x["p_upper"],
            "Exploratory. Timing reconstruction"
            if any(v in frame for v in ("whole", "nominal", "scaled", "conservative"))
            else "Secondary",
        )
    for r in read("tables/policies.csv"):
        for key in ["mean", "delta", "tail", "tail_gap"]:
            id = r["tier"] + "_" + r["policy"] + "_" + r["metric"]
            claim(
                id + "_" + key,
                "Change in " + key,
                "tables/policies.csv",
                id,
                "GLM native on paired workload IDs",
                r[key + "_change"],
                r["workloads"] + " paired workloads",
                "workload bootstrap [" + r[key + "_change_lo"] + ", " + r[key + "_change_hi"] + "]",
                "Exploratory",
            )
    for z in read("tables/mechanism.csv"):
        claim(
            "intake_" + z["frame"] + "_" + z["indicator"],
            "Within-cell correlation",
            "tables/mechanism.csv",
            z["frame"] + " / " + z["indicator"],
            "Cell-centered full-credit fraction",
            z["correlation"] or "undefined",
            z["trials"] + " runs",
            "Linked observations, no IID interval",
            "Observational",
        )
    for frame in [f for f in S if f.startswith("isolated_")]:
        claim(
            frame + "_shift",
            "Change in matched shortfall expectation",
            "tables/summary.csv",
            frame,
            "Isolated fitted margins",
            S[frame]["iso_shift"],
            N(S[frame]),
            "Reused marginals, no prospective interval",
            "Post-lock consistency check"
            if "fixed_" in frame or "first_" in frame
            else "Historical grouping may mix configurations",
        )
    for r in read("tables/delivery_floors.csv"):
        if r["arm"] == "all" and r["right_inclusive"] != "1/2":
            claim(
                "floor_" + r["right_inclusive"],
                "Shortfall gap at floor " + r["right_inclusive"],
                "tables/delivery_floors.csv",
                "all / floor upper endpoint " + r["right_inclusive"],
                "Exact stream Poisson-binomial reference",
                r["gap"],
                N(P),
                "No selection-adjusted interval",
                "Post-lock floor sensitivity",
            )
    for r in read("tables/intake_references.csv"):
        for k in ["ratio", "tail_gap"]:
            claim(
                "_".join([r["panel"], r["reference"], k]),
                k,
                "tables/intake_references.csv",
                r["panel"] + " / " + r["reference"],
                "Enumerated restricted allocations",
                r[k],
                r["cells"] + " cells",
                "Exact within-cell expectation",
                "Post-lock diagnostic",
            )
    for r in read("tables/coupling_bounds.csv"):
        for k in ["product_tail", "aligned_quantiles", "aligned_within_system", "upper_bound"]:
            key = "_".join([r["panel"], r["reference"], r["statistic"]])
            n = next(
                y["cells"] for y in read("tables/intake_references.csv") if y["panel"] == r["panel"]
            )
            claim(
                key + "_" + k,
                "Upper area for " + r["statistic"],
                "tables/coupling_bounds.csv",
                key,
                k,
                r[k],
                n + " cells",
                "Exact conditional law or bound, no generalization",
                "Post-lock assumption check",
            )
    for r in read("tables/clock_envelope.csv"):
        for k in ["delta", "ratio", "tail_gap"]:
            claim(
                "clock_" + r["support"] + "_" + k,
                "Range of " + k,
                "tables/clock_envelope.csv",
                r["support"],
                "Any revocations on flagged runs",
                r[k + "_low"] + " to " + r[k + "_high"],
                N(r),
                "Scoring envelope only",
                "Post-lock diagnostic",
            )
    for r in read("tables/intake_pair_components.csv"):
        if r["panel"] == "primary":
            claim(
                "pairs_" + r["pair"],
                "Contribution to excess variance",
                "tables/intake_pair_components.csv",
                r["pair"],
                "Original weighted covariance sum",
                r["contribution"],
                r["pairs"] + " linked pairs",
                "No pairwise inference",
                "Post-lock accounting",
            )
    for r in read("tables/contributions.csv"):
        claim(
            "C_" + r["wid"],
            "Share of weighted excess",
            "tables/contributions.csv",
            r["wid"],
            "All primary cells",
            r["fraction"],
            r["n_cells"] + " cells",
            "See tables/leave_out.csv",
            "Influence diagnostic",
        )
    m = readjs("tables/session_mixture.json")
    claim(
        "MIX",
        "Single-session mixture variance ratio",
        "tables/session_mixture.json",
        "whole weighted mixture",
        "Within-cell fitted distributions including between-cell mean variance",
        m["mixture_ratio"],
        N(P),
        "In-sample, no population interval",
        "Post-lock distinction from primary estimand",
    )
    for z in read("tables/composition.csv"):
        if z["kind"] == "primary":
            continue
        label = z["kind"] + " " + z["omitted"]
        for key in ["ratio", "gap50", "gap60"]:
            claim(
                "COMPOSITION_" + str(len(out)),
                key,
                "tables/composition.csv",
                label,
                "Recomputed matched margins",
                z[key],
                z["cells"] + " cells / " + z["observations"] + " observations",
                "Selected task support, no independent tests",
                "Post-lock diagnostic",
            )
    for r in read("tables/floor_transition.csv"):
        claim(
            "STEP_" + r["n"],
            "Contribution to change in miss gap",
            "tables/floor_transition.csv",
            "eligible count " + r["n"],
            "60% minus 50% delivery floor",
            r["change"],
            r["cells"] + " cells",
            "Deterministic decomposition",
            "Exploratory",
        )
    for r in read("tables/alignment_bounds.csv"):
        if r["arm"] != "all":
            continue
        for key in ("A", "half", "sixty", "half_same_A", "sixty_same_A"):
            claim(
                "compat_" + str(len(out)),
                key + " attainable extremes",
                "tables/alignment_bounds.csv",
                r["frame"] + " / " + r["scheme"] + " / all",
                "Recorded finite margins",
                r[key + "_lo"] + " to " + r[key + "_hi"],
                r["cells"] + " cells",
                "Finite extremes, not a sampling interval",
                "Post-lock mathematical compatibility",
            )
        claim(
            "id_" + str(len(out)),
            "Cells with several unordered count triples after fixing cell variance",
            "tables/alignment_bounds.csv",
            r["frame"] + " / " + r["scheme"] + " / all",
            "Exact moments",
            r["ambiguous_same_A"],
            r["cells"] + " cells",
            "Conditional on recorded sums",
            "Post-lock release audit",
        )
    for r in read("tables/policy_bounds.csv"):
        claim(
            "policy_bounds_" + str(len(out)),
            "Difference in half-target miss rate",
            "tables/policy_bounds.csv",
            r["policy"] + " / " + r["restriction"],
            "Matched strict native medium",
            r["observed"],
            r["workloads"] + " workloads",
            "Attainable endpoints " + r["low"] + " to " + r["high"],
            "Post-lock, no causal inference",
        )
    for r in read("tables/prediction_summary.csv"):
        if (
            r["arm"] != "all"
            or r["window"] not in ("all", "last", "last_completed")
            or int(r["folds"]) == 0
        ):
            continue
        for loss in ["rps", "brier"]:
            for method in ["session", "pool"]:
                key = loss + "_" + method + "_minus_product"
                claim(
                    "pred_" + str(len(out)),
                    key,
                    "tables/prediction_summary.csv",
                    r["panel"] + " / " + r["window"] + " / all",
                    "Two-repeat task product",
                    r[key],
                    r["folds"] + " held-out rows",
                    "Shared training rows, see prediction_leave_out.csv",
                    "Post-lock prediction check",
                )
    for r in read("tables/prediction_control.csv"):
        for key in ["rps_session_minus_product", "brier_session_minus_product"]:
            claim(
                "control_" + str(len(out)),
                key,
                "tables/prediction_control.csv",
                r["window"] + " / omit " + (r["omitted"] or "none"),
                "Exact product randomization, expected difference " + r["expected_" + key],
                r["observed_" + key],
                r["folds"] + " folds",
                "Conditional exact expectation",
                "Post-lock negative control",
            )
    pair = readjs("tables/row_moments.json")["output_pair_check"]
    for k in ["ratio", "shortfall", "gap"]:
        claim(
            "paired_permutation_" + k,
            k,
            "tables/row_moments.json",
            "output_pair_check",
            "Joint shuffle of conflicting slots",
            pair[k],
            N(P),
            "Exact expectation conditional on pair and single-column margins",
            "Post-lock alternative comparator",
        )
    for r in read("tables/worst_couplings.csv"):
        claim(
            "worst_" + r["id"],
            "Maximum inclusive conditional upper probability for " + r["statistic"],
            "tables/worst_couplings.csv + audit/transport_certificates.json",
            r["id"],
            "Arbitrary dependence between cells, specified marginal assignment laws",
            r["fraction"],
            r["cells"] + " cells",
            "Exact feasible certificate and matching upper certificate",
            "Exploratory assumption stress",
        )
    for r in read("tables/policy_decision.csv"):
        for k in ["observed", "product", "paired"]:
            claim(
                "decision_" + str(len(out)),
                "Difference in half-target misses using " + k,
                "tables/policy_decision.csv",
                r["policy"] + " / " + r["endpoint"] + " / " + r["support"],
                "Native on identical support",
                r["exact_" + k],
                r["workloads"] + " workloads",
                "Conflict-preserving empirical limits " + r["block_lo"] + " to " + r["block_hi"],
                "Post-lock operational diagnostic",
            )
    for r in read("tables/smoothing_summary.csv"):
        if r["arm"] == "all" and int(r["folds"]):
            for loss in ["brier", "rps"]:
                k = loss + "_smooth_session_minus_smooth_product"
                claim(
                    "smooth_" + str(len(out)),
                    k,
                    "tables/smoothing_summary.csv",
                    r["panel"] + " / " + r["window"],
                    "Same add-one marginal probabilities",
                    r[k],
                    r["folds"] + " folds",
                    "Dependent folds, see smoothing_leave_out.csv",
                    "Post-lock comparator",
                )
    for r in read("tables/release_loss.csv"):
        claim(
            "loss_" + r["scheme"] + r["score"],
            "Minimum worst-case absolute error",
            "tables/release_loss.csv",
            r["scheme"] + " / " + r["score"],
            "Midpoint vs either feasible endpoint",
            r["minimax_error"],
            "34 cells",
            "Algebraic identification only",
            "Post-lock decision consequence",
        )
    for r in read("tables/policy_regret.csv"):
        claim(
            "regret_" + r["policy"] + r["support"],
            "Minimum worst regret of a deterministic choice",
            "tables/policy_regret.csv",
            r["policy"] + " / " + r["support"],
            "Native or alternative, conflict preserved",
            r["minimax_deterministic"],
            r["workloads"] + " workloads",
            "Feasible set only",
            "Post-lock decision consequence",
        )
    for r in read("tables/summary_identification.csv"):
        claim(
            "hist_" + r["panel"] + "_" + r["known"],
            "Unique empirical histograms",
            "tables/summary_identification.csv",
            r["panel"] + " / " + r["known"],
            "All sorted triples matching available fields",
            r["unique"],
            r["cells"] + " cells",
            "Integer constraints only",
            "Exploratory reporting audit",
        )
    for r in read("tables/summary_policy.csv"):
        claim(
            "recover_" + r["policy"] + "_" + r["known"],
            "Length of floor set with identified ordering",
            "tables/summary_policy.csv",
            r["policy"] + " / " + r["known"],
            "All thresholds within (0,1]",
            r["exact_length"],
            r["workloads"] + " workload pairs",
            "Half-target limits " + r["lo"] + " to " + r["hi"],
            "Exploratory reporting audit",
        )
    for r in read("tables/reporting_atlas.csv"):
        claim(
            "atlas_" + r["repeats"] + "_" + r["slots"],
            "Largest ambiguity with exact second moment",
            "tables/reporting_atlas.csv",
            r["repeats"] + " repeats / " + r["slots"] + " slots",
            "Largest ambiguity with margins alone " + r["max_histograms_T"],
            r["max_histograms_TQ"],
            r["all_histograms"] + " possible histograms",
            "Exact integer recurrence",
            "Mathematical comparison",
        )
    for r in read("tables/encoding.csv"):
        if r["summary"] == "rounded_bit":
            claim(
                "bit_" + r["n"],
                "Largest group under rounded moments plus median indicator",
                "tables/encoding.csv",
                r["n"] + " slots",
                "One means uniquely recoverable",
                r["largest_group"],
                r["histograms"] + " possible histograms",
                "Exhaustive enumeration",
                "Mathematical comparison",
            )
    claim(
        "actual_floor_change",
        "Fixed two minus native miss rate at 80%",
        "tables/summary_policy_floors.csv + tables/precision.json",
        "fixed-k2 / observed / 7/9 < floor <= 4/5",
        "Native, identical eight workloads",
        "2/24",
        "24 sessions per policy",
        "Threshold selected from complete curve",
        "Exploratory, no causal or prospective interpretation",
    )
    claim(
        "bit_limit",
        "Largest guaranteed task count for one arbitrary extra bit",
        "tables/precision.json + tables/encoding.csv",
        "3 repeats, whole-point mean and sample SD",
        "Median bit through 12",
        "13",
        "All sorted triples through 15 and witnesses beyond",
        "Exact finite proof",
        "Mathematical result",
    )
    assert len(set(x["id"] for x in out)) == len(out)
    put("CLAIMS.csv", out)

    assert (
        max(
            abs(float(P[k]) - v)
            for k, v in dict(
                delta=0.013574965968897847,
                ratio=2.33199224178705,
                mean=0.677981922398589,
                tail=0.2,
                ref=0.1454389574759945,
            ).items()
        )
        < 1e-10
    )
    assert (
        int(P["cells"]) == 34
        and int(P["observations"]) == 891
        and int(S["release_nominal"]["cells"]) == 47
    )
    assert abs(B["ratio"][0] - 1.22754887758) < 1e-8
    assert abs(float(P["p_upper"]) - 1 / 10001) < 1e-10
    assert (int(S["isolated_fixed_hash"]["slots"]), int(S["isolated_fixed_match"]["slots"])) == (
        114,
        274,
    )
    assert (
        abs(
            float(
                next(
                    x["gap"]
                    for x in read("tables/delivery_floors.csv")
                    if x["arm"] == "all" and x["right_inclusive"] == "3/5"
                )
            )
            + 0.02306584362139924
        )
        < 1e-12
    )
    systems = []
    sensitivity = []
    policies = []
    for s in arms:
        v = V[s]
        systems.append(
            f"| {names[s]} | {v['cells']} | {v['trials']} | {v['observations']} | {100 * num(v['mean']):.1f}% | {num(v['delta']):+.5f} | {num(v['ratio']):.2f} | {v['misses_unweighted']}/{v['trials']} | {100 * num(v['ref']):.1f}% |"
        )
    for label, k in [
        ("Primary", "primary"),
        ("No post-phase events", "no_post"),
        ("Shared by all five systems", "common_support"),
        ("Drop colliding pairs", "omit_collision_slots"),
        ("Drop collision workloads", "no_collision_workloads"),
        ("Same configuration, nominal timing", "strict_config_nominal"),
        ("Allow service differences, clean memory", "relaxed_no_memory_flags"),
        ("Expanded, nominal timing", "release_nominal"),
        ("Expanded, raw reward", "release_raw"),
        ("Expanded, no post-phase events", "relaxed_no_post"),
        ("Heavy, strict", "heavy_strict"),
        ("Heavy, strict one per family", "heavy_strict_family"),
        ("Heavy, nominal timing", "heavy_nominal"),
        ("Heavy, nominal one per family", "heavy_family_nominal"),
        ("Heavy, raw", "heavy_raw"),
        ("Heavy, raw one per family", "heavy_family_raw"),
        ("Thirty-task case, nominal", "thirty_nominal"),
    ]:
        v = S[k]
        sensitivity.append(
            f"| {label} | {v['cells']} | {v['observations']} | {num(v['delta']):+.5f} | {num(v['ratio']):.2f} | {100 * num(v['tail_gap']):+.2f} |"
        )
    for x in sorted(
        read("tables/policies.csv"), key=lambda r: (r["tier"] != "medium", r["policy"])
    ):
        if x["metric"] != "nominal":
            continue
        policies.append(
            f"| {x['tier'].capitalize()} | {x['policy']} | {x['workloads']} | {100 * num(x['mean_change']):+.2f} | {num(x['delta_change']):+.5f} | {100 * num(x['tail_change']):+.2f} | {100 * num(x['tail_gap_change']):+.2f} |"
        )
    doc = Path("study/results.md.in").read_text(encoding="utf8")
    for key, value in [("SYSTEMS", systems), ("SENSITIVITY", sensitivity), ("POLICIES", policies)]:
        doc = doc.replace("[[" + key + "]]", "\n".join(value))
    Path("RESULTS.md").write_bytes(doc.encode())
    print("Verified primary claims and wrote", len(out), "claim rows")

    from .brief import build

    build()
