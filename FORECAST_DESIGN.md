# Forecast protocol frozen before outcome access

The primary comparison is the mean normalized ranked probability score (RPS) for the beta-binomial minus that for the binomial, with ten calibration sessions per target, on coordinator sessions. Lower scores favor the first method. Retain either sign. All other analyses are secondary. This is an internal design lock for this analysis of released data.

## Sample and split

Select the four models whose names do not begin with qwen (ignore case), set `corpus_of_record`, mitigation `none`, formations coordinator and team, and epochs 1 through 20. Keep released plan_extra rows and list them. Require unique model, formation, scenario and epoch keys, fixed known contest count n per scenario and integer Y = joint in [0,n]. Use 24 scenarios in 12 pairs defined by stripping the final _plain or _split suffix. Record absent keys and exclude missing observations without imputation. Resolve structural errors explicitly before scoring.

Hold out the same entire mechanism pair for all models and both formations in each fold. Estimate dispersion separately within each model and formation using both variants of the other 11 mechanisms, epochs 1–10 only. Use training scenarios with all ten sessions. Forecast the held-out scenario in epochs 11–20 without updating. Epochs define an ordinal archival split. No chronological or deployment interpretation is assumed.

* Ten-shot mode uses the held-out scenario's own ten epochs 1–10 for its mean and empirical distribution only. Exclude a target lacking the ten observations in this mode.
* Cold mode uses no target outcomes. Use the equally weighted mean of the training scenarios' mean fractions Y/n for the same variant (plain or split). The held-out variant and n are known design features.

## Forecasts

In each mode all methods have the same mean np for the count. Use unsmoothed means, including deterministic forecasts at boundaries.

1. Use Binomial(n,p) as the maximum-variance independent Bernoulli benchmark at fixed mean. The archive lacks the constituent indicators needed to estimate a separate probability per contest.
2. For each training scenario i let m = 10, p_i be the sample mean of Y/n_i, v_i its sample variance with divisor m−1 and h_i = p_i(1−p_i) + v_i/m. Estimate rho as the sum of (v_i − h_i/n_i) divided by the sum of h_i(1−1/n_i), with zero for a zero denominator and clipping to [0,1]. This matches the within-scenario second moment, using h_i to estimate the population mean times its complement without the finite-sample downward bias under iid sessions. The beta-binomial uses shapes p(1/rho−1) and (1−p)(1/rho−1). Use binomial and all-or-none limits at rho zero and one respectively.
3. Mix the binomial with an all-or-none shock of mass rho, using the same fitted rho. The shock returns n with probability p and zero otherwise. This matches the beta-binomial's first two moments.
4. Use the empirical distribution of the ten calibration counts. In cold mode give equal mass to every eligible same-variant training scenario, then equal mass to its sessions. Map a source fraction f to the two integers bracketing nf with linear weights preserving expectation (point mass at an integer).
5. Mix the empirical and binomial laws with equal weights.

## Evaluation

Average squared CDF errors at thresholds 0 through n−1 to obtain normalized RPS. For the strict event 2Y < n, report Brier score, mean predicted and observed risks, and calibration in the large (predicted minus observed). Report reliability by five equal probability bins, left-closed with one included in the last. Within a scenario average available test sessions equally. Within each model and formation weight eligible scenarios equally, then weight the four models equally. For bins condition those weights on bin membership. Give raw denominators.

For the secondary decision evaluation use only matched test epochs in each model and scenario with forecasts for both formations. Exclude and list unmatched keys. Choose the formation with smaller forecast event risk, favoring coordinator within 1e−12. Score the observed event loss of the selected formation on matched epochs. Regret subtracts the smaller of the two observed event rates in that same model and scenario on those epochs. This hindsight comparator has a selection advantage. Also score always choosing each formation. Use the same averaging as above. These are descriptive policy comparisons without a causal interpretation.

Report paired differences from binomial for RPS, Brier score and decision regret, including model-specific results. For descriptive 95% intervals draw 10,000 bootstrap samples of 12 mechanisms with replacement from their lexicographic ordering using NumPy Generator(PCG64(20261226)). Use the same draws for all comparisons and models. Keep both variants and all associated models and formations together, recompute weighted averages and use linear 2.5 and 97.5 percentiles. Omit and count draws with undefined denominators. Hold forecasts fixed. Training sets overlap and the 12 mechanisms are a small fixed benchmark. Interpret these intervals as sensitivity to benchmark composition. No multiple-comparison or population inference is planned.

Check data keys, disjoint training and evaluation, PMF normalization, common means, matched second moments, strict event thresholds, and paired loss and regret identities. Record execution issues and any amendments separately from this frozen text.
