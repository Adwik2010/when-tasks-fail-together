# Evidence gate for the AOS-Bench reanalysis

Accessed 26 December 2026 UTC. This is a targeted search. [Agent methods and query record](related.md) and [statistical and reliability sources](methods.md) give individual full-text status, references, methods, findings, counterexamples and queries. [Publication conventions and policy checks](venue.md) are separate. The core comparison set is defined below. Other papers in the search notes supply corroboration and technical checks.

## Principal prior result

Zhu, Zhang, Hu, Su and Wang, [AOS-Bench](https://arxiv.org/abs/2610.33178), arXiv:2610.33178. The latest listed version is [v2, 27 October 2026](https://arxiv.org/pdf/2610.33178v2). Page-by-page text extraction with pypdf of [v1](https://arxiv.org/pdf/2610.33178v1) and the latest PDF found only the date and version line changed. The [authors' site](https://aos-bench.github.io/) separately hosts an [11 November pre-rebuttal manuscript](https://aos-bench.github.io/assets/paper.pdf) at d9e71fa40af05e327c61a0920dae9d4a5482e10b. Its digest matches [release metadata](https://aos-bench.github.io/assets/release.json). Its §4.2 adds associations between foreground execution share and reward, coverage and delays, centered within workload. The [aggregate table](https://aos-bench.github.io/assets/results.json) is a comparator. These versions share data.

| Location in v2 | Evidence and consequence |
|---|---|
| §2.3, pp. 4–5 and B, pp. 15–16 | Mean verified reward includes fractions. Keep unclaimed and unfinished slots with valid verification. Average repeats inside workloads. Throughput has a different denominator. |
| §3, Tables 1–2 and Fig. 5 | Target three clean repeats. Compare against 87 and 79 eligible slots per complete set of workloads. Individual capability uses task and hash. Medium has no identical siblings. Heavy reuse can reward a second verifier for the first artifact. |
| §4, Table 3, Figs. 6–9 | Native, solver dispatch, guidance and burst alter intake and means. Kimi’s 30, 6, 30 are reported completion counts for a single workload. This is direct evidence of variability. |
| §5, pp. 9–10 | The shared sandbox, prompt and opportunities change jointly. Ten and five clusters are few. Twenty-two of 29 medium variants reappear in heavy. |
| C.1–C.2, pp. 16–17 | Eleven excluded IDs including ten false-zero tasks. The oracle failure overlaps that set. A separate judge is broken. Two tasks can compete for the same final path in five medium workloads. The paper already measures zero simultaneous passes for these pairs. It counts 36 unhealthy attempts in a broader job inventory. |
| D, pp. 17–19 | Intake variability and the association of claims with reward are prior evidence, including GLM repeats of 20, 8 and 8 claims. |
| H, pp. 21–24 | Deployed time limits, shared services and some direct routes, per-harness differences, and one Codex image missing three streams. Recorded memory above allocation is a scoring convention. |
| J, pp. 25–27 | Terminal states, resource bottlenecks and false self-reports are documented. Workload bootstrap contrasts for serial vs native concern verified *shares*. |

The earlier analyses examine some specific joint failures, raw repeated counts, and trial-level associations. No pooled workload variance decomposition or distribution of verified deliveries against a within-cell fixed-task-margin shuffle was located in either paper lineage. The contribution here is a retrospective empirical application, with a replication check of published reward means. Arita et al. already use the binary matrix statistic and randomization (M1). The columns' repeatability and the dispersion of their sum are established quantities. The question here is their difference for tasks sharing a recorded execution. The application cannot establish priority, an agent-only cause, or a general scheduling law.

## Release and implementation search

The [dataset card](https://huggingface.co/datasets/AOS-Bench/AOS-Bench-Trajectories-v2/blob/cc35ed6f5e637c165568e5ecdffae2c8458f047d/README.md) describes full-clean selection, redaction and post-phase background work. Its latest listed commit added the arXiv reference. No authoritative mapping from every archived or earlier version to this release was found. The [framework](https://github.com/AOS-Bench/AOS-Bench/tree/d82c1d44c903b895b45b9f96a1358664f453c69a) is a snapshot. The current harness shuts down processes and enforces memory differently. [Task definitions](https://github.com/AOS-Bench/AOS-Bench-Task/tree/4ca28c04172c51018f59dc220f7826a251f5071e) separate individual and workload packaging. Record-level pins and lengths are in the data manifest.

Read the framework README reproduction section, verifier/runner.py (_read_reward precedence), traj_analysis/paired.py (task_rewards, compare, repeat_spread), loader.py (load_trial and parse_cgroup_tsv), metrics.py (cpu_util_series), health.py (classify), and scripts/data/audit_v1_0_trajectories.py (audit_trial). Paths below aos_bench except scripts. The task map in verifier/reward.json is authoritative. The generic audit's terminal-status criterion differs from the published inclusion filter. The general analysis module groups by task identifiers and uses a sign test. No end-to-end Table 2 scorer specifying R2 timestamp interpolation was located in the pinned tree. The metrics code warns about the attribution of above-limit samples. Follow the paper's scoring interpretation and avoid calling those samples confirmed kernel kills.

## Additional exact queries

Web search, including GitHub and OpenReview, used these queries. Results led to the paper, homepage, official repository, framework documents and mirrors. No direct replication surfaced.

- `"AOS-Bench" task marginal permutation variance agent covariance replication`
- `"AOS-Bench" agent workload reliability correlation Github Poisson binomial`
- `"AOS-Bench" "R2" memory scoring code "reward" replication site:github.com`
- `AOS-Bench task marginal permutation variance`
- `site:github.com "AOS-Bench" reproduction score.py 2610.33178 trajectories`
- `site:semanticscholar.org "AOS-Bench" workload task variance failure`
- `site:openalex.org "agent" LLM correlated failures workload shared scheduling benchmark`
- `site:openreview.net "AOS-Bench" agents execution policy variance`
- `site:github.com "AOS-Bench" trajectories data variance permutation reliability "failure"`

The [OpenAlex search](https://api.openalex.org/works?search=AOS-Bench%20LLM%20workload&per-page=10) returned AOS-Bench first with unrelated hits in the same result. Semantic Scholar API query `AOS-Bench workload correlated failures` returned HTTP 429. Coverage of unpublished work and unindexed implementations is limited.


## Count and decision before scoring

The core set of 12 full methods and results readings consists of AOS-Bench (its versions count once), the eight main texts numbered in the agent notes, and M1, M2 and M4 in the methods notes. M4 contributes theory and proofs. Additional targeted checks and supporting methodological readings are logged separately. Reviewers worked in parallel during the first ten minutes. The prior-art search supports a secondary application with a replication component for published means. The statistical machinery and the existence of some correlated failures are already known. No observed workload outcome matrix was opened for this decision.
