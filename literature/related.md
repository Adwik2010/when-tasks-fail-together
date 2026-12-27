# Joint delivery risk in AOS-Bench • literature notes

**Search date 2026-12-26 UTC.** Independent reading of the brief and public sources. No local evidence, run records, or manuscript were consulted. The search targeted competing explanations and prior use of the same estimand. Coverage is selective, including recent preprints. Eight distinct non-AOS studies were read through their main methods and results. This count covers the five assigned studies and three additional studies, including one on evaluation budgets. It excludes repeat versions, appendix-only checks, source-paper checks, venue records and other targeted reading below. Reported empirical numbers are the authors' results.

**What remains open.** The variance ratio and the binary conditional randomization both have direct precedents. Agent evaluations already measure repeated-task consistency, score dispersion, joint completion and correlated errors. I found no reviewed study carrying out this exact within-workload comparison for repeated AOS-Bench runs. A defensible contribution would quantify the discrepancy for this release and show whether it changes an explicit minimum-delivery decision. The search cannot establish universal priority.

## Eight main-text readings

1. **Rabanser et al., Towards a Science of AI Agent Reliability.** [ICML 2026 record](https://proceedings.mlr.press/v306/rabanser26a.html) and [arXiv v3, Table 2 and §§3–4](https://arxiv.org/html/2602.16666v3). In v3, 15 models receive five runs per task on 165 GAIA validation items and 26 verified τ-bench airline items. The study separates consistency, robustness, predictability and safety. Recent gains in one dimension do not carry across all four. Figure 6 shows sensitivity to cleaning, particularly for predictability. The outcome statistic depends only on task success proportions, so it survives any reshuffling of runs within a task. **Implication** — treat individual reliability as prior work, freeze grader eligibility and use the v3 formula. [Version 1](https://arxiv.org/html/2602.16666v1) used a different normalization and 14 models.

2. **Bjarnason, Silva and Monperrus, On Randomness in Agentic Evals.** [arXiv v3, §§2–3, eqs. 2–3, Table 1 and Figure 1](https://arxiv.org/html/2602.07150v3). The authors ran 500 SWE-bench Verified tasks ten times per configuration across three models, two scaffolds and two temperature regimes. Single-run scores span ranges of 2.2–6.0 percentage points. Dispersion persists at temperature zero. They give run-level resolution rate dispersion and all-of-k versus any-of-k results. **Implication** — both ingredients of a binary variance comparison are established. Their separate issue evaluations do not define an adaptive queue in which tasks compete for a session budget. Search identified a [workshop PDF](https://openreview.net/pdf?id=UFukKhqCpr), but direct access hit an OpenReview challenge. The reading used arXiv.

3. **Yao et al., τ-bench.** [ICLR 2025 proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/file/1b126cc38b8638e07bef37e7b2bb72bf-Paper-Conference.pdf) and [arXiv v1, §§3–5, Tables 1–2 and Figure 4](https://arxiv.org/html/2406.12045v1). A simulated customer, API calls and final-state checks yield a binary episode outcome. In retail, GPT-4o function calling scores 61.2% on individual trials and below 25% on all eight. The unbiased all-of-k statistic averages combinations within a task. **Implication** — all-of-k at the same task is invariant to how different tasks' successes align in sessions. Distinguish an interaction containing several requests from a queue of individually scored jobs.

4. **Zeng et al., Async-RBench.** [arXiv v1 preprint, §§3–4, Tables 3–4 and limitations](https://arxiv.org/html/2610.32429v1). Nine systems process 200 tasks three times per mode. A controller regulates concurrent subagent reports. Each task has one designated event, separately scored for replanning. Mean task success moves from 29.7% batched to 26.0% asynchronous. The modes regenerate subagent responses and the authors caution against causal readings of example differences. **Implication** — asynchronous dependence and missed integration already have direct evidence. Timing in observed runs can diagnose a pattern but cannot isolate an ordering effect.

5. **Gupta, ReliabilityBench.** [arXiv v1 preprint, §§3–5 and §6.2, Tables 5–9](https://arxiv.org/html/2601.06112v1). Twenty synthetic tasks, two models and two architectures are studied under description changes and injected tool faults, with two trials per configuration. The reported Gemini column drops from 96.88% at baseline perturbation to 88.12% at the highest tested perturbation. Rate limits perform worst among the ablations. **Implication** — shared disruptions can mimic agent-level instability. This experiment varies stressors explicitly. Observational covariance has many possible causes. Two trials per condition give little information about rare outcomes.

6. **Shi et al., AsyncTool.** [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.982/) and [arXiv v3, §§2–3, Table 1, Appendix B.1](https://arxiv.org/html/2605.27995v3). The authors compose 712 dual and triple task bundles from 358 validated inputs and compare 19 models under delayed tool responses. They evaluate steps, individual subtasks and joint completion. GPT-4.1 scores 67.14% on subtask accuracy and 38.06% overall. **Implication** — joint scoring is already established. A lower all-success rate follows even from independent outcomes. The published gap alone does not diagnose covariance. Use an explicit comparison preserving the task difficulty profile in each workload.

7. **Zou et al., ToolSched.** [arXiv v1 preprint, §§3–4, Tables 1–3](https://arxiv.org/html/2611.05269v1). Concurrent agents on a single resource-constrained host schedule shell commands using estimated demands, resource measurements and recovery. Fourteen of 89 Terminal Bench tasks were excluded for exceeding the time limit. Of the remaining 75, the unscheduled condition passed 64, while static reservation and ToolSched both passed 75, at different costs in elapsed time. **Implication** — direct precedent for resource contention and shared-host delivery. The selected frame and aggregate totals do not measure fixed-workload repeat alignment. Preserve never-claimed and timed-out eligible jobs in the denominator.

8. **Durai et al., The Noise Floor of Agent Evaluation.** [Preprints.org v1, explicitly unreviewed, §§3–5, §7 and Appendix A.1–A.3](https://www.preprints.org/manuscript/202610.0961/v1). The study compares 20 repetitions of live generation, temperature zero and replay on 164 HumanEval+ and 200 MBPP+ tasks. Mean within-task variance in the primary stack falls from 0.0301 and 0.0142 under live requests to 0 and 0.0010 under replay. The paper's fixed-task budget approximation omits covariance across tasks and repetitions, which it explicitly acknowledges. **Implication** — their single-run variance component equals the proposed reference. A shared workload is one setting where the omitted term can be measured. Their short generation pipeline and task resampling serve a different question from clustered session inference.

## Targeted checks that narrow the novelty claim

- **Direct method antecedent.** [Gotelli and Rohde, Ecology Letters 5, pp. 89–90, 2002](https://www.uvm.edu/~ngotelli/manuscriptpdfs/EcologyLetters5p86.pdf) use the variance of totals divided by the sum of component variances and a fixed–equiprobable randomization. Transpose their binary table and map species to tasks and hosts to runs. Their null independently reallocates each species' incidences and lets the host totals vary. They use 5,000 synthetic matrices and note that fixing both totals makes the ratio invariant. See also [Schluter, 1984, bibliographic record and abstract](https://esajournals.onlinelibrary.wiley.com/doi/10.2307/1938071) and the [EcoSim co-occurrence documentation, V-ratio and column constraints](https://esapubs.org/archive/ecol/E081/022/EcoSim%20Help/CoOccur/CoOccurrence.htm). This precedent covers the binary method, including risk of cancellation among opposing covariances. Exact enumeration or a different computation can still be useful.
- **Direct co-failure evidence.** [Bhardwaj, Singh and Bhardwaj, Agent Behavioral Contracts II, arXiv v1, §§10.1–10.2 and §§10.6–10.9](https://arxiv.org/html/2608.12895v1). Their three primary two-role handoff arms total 18,000 missions. For the same-model arm, both fail on 2,177/6,000 missions (36.3%, compared with a product baseline of 14.6%). The reported 90% overlap conditions on at least one failure. The full vendor-ordering hypothesis fails. This is dependence between roles on one mission. Section 10.7 already uses a 1.5 design effect in a sensitivity check for **serial** dependence across missions. That numerical coincidence supplies no universal tolerance for concurrent job delivery.
- **Coding-agent conditional tests.** [Pan et al., HarnessTax, arXiv v1, Appendix G.3](https://arxiv.org/html/2612.05657v1). The task-by-harness interaction test compares excess dispersion to a null fixing both task and harness pass totals and checks split replications. This is a close test-design precedent. Session totals here must remain free to vary. A within-system split or shuffled check can catch spurious findings.
- **A similar metric name.** [Khanal et al., Beyond pass@1, arXiv v1, §3.3, Definition 4](https://arxiv.org/html/2603.29231v1) use a variance amplification factor comparing the across-task dispersion of long and short duration groups. Define the proposed numerator, denominator and unit directly.
- **Existing AOS evidence.** [Zhu et al., AOS-Bench, arXiv v2, §§2.3, 3.1–3.2, 4.3 and Appendices B–D and H](https://arxiv.org/html/2610.33178v2) already report unstable intake and shared-resource scoring. Figure 7 gives completion counts 30, 6 and 30 for Kimi-K3 on one stress case. The scored rates can include fractional credit. Figure 14 separates reported completion, full verification and the post-memory adjustment. Appendix C.1 identifies mutually exclusive output checks in five of ten medium workloads, with zero simultaneous passes in 75 trials. Negative covariance from these checks can hide positive covariance elsewhere. The post-overrun zero rule can create positive alignment. Separate these sensitivities, show coverage against the 87 medium and 79 heavy scored slots and account for the missing GPT medium workload. Public paper figures describe the source design only.

## Algebra linking the studies

For a complete binary matrix with **m** task slots and **r** repeated runs, let **A** denote mean pass@1, **B** the unbiased all-of-two pass estimate in τ-bench, and **C** the v3 Rabanser outcome consistency. For slot success count **c**, subtracting c(c−1)/[r(r−1)] from c/r gives its sample variance. Consequently

```text
sum of slot sample variances / m² = (A − B)/m = r(1 − C)/[4m(r − 1)].
```

This is a derivation from the cited definitions. All three expressions lose the joint alignment. With fractional credit, use sample variances directly and shuffle each task's complete vector. A Poisson-binomial shortfall reference applies only to binary outcomes. Under permutations, different runs share the same finite task marginals, so one run's reference law cannot be exponentiated or treated as independent trials for the entire sample.

## Search log

36 distinct search strings. Repeated calls, direct opens and within-paper text searches are excluded from that number. Queries ran on the date above. Material conclusions use the linked primary text. Discovery coverage includes indexed pages from both OpenAlex and Semantic Scholar. Direct [OpenAlex API query](https://api.openalex.org/works?search=LLM%20agent%20shared%20workload%20correlated%20failures&per-page=5) and [Semantic Scholar API query](https://api.semanticscholar.org/graph/v1/paper/search?query=LLM%20agent%20shared%20workloads&limit=5) both returned tool errors. No exhaustive API coverage is claimed. The [Gotelli 2000 PDF mirror](https://ecoevol.ufg.br/adrimelo/div/Gotelli2000-NullModels.pdf) failed to open. The 2002 paper and EcoSim documentation independently exposed the relevant algorithm.

### General web, sent first as a group and then individually

- `LLM agent shared workload correlated failures`
- `co-failure simultaneous agent tasks conditional covariance`
- `agent workload tail risk Poisson binomial`
- `multi-agent scheduling failure dependence`

The four requested strings retrieved AOS-Bench, work on co-failing agents, and many unrelated scheduling or actuarial records. The second query led via a [secondary note](https://wtk-uplink.dev/blog/two-passing-roles-can-still-fail-together/) to the Bhardwaj paper checked directly above.

### arXiv full-text discovery via the literature index

- `LLM agents multitasking scheduling simultaneous tasks streams shared resources work queue`
- `LLM agents correlated errors failure correlation joint probability task-level failures`
- `agentic benchmarks variance repeat runs task covariance overdispersion Poisson binomial`
- `LLM agents multitask concurrent workflows task interference scheduling benchmark`

Leads included AsyncTool, ToolSched, PeakBench and Beyond pass@1. Rewritten discovery snippets served only to locate originals.

### Index and proceedings discovery through domain-filtered web search

- `site:semanticscholar.org LLM agents concurrent multitasking scheduling shared resources benchmark`
- `site:openalex.org reliability LLM agent evaluation repeated failures`
- `site:aclanthology.org 2026 multitasking agents concurrent benchmark asynchronous tasks agent scheduling`
- `site:proceedings.mlr.press reliability benchmark LLM agent multitasking scheduling failures 2026`
- `site:openreview.net ICLR 2026 concurrent tasks multi task LLM agents benchmark scheduling`

The [OpenAlex record](https://openalex.org/works/W4415336032) covers general benchmark repetitions. Semantic Scholar indexed PDFs yielded scheduling leads. ACL Anthology and PMLR confirmed AsyncTool and Rabanser et al. OpenReview results included submissions, so a search hit alone did not establish acceptance.

### arXiv domain search

- `site:arxiv.org benchmark "concurrent tasks" LLM multitasking shared environment task completion deadlines`
- `site:arxiv.org "agent" "Poisson-binomial" LLM evaluation repeated samples variance covariance`
- `site:arxiv.org "cross-task" "correlated failures" agent benchmark repeated runs`
- `site:arxiv.org "AOS-Bench" agent benchmark workload reliability variance`
- `site:arxiv.org LLM agent concurrent multiple tasks workload reliability "task interference" degradation`

The Poisson-binomial and cross-task correlated-failures queries returned no results. The AOS query returned the source paper. Other hits concerned switching or unrelated topics.

### Workload and covariance searches

- `"AOS-Bench" workloads concurrent scheduling agents`
- `"correlated failures" "agents" task benchmark independent agent evaluation errors`
- `"agent" "cross-task covariance" evaluation scores LLM runs variance`
- `multiple task streams benchmark asynchronous resource contention LLM multitasking autonomous agent demanding workload benchmark`
- `multi-task agent simultaneous overlapping tasks deadline success benchmark concurrent tasks`

The covariance search located Durai et al. The task-stream searches returned asynchronous tool and scheduling benchmarks. AOS results included project pages and mirrors.

### Prior statistical methods

- `variance ratio VR test species association permute fixed occurrence frequency Schluter variance sum Gotelli codistribution`
- `"variance ratio" Schluter "fixed" null model variance species occurrence permutations independent variance covariance`
- `test independence dichotomous items observed score variance conditional marginals permutation score reliability Cronbach alpha permutation exact test binary items`
- `LLM benchmark evaluation inter-item correlation variance ratio Kuder Richardson pass rate dependency task scores variance over runs`

The co-occurrence searches located an exact analogue of the binary statistic and permutation in Gotelli and Rohde. Psychometric results were background leads.

### Publication checks

- `"On Randomness in Agentic Evals" conference publication 2026`
- `"A Benchmark for Tool-Agent-User Interaction in Real-World Domains" ICLR 2025 proceedings τ bench`
- `"ReliabilityBench: Evaluating LLM Agent Reliability Under Production-Like Stress Conditions" conference 2026`
- `"Async-RBench" Benchmarking Asynchronous Task Execution Conference OpenReview`

The official ICLR proceedings confirmed τ-bench. Other venue status is qualified in the reading notes.

### Falsification searches

- `LLM agent benchmark "variance ratio" correlated failures independence joint success probability`
- `"design effect" "agent" task-level reliability correlated errors LLM evaluation across tasks`
- `LLM agents "co-failure" workload dependencies "tasks" simultaneous shared machine covariance`
- `"co-failure" agents tasks "permutation" models workload failures`
- `"agent" "fixed margins" failure correlation LLM task benchmark permutation tests`

Results included HarnessTax and source-clustered precision work. The matched papers use other units of association.
