# How to read the estimates

[Overview](../README.md) · [Reproduction](reproduce.md)

## Task outcomes and shared sessions

A cell fixes the system, policy, workload, limits and input configuration. Each matrix has one row per repeat and one column per eligible task slot. A success means full verified credit. A completion report alone earns no credit. Missing evidence and uncertain memory corrections are tracked separately from ordinary failed attempts.

Let $Y_{ri}$ be the outcome of slot $i$ in repeat $r$, and let $S_r$ be the fraction of the $n$ slots completed. With sample variance and covariance across repeats, the excess variance is

$$
\Delta = \operatorname{Var}(S) - \frac{1}{n^2}\sum_i\operatorname{Var}(Y_i)
= \frac{2}{n^2}\sum_{i<j}\operatorname{Cov}(Y_i,Y_j).
$$

[The scorer](../study/compute.py) evaluates both expressions. The study averages the variance components with equal weight for each system and equal weight for each included workload within that system. The reported ratio divides the averaged components. This weighting explains why the recorded 23 misses in 102 sessions yield a 20% weighted shortfall rate.

The native medium sample contains 34 complete cells with three repeats each. The [analysis plan](../LOCK.md) fixes the comparison and the 1.5× operating threshold. Ten thousand randomizations shuffle each column separately within its own cell. A Poisson-binomial calculation gives the fitted probability of finishing fewer than half the tasks in a single shuffled row. The same records supply those task probabilities, so this comparison is retrospective.

Forty-three of the 45 workload pairs share tasks. Execution periods overlap as well. These features limit interpretations of the pooled shuffle test and the workload bootstrap. Final verifier scores can include work performed after the agent phase. They cannot reconstruct the exact deadline state.

## When only session totals are available

MAMUBench reports the count of urgent requests completed on each simulated morning. The [external analysis](../study/clinic.py) bounds the missing task contribution over all compatible binary assignments. Its variance ratios span 4.76–7.92 for coordinators and 1.02–2.99 for ordinary peer teams. These intervals describe possible allocations of the recorded successes. They are separate from sampling uncertainty. Calendar difficulty can change between epochs.

The [summary recovery analysis](../study/recovery.py) asks which decisions remain identifiable if only the first two moments survive. [Matched epochs](../pairing.py) give a second illustration. The separate miss counts permit 117–153 common misses across the 96 paired conditions. The observed alignment gives 131.

See the [external design](../EXTERNAL_LOCK.md) and [forecast design](../FORECAST_DESIGN.md) for the distinction between fixed and exploratory comparisons. The telecom analysis is a separate sensitivity check on linked components within a single task.

## Data sources and attribution

| Source | Pinned materials | Terms |
| --- | --- | --- |
| [AOS-Bench](https://arxiv.org/abs/2610.33178v2) | [Trajectories v2](https://huggingface.co/datasets/AOS-Bench/AOS-Bench-Trajectories-v2/tree/cc35ed6f5e637c165568e5ecdffae2c8458f047d) · [revision manifest](../data_manifest.json) | [Notice](../inputs/NOTICE.txt) |
| [MAMUBench](https://arxiv.org/abs/2610.00583v1) | [Clinic records](https://github.com/safety-research/MAMUBench/tree/b6c2f757133303d890a4b1fee508b3437cfb3617/eval/clinic) · [manifest](../inputs/clinic/manifest.json) | [License](../inputs/clinic/LICENSE) |
| [τ²-Bench](https://arxiv.org/abs/2506.07982v1) | [Evaluation records](https://github.com/sierra-research/tau2-bench/tree/37199f36924c8896f5e048360691f8476cd89ba1/data/tau2/results/final) · [sources](../inputs/telecom/sources.json) | [License](../inputs/telecom/LICENSE.txt) |

OpenAI Codex and associated AI agents contributed to literature review, mathematical derivations, implementation, analysis, checks, figures and writing. The empirical outcomes come from the cited benchmark releases. Synthetic fixtures test the software only. The checks share upstream evidence and cannot establish that the original verifiers were error-free.
