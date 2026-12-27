# When Tasks Fail Together in Agent Workloads

**Do per-task success rates tell us how often an agent will miss a delivery target?** This repository measures how much the answer depends on which tasks ran together. It includes the Python analysis, compact public data extracts and results for [AOS-Bench](https://arxiv.org/abs/2610.33178v2) and [MAMUBench](https://arxiv.org/abs/2610.00583v1).

[Quick start](#quick-start) · [Primary results](reference/tables/primary.json) · [Methods and data](docs/methods.md) · [Reproduction guide](docs/reproduce.md)

## Same success rates, different delivery risk

Suppose an agent needs to complete five of nine tasks. In the recorded sessions on the left, it falls short once. Move four outcomes while keeping each task's success count fixed, and it falls short twice. Even the variance of the number completed stays the same.

![Three sessions with six, six and three successes beside a feasible rearrangement with four, seven and four. Both have identical column sums.](docs/paper_example.png)

Panel A shows a recorded DeepSeek workload. Panel B is a constructed alternative. Its purpose is to show what disappears when a benchmark drops session identifiers.

## Quick start

With Python 3.12, check the frozen inputs and recompute the primary estimates from the per-condition table. This takes a few seconds and uses only the standard library.

```sh
python reproduce.py --check
```

For the full analysis, use an isolated Python environment and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The full run rebuilds the scores, draws, figures and tables, checks matched clinic mornings and runs the tests. Allow a few minutes on a laptop. Once dependencies are installed, reproduction works offline on CPU without API keys or model calls.

## What the records show

| AOS-Bench · native medium workloads | Recorded | Independent reference |
| --- | ---: | ---: |
| Variance of the fraction earning full credit | 0.02377 | 0.01019 |
| Sessions below half credit, weighted | 20.00% | 14.54% |

The variance ratio was **2.33×** across 102 sessions and 891 task outcomes. The reference preserves each task's success count within its own system and workload. One workload contributed 66% of the excess. The 95% workload bootstrap range for the ratio was 1.23–3.49. Workloads share tasks, so this range describes sensitivity to the selection of workloads.

[Cell estimates](reference/tables/cells.csv) · [System summaries](reference/tables/systems.csv) · [Bootstrap results](reference/tables/bootstrap_summary.csv)

### The preferred design depends on the target

In MAMUBench, each design handled 1,920 simulated clinic mornings. Coordinators missed the half-service target less often than peer teams, **195 versus 364**. They also had more mornings with zero completed requests, **141 versus 29**. The two designs had different budgets.

![Coordinator minus team shortfalls by service target. At half service, two moments allow differences from minus 354 to plus 33 mornings. The recorded difference is minus 169.](docs/paper_recovery.png)

The shaded band covers the histories compatible with each condition's observed mean and variance. At half service, those summaries allow either design to win. The released counts settle the comparison.

[Clinic estimates](reference/tables/clinic_summary.csv) · [Threshold comparisons](reference/tables/recovery_floors.csv) · [Alternative histories](reference/tables/recovery_witness.csv)

## Repository guide

| Path | Contents |
| --- | --- |
| [study/](study/) | Scoring, statistical methods, figures and tests |
| [config/](config/) | Frozen analysis settings and random seeds |
| [inputs/](inputs/) | Numerical extracts, provenance and upstream license notices |
| [reference/](reference/) | Frozen results for comparison with a fresh run |
| [literature/](literature/) | Source checks and research notes |
| [pairing.py](pairing.py) | Standalone check of shared misses using matched epochs |

The original benchmark teams ran the agents. This is a secondary analysis of their released records. The comparisons describe the retained sessions and do not establish the cause of shared failures. See [methods, limitations and attribution](docs/methods.md) for details.
