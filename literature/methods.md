# Joint completion risk | Methods evidence

Independent idea review, 26 December 2026 UTC. All web records accessed on that date. Only the brief, assigned design and public literature informed this review. No task data, code or traces were inspected. The published benchmark results were visible in the preprint. No inference about newly reconstructed outcomes follows from them.

## Search record

Targeted search in the web research tool. Fifteen distinct search batches used 18 exact query strings and returned 215 result entries before deduplication. These are search hits, including mirrors, snippets and multiple pages from one paper. The first batch returned one pooled list. A repeat retrieval of that batch for display counts once. Direct opens, follow-up passage searches and alternate copies are excluded from hit counts. This is a purposive evidence review. Ten distinct works were retained. Eight supplied full-text passages on methods and results or proofs (M1–M8), one supplied definitions (M9) and one was read only in abstract (M10). No claim of exhaustive coverage or priority.

| Batch | Hits | Exact search text |
|---|---|---|
| 1 | 21 | Q1a `variance ratio species association independent columns permutation fixed margins presence absence Schluter test permutation full article`<br>Q1b `common cause software failures independently developed versions Knight Leveson experiment pdf empirical reliability coincident failures`<br>Q1c `permutation null model species richness fixed column sums equiprobable sites variance ratio synchrony community matrix full paper`<br>Q1d `exact permutation random permutations Hemerik Goeman full text exchangeability p values` |
| 2 | 18 | `"An Experimental Evaluation of the Assumption of Independence" Knight Leveson 1986 PDF NASA MIT` |
| 3 | 16 | `"Exact testing with random permutations" Hemerik Goeman PMC` |
| 4 | 14 | `"Arita" "species" global ecology biogeography 2011 variance ratio presence absence site species covariance` |
| 5 | 7 | `site:ntrs.nasa.gov "Coincident failures" Knight Leveson experiment 27 versions statistical independence software` |
| 6 | 13 | `common cause failure correlation software reliability shared difficulty multiple systems experiment empirical correlated errors AI models same questions failure dependence` |
| 7 | 16 | `"bootstrap" percentile interval small samples coverage Hesterberg bootstrap teaching small n` |
| 8 | 13 | `AOS-Bench agents workload repeated runs medium completion policies verifier joint failure delivery` |
| 9 | 14 | `"correlated errors" language models "independence" reliability failure ensemble shared difficulty NeurIPS ICLR` |
| 10 | 13 | `permutation blocks exchangeability Winkler multi-level block permutation PMC correlated observations independent data dependence` |
| 11 | 16 | `site:ntrs.nasa.gov coincident failures software multiversion 19900014642 report NASA fault tolerance software diversity 1990` |
| 12 | 13 | `site:nrc.gov common-cause failure event shared cause coupling event common cause failure database NUREG guidelines definition` |
| 13 | 14 | `"coupling factor" common cause failure event definition "cause" INL common cause model CCF guideline filetype:pdf` |
| 14 | 14 | `ICML ICLR NeurIPS 2025 "Correlated Errors" LLM "mistakes" model similarity error consistency benchmark shared blind spots AI monoculture empirical study paper` |
| 15 | 13 | `site:aclanthology.org language model error dependence mistakes same questions correlated agreement chance model similarity shared benchmark reliability` |

## Closest precedents

**M1 · Q1, Q4 · Direct match to statistic and randomization.** Héctor T. Arita, Andrés Christen, Pilar Rodríguez and Jorge Soberón, [The presence–absence matrix reloaded](https://onlinelibrary.wiley.com/doi/10.1111/j.1466-8238.2011.00662.x), *Global Ecology and Biogeography* (2012), DOI 10.1111/j.1466-8238.2011.00662.x. [UNAM manuscript](https://www.oikos.unam.mx/macroecologia/ArticulosArita/GlobalEcolBiog2011.pdf) under variance partitioning, equations 3–4 and following site ratio, then pp. 17–19. Compare the [journal article](https://onlinelibrary.wiley.com/doi/full/10.1111/j.1466-8238.2011.00662.x), Table 1 and Figs. 3–4. They divide the variance of row totals by summed column variances and permute binary values separately within each column. For central Mexico the site ratio averaged 0.998 over 1,000 shuffles versus 24.08 observed. In the transposed analysis, preserving spatial cohesion changes the species comparison from below the empirical value to above it. This is a direct precedent for the proposed within-cell comparison and a warning about the choice of null. Dividing both terms by squared workload size preserves this ratio. The possible contribution is a measurement of repeat-level concentration in shared agent sessions, with direct delivery-floor consequences tested separately.

**M2 · Q5, Q11 · Shared failures and alternative mechanisms.** Dave E. Eckhardt Jr. et al., [An Experimental Evaluation of Software Redundancy as a Strategy for Improving Reliability](https://ntrs.nasa.gov/api/citations/19900014642/downloads/19900014642.pdf), NASA TM-102613 (May 1990), NTRS 19900014642. Sections II–III define majority failure and compare reliability with an independence model across six operating conditions. Section IV, Table 1, the fault analysis and Figs. 2–4 examine 20 versions on 920,746 tests. Seven versions had zero observed failures. Coincident failures occurred even for logically unrelated faults under specific inputs. Distinct triggers, scoring constraints and shared environments can generate similar patterns of joint loss. The report studies redundant implementations on one input. Here the outcomes belong to different tasks sharing one session.

**M3 · Q1, Q2 · Operational reliability.** John C. Knight and Nancy G. Leveson, [An Experimental Evaluation of the Assumption of Independence in Multiversion Programming](https://doi.org/10.1109/TSE.1986.6312924), *IEEE Transactions on Software Engineering* (1986), [bibliographic record](https://dblp.org/rec/journals/tse/KnightL86.html), [accessible manuscript](https://www.academia.edu/12829387/An_experimental_evaluation_of_the_assumption_of_independence_in_multiversion_programming), §§2, 4–6. The authors generated a million common test inputs for 27 versions and estimated the probability of at least two failures from the individual rates. The observed 1,255 such inputs far exceeded that prediction. They investigated causes separately. Their large-sample normal approximation does not transfer to three repeats.

## Inference and evaluation

**M4 · Q1, Q3 · Random permutations.** Jesse Hemerik and Jelle Goeman, [Exact testing with random permutations](https://pmc.ncbi.nlm.nih.gov/articles/PMC6405018/pdf/), *TEST* 27 (2018), DOI 10.1007/s11749-017-0571-1. Definition 1 and Eq. 1 specify invariance of the joint transformed statistic vector. Section 3.3, Definition 2, Theorem 2 and §3.4 Eq. 6 justify an identity plus uniform independent draws and inclusive upper-tail counts. Ties can make this conservative. A zero sum of covariances alone cannot justify the transformation group.

**M5 · Q10 · Cross-cell dependence.** Anderson M. Winkler et al., [Multi-level block permutation](https://doi.org/10.1016/j.neuroimage.2015.05.092), *NeuroImage* 123 (2015), [article PDF](https://orbi.uliege.be/bitstream/2268/210173/1/Winkler%20et%20al.%20-%202015%20-%20Multi-level%20block%20permutation.pdf). Exchangeability trees in Figs. 5–8 and simulation results in Table 3 show that ignoring dependence can inflate false positives. The authors used restrictions matching their simulated dependence. For this study, synchronize shuffles only when the batch or repeat mapping and its invariance are defensible. Matching repeat numbers alone is insufficient.

**M6 · Q7 · Small samples.** Tim Hesterberg, [What Teachers Should Know about the Bootstrap](https://www.amstat.org/docs/default-source/amstat-documents/edu-resamplingundergradcurriculum.pdf), 19 November 2014 manuscript, §§3.2, 5.2–5.3 and Table 5. Even for simple means, a small empirical sample can produce intervals too narrow for nominal coverage. This provides a caution, with no calibration established for this specific ratio.

**M7 · Q8 · Study design.** Erle Zhu et al., [AOS-Bench](https://arxiv.org/pdf/2610.33178), 2026 preprint, arXiv 2610.33178. Section 3.1 and Table 2 give the first three eligible repeats, 87 scored medium slots and 79 heavy slots, memory-based credit truncation and incomplete GPT medium coverage (27/30). Section 5 explicitly limits inference at ten medium and five heavy workloads. Twenty-two of 29 scored medium variants recur in heavy. Appendix B retains paired repeats within workload and aggregates before taking ratios. Appendix J and Fig. 15 distinguish loss of credit after a sampled overrun from verified container termination. These facts call for an eligibility audit and sensitivity to the shared scoring rule. The paper alone cannot establish the released records' coverage.

**M8 · Q9, Q14 · Adjacent AI comparison.** Elliot Myunghoon Kim et al., [Correlated Errors in Large Language Models](https://proceedings.mlr.press/v267/kim25e.html), ICML 2025, PMLR 267, 30038–30066. [Author preprint](https://arxiv.org/pdf/2506.07962), §§3.1–3.2, Fig. 1. For pairs already wrong on a HELM question, the mean frequency of choosing the same wrong answer was 0.60 versus a uniform 1/3. Their unit is a model pair evaluated on common questions. Our unit is the joint outcome of different tasks within one repeated workload. The estimands differ.

## Definitions and history

**M9 · Q12, Q13.** A. Mosleh, D. M. Rasmuson and F. M. Marshall, [Guidelines on Modeling Common-Cause Failures in Probabilistic Risk Assessment](https://nrcoe.inl.gov/publicdocs/CCF/NUREGCR-5485_Guidelines%20on%20Modeling%20Common-Cause%20Failures%20in%20PRA.pdf), NUREG/CR-5485 (November 1998), §4.1.2. Common-cause attribution involves a mechanism connecting susceptible components. Use joint loss or co-occurrence unless evidence identifies that mechanism.

**M10 · Q1.** Dolph Schluter, [A Variance Test for Detecting Species Associations, with Some Example Applications](https://esajournals.onlinelibrary.wiley.com/doi/abs/10.2307/1938071), *Ecology* (1984), DOI 10.2307/1938071. The abstract explicitly defines the ratio and cautions against mechanism claims. Full-text access redirected to the abstract. M1 supplies the verified derivation and fixed-column procedure.

### Access notes

Publisher access was intermittent. The PMC PDF, institutional manuscripts and author preprints above were used where journal pages or proceedings assets were inaccessible. The KTH summary of Knight and Leveson was excluded as a substitute for the original. Several NRC pages and a Springer search hit about LLM ensembles were inaccessible. No results were taken from those pages.
