# Reproduced study outputs

| Path | Contents |
| --- | --- |
| [tables/selected-summary.csv](tables/selected-summary.csv) | Test scores averaged over the four shared real-data masks after validation selection, with split-level SD for log loss |
| [metrics/validation.csv](metrics/validation.csv) | Every model attempt, eligibility status, validation scores and elapsed seconds |
| [metrics/test.csv](metrics/test.csv) | Test scores for the selected models and prespecified secondary comparisons |
| [metrics/calibration.csv](metrics/calibration.csv) | Probability bins, observed test fractions and counts |
| [metrics/simulation-test.csv](metrics/simulation-test.csv) | Synthetic test results by generator and graph |
| [tables/eda.csv](tables/eda.csv) | Observed graph summaries including components, triads, homophily and assortativity |
| [tables/memberships.csv](tables/memberships.csv) | Partition agreement, group counts and uncertainty summaries |
| [tables/block.csv](tables/block.csv) | Mean predicted probabilities by representative block pair |
| [tables/invariants.csv](tables/invariants.csv) | AME additive and multiplicative summaries on the first split |
| [diagnostics/gof.csv](diagnostics/gof.csv) | Statistics for the unconditional network replications on the first real split |
| [diagnostics/mcmc.csv](diagnostics/mcmc.csv) | Real-data Bayesian chain summaries and posterior Monte Carlo intervals |
| [diagnostics/ergm.csv](diagnostics/ergm.csv) | ERGM coefficient estimates and uncertainty, plus conditional plug-in role coefficients for SBM |
| [diagnostics/ergm-score-traces.csv](diagnostics/ergm-score-traces.csv) | Fixed-budget penalized ERGM score and simulated densities along the computing path |
| [diagnostics/fit-status.csv](diagnostics/fit-status.csv) | Warnings, failure messages and available convergence diagnostics |
| [diagnostics/environment.txt](diagnostics/environment.txt) | Software versions and source checksum |
| [figures/](figures/) | PDF and PNG figures for the paper and aggregate diagnostic visualizations |

The real test set is drawn independently of labels for each mask, within one recorded graph. The between-mask SD measures sensitivity to the masking design. Raw data and interim checkpoints are fetched or generated locally when rerunning the scripts.

The regularized ERGM uses a fixed numerical budget and the reported role coefficient uncertainty is a local curvature approximation when estimable. Bayesian intervals are summaries of finite chains. The AME four-chain follow-up uses the same first split for sensitivity and is separate from model selection. See the paper for the numerical limitations.

