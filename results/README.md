# Python study outputs

| Path | Contents |
| --- | --- |
| [tables/selected-summary.csv](tables/selected-summary.csv) | Test scores averaged over four real-data masks |
| [metrics/validation.csv](metrics/validation.csv) | All candidate validation scores and elapsed times, with scenario and seed |
| [metrics/test.csv](metrics/test.csv) | Real-data test scores for selected and prespecified secondary fits |
| [metrics/selected-test.csv](metrics/selected-test.csv) | The six validation-selected strategies per real split |
| [metrics/simulation-test.csv](metrics/simulation-test.csv) | Results for the eight synthetic graphs |
| [metrics/calibration.csv](metrics/calibration.csv) | First-split probability bins, observed test fractions and counts |
| [tables/eda.csv](tables/eda.csv) | Full graph summaries, assortativity, and locale contrast |
| [tables/memberships.csv](tables/memberships.csv) | Partition agreement and assignment uncertainty |
| [tables/block.csv](tables/block.csv) | Mean predicted probabilities by representative block pair |
| [diagnostics/gof.csv](diagnostics/gof.csv) | Statistics for the first-split unconditional networks |
| [diagnostics/mcmc.csv](diagnostics/mcmc.csv) | Posterior summaries, rank-normalized split R-hat and effective sample sizes |
| [diagnostics/chain-traces.csv](diagnostics/chain-traces.csv) | First-split scalar posterior draws |
| [diagnostics/coefficients.csv](diagnostics/coefficients.csv) | Frequentist ERGM and plug-in SBM coefficient summaries |
| [diagnostics/ergm-path.csv](diagnostics/ergm-path.csv) | Penalized observed-score iterations and simulated densities |
| [diagnostics/fit-status.csv](diagnostics/fit-status.csv) | Per-fit optimizer and simulation diagnostics |
| [diagnostics/longer-chain-metrics.csv](diagnostics/longer-chain-metrics.csv) | Two larger-budget AME refits on the first split |
| [diagnostics/environment.txt](diagnostics/environment.txt) | Python environment and source fingerprint |
| [figures/](figures/) | PDF and PNG figures |

The selected row for each family and information regime minimizes validation log loss. Test scores are evaluated on a shared mask within each split. The longer-chain checks reuse the first mask for computational sensitivity. Generated TeX fragments under tables are inputs to the paper.

