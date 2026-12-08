# Technical and educational report

## What the models predict

The response is one binary value per unordered pair of people in the published Operation Infinito roster. A positive entry records at least one monitored co-attendance. The four masks emulate randomly missing entries within this roster. They preserve the distinction between an observed zero, a withheld dyad and the structurally excluded diagonal. Co-attendance at a single gathering can contribute many triangles, so observed closure reflects both the underlying interactions and the meeting projection. [Data and provenance](../data/README.md)

## Reading the results

<!-- study-results:start -->
Mean test log loss across 4 shared masks. Lower is better.

| Family | Topology only | Recorded leadership |
| --- | ---: | ---: |
| AME | 0.120 | 0.117 |
| SBM | 0.226 | 0.241 |
| ERGM | 0.446 | 0.453 |

AME achieved the lowest mean test log loss in both information regimes.
<!-- study-results:end -->

Use the validation scores to follow specification selection, then compare the selected test scores, calibration and simulated network summaries. Four masks of one graph measure sensitivity to masking. They supply no independent observations of four investigations. Class imbalance is reflected in the average precision and its no-information baseline, the held-out positive rate. A model can rank compatible pairs well while its simulated graphs still underestimate local closure. [Files and definitions](../results/README.md)

## The additive and multiplicative model

Hoff’s social relations model introduces shared sender and receiver effects. For a symmetric graph we use one node effect per endpoint. On the latent Gaussian scale, two dyads sharing a node have covariance equal to the node-effect variance in the additive-only model. The rank term adds a signed interaction uᵢᵀΛuⱼ. With standard Gaussian factor rows and a fixed diagonal Λ, the mean product of the three interactions on one triangle is tr(Λ³). This is one mechanism for higher-order dependence. [Hoff (2021)](https://doi.org/10.1214/19-STS757)

The sampler in [src/ame.py](../src/ame.py) draws a truncated normal score for each observed dyad. The prior precision and observed design give a jointly Gaussian update for fixed effects, nodal effects, and diagonal interaction weights. A node-level Gaussian update then samples each factor row using its observed incident pairs. The inverse-gamma conditional updates the nodal variance. The probit residual variance is fixed to one for identification. The posterior mean of the probit probability integrates over retained draws. The prior-sensitivity fit changes the leadership standard deviation from 2.5 to 0.25 while preserving the other priors. [Probit augmentation](https://doi.org/10.1080/01621459.1993.10476321)

The diagonal interaction weights can be positive or negative. Factor signs and permutations leave UΛUᵀ unchanged. The interaction heatmap and its RMS use that invariant surface. The role coefficient and additive variation can trade off with latent structure, which is why the study reports prior sensitivity, split rank-normalized R-hat, and bulk and tail effective sample size. Longer chains test the stability of predictions and parameters on the same first split. [Symmetric eigenmodel](https://arxiv.org/abs/0711.1146) · [MCMC diagnostics](https://doi.org/10.1214/20-BA1221)

## Block models and the Dirichlet process

The Bernoulli block likelihood assigns one probability per pair of unordered groups. The finite Bayesian model integrates the Dirichlet mixing weights and beta block probabilities in the allocation update. When moving a node, only its observed incident edges and nonedges update the beta-function ratios. The CRP prior replaces the finite-cluster weights with current group sizes and mass α for a new group. A finite sample still has a finite number of groups. Across growing samples the CRP allows the occupied count to grow. The alternate prior combines a larger concentration with different beta shapes, so it tests the two changes jointly. [Ferguson](https://doi.org/10.1214/aos/1176342360) · [Blackwell and MacQueen](https://doi.org/10.1214/aos/1176342372)

The implementation in [src/sbm.py](../src/sbm.py) maintains observed block counts, then samples block probabilities conditional on assignments. Co-assignment frequencies and adjusted Rand index survive arbitrary changes to label numbering. The representative partition minimizes squared distance to the co-assignment matrix among the retained partitions. Recorded locale shares provenance with the graph and serves as a reference outside the adjacency matrix. The classical variants use a training-derived partition and ridge logistic fitting, with leadership and nodal intercepts where appropriate. Their role estimates are conditional on that partition.

## Exponential random graph models

An exponential-family graph model gives a whole graph weight proportional to exp(θᵀg(y)). Edges-only and role-only specifications reduce to independent logistic models. For dependent specifications, geometrically weighted degree and edgewise shared partners summarize degree and closure. An ERGM toggle log odds is the dot product of the coefficient vector and the change statistic. In [src/ergm.py](../src/ergm.py), a random-order heat-bath sweep updates the eligible dyads and maintains degree and shared-neighbor counts. The tests compare exact change statistics for every four-node graph and compare constrained predictive marginals with exact enumeration.

The observed-data score is the mean graph statistic over compatible completions minus its unconditional mean. A Gaussian penalty stabilizes finite-budget updates, starting from the observed training density. We report the final scaled score to make remaining numerical error visible. Each held-out prediction averages graph completions with observed zeros and ones held fixed. Whole-graph replications allow all dyads to change. The scores use these two different predictive operations for two different tasks. [Observed-data likelihood](https://doi.org/10.1214/08-AOAS221) · [Geometrically weighted statistics](https://doi.org/10.1016/j.socnet.2006.08.005)

## Connections with Machine Learning II

Joint graph exchangeability permutes both axes with the same node relabeling and carries associated covariates along. Dependence through shared endpoints is compatible with graph exchangeability. The finite-rank AME and fixed-K SBM make fixed choices of representation dimension. The CRP gives an exchangeable, unbounded partition prior. Conditional updates, collapsed Gibbs, Monte Carlo error, and model capacity connect the experiment to Bayesian computation and generalization. The public syllabus and primary literature supplied the course context. The lesson PDFs listed in the original brief were unavailable. [Bocconi Machine Learning II](https://didattica.unibocconi.it/ts/tsn_anteprima.php?IdPag=5066&anno=2027&cod_ins=20605) · [Exchangeable arrays](https://doi.org/10.1109/TPAMI.2014.2334607)

## Oral examination

1. **Why mask both matrix entries?** They represent one unordered dyad. Seeing either entry reveals the outcome.
2. **How does a latent factor differ from a block label?** A signed eigenmodel uses continuous coordinates. A block model shares connection probabilities across categorical groups.
3. **How can an eigenmodel represent an SBM?** A symmetric block predictor has the form HBHᵀ. Its rank is at most the number of blocks and its eigencomponents reconstruct it.
4. **What makes the CRP nonparametric?** The partition can grow as vertices arrive. Its finite realized group count is compatible with an unbounded prior.
5. **How does an ERGM predict a withheld edge?** Condition on the training dyads and average the edge state across compatible completions. A single conditional logit depends on the state of all other dyads.
6. **Can test scores validate posterior convergence?** Reconstruction can be stable across several chains while the latent decomposition explores different regions. Inspect diagnostics for identifiable scalar summaries and invariant surfaces.
7. **Does a fitted leadership coefficient establish influence?** It describes conditional association on the selected graph under the priors, covariates and surveillance process.
8. **How would you extend this to financial flows?** Define the transaction unit, preserve timestamps, use time-respecting validation, and obtain independent evidence for the downstream question.

