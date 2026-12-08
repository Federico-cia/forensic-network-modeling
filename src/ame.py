"""Symmetric probit AME with signed diagonal interactions."""
import numpy as np
from numba import njit
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.special import log_ndtr, ndtr, ndtri_exp

from .types import Budget, Fit, Spec
from .data import Training, symmetric


def truncated_probit(eta: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    sign = 2.0 * y - 1.0
    log_tail = np.log(np.maximum(rng.random(len(y)), np.finfo(float).tiny))
    return eta - sign * ndtri_exp(log_ndtr(sign * eta) + log_tail)


def gaussian_precision(precision: np.ndarray, information: np.ndarray,
                       rng: np.random.Generator) -> np.ndarray:
    lower = cholesky(precision, lower=True, check_finite=False)
    mean = cho_solve((lower, True), information, check_finite=False)
    return mean + solve_triangular(lower.T, rng.normal(size=len(mean)), check_finite=False)


@njit(cache=True)
def update_positions(u, weight, residual, known, order, rng):
    n, rank = u.shape
    for i in order:
        precision = np.eye(rank)
        information = np.zeros(rank)
        for j in range(n):
            if known[i, j]:
                x = weight * u[j]
                for k in range(rank):
                    for l in range(rank):
                        precision[k, l] += x[k] * x[l]
                information += x * residual[i, j]
        lower = np.linalg.cholesky(precision)
        draw = np.linalg.solve(lower, information) + rng.standard_normal(rank)
        u[i] = np.linalg.solve(np.ascontiguousarray(lower.T), draw)


def fit_ame(data: Training, spec: Spec, budget: Budget, seed: int) -> Fit:
    n, observed = data.n, data.observed
    i, j = data.dyads
    ix, jx = i[observed], j[observed]
    y = data.outcomes[observed]
    known = symmetric(observed, n)
    columns = [np.ones(len(i))]
    if spec.role:
        columns.append(data.role_count.astype(float))
    fixed = len(columns)
    if spec.additive:
        columns.extend(((i == node) | (j == node)).astype(float) for node in range(n))
    design = np.column_stack(columns)
    x = design[observed]
    xtx = x.T @ x
    priors = np.r_[1 / 3**2, [1 / spec.beta_scale**2] if spec.role else [], np.ones(n) if spec.additive else []]
    rank = spec.rank
    n_draws = budget.ame_draws
    keys = ["intercept", "mean_probability", "training_log_likelihood"]
    if spec.role:
        keys.append("leadership")
    if spec.additive:
        keys.append("nodal_variance")
    if rank:
        keys.append("interaction_rms")
    traces = {key: np.empty((budget.chains, n_draws)) for key in keys}
    prediction = np.empty((budget.chains * n_draws, len(i)), dtype=np.float32)
    nodal = np.empty((budget.chains * n_draws, n)) if spec.additive else None
    interaction = np.zeros(len(i)) if rank else None
    for chain, sequence in enumerate(np.random.SeedSequence(seed).spawn(budget.chains)):
        rng = np.random.default_rng(sequence)
        b = np.zeros(design.shape[1])
        b[0] = -1.0
        u = rng.normal(0.0, 0.35, (n, rank))
        weight = rng.choice(np.array([-0.5, 0.5]), size=rank)
        scale_squared = 1.0
        posterior = 0
        for scan in range(budget.ame_warmup + n_draws * budget.ame_thin):
            latent = truncated_probit(x @ b + (u[ix] * u[jx]) @ weight, y, rng)
            diagonal = priors.copy()
            if spec.additive:
                diagonal[fixed:] = 1 / scale_squared
            if rank:
                products = u[ix] * u[jx]
                cross = x.T @ products
                gram = np.block([[xtx, cross], [cross.T, products.T @ products]])
                info = np.r_[x.T @ latent, products.T @ latent]
                diagonal = np.r_[diagonal, np.full(rank, 1 / 1.5**2)]
                sampled = gaussian_precision(gram + np.diag(diagonal),
                                             info, rng)
                b, weight = sampled[:-rank], sampled[-rank:]
                residual = np.zeros((n, n))
                residual[ix, jx] = residual[jx, ix] = latent - x @ b
                update_positions(u, weight, residual, known, rng.permutation(n), rng)
            else:
                b = gaussian_precision(xtx + np.diag(diagonal), x.T @ latent, rng)
            if spec.additive:
                effects = b[fixed:]
                scale_squared = (1 + effects @ effects / 2) / rng.gamma(2.0 + n / 2)
            if scan >= budget.ame_warmup and (scan + 1 - budget.ame_warmup) % budget.ame_thin == 0:
                row = chain * n_draws + posterior
                product = (u[i] * u[j]) @ weight if rank else np.zeros(len(i))
                eta = design @ b + product
                probability = ndtr(eta)
                prediction[row] = probability
                traces["intercept"][chain, posterior] = b[0]
                traces["mean_probability"][chain, posterior] = probability.mean()
                traces["training_log_likelihood"][chain, posterior] = log_ndtr((2 * y - 1) * eta[observed]).sum()
                if spec.role:
                    traces["leadership"][chain, posterior] = b[1]
                if spec.additive:
                    traces["nodal_variance"][chain, posterior] = scale_squared
                    nodal[row] = effects
                if rank:
                    traces["interaction_rms"][chain, posterior] = np.sqrt(np.mean(product**2))
                    interaction += product
                posterior += 1
    return Fit(prediction.mean(axis=0, dtype=np.float64), prediction, traces=traces,
               additive=nodal, interaction=None if interaction is None else interaction / len(prediction))

