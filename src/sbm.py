"""Bernoulli blocks with finite or CRP partitions and a degree-adjusted fit."""
import warnings

import numpy as np
from numba import njit
from scipy.cluster.vq import kmeans2
from scipy.optimize import minimize
from scipy.special import expit, gammaln

from .data import Training
from .types import Budget, Fit, Spec


def initial_partition(data: Training, k: int, rng: np.random.Generator) -> np.ndarray:
    adjacency = (data.adjacency == 1).astype(float)
    degree = adjacency.sum(axis=0) + max(adjacency.sum() / data.n, 1)
    spectrum, vectors = np.linalg.eigh(adjacency / np.sqrt(np.outer(degree, degree)))
    embedding = vectors[:, np.argsort(np.abs(spectrum))[-k:]]
    best = None
    loss = np.inf
    for _ in range(5):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*cluster is empty.*")
            centers, labels = kmeans2(embedding, k, minit="++", iter=25, seed=rng)
        cost = np.sum((embedding - centers[labels])**2)
        if len(set(labels)) == k and cost < loss:
            best, loss = labels, cost
    if best is None:
        best = rng.permutation(data.n) % k
    return np.asarray(best, dtype=np.int64)


def block_counts(z, k, data):
    i, j = data.dyads
    lo = np.minimum(z[i], z[j])
    hi = np.maximum(z[i], z[j])
    positives = np.zeros((k, k), dtype=np.int64)
    negatives = np.zeros_like(positives)
    for count, value in ((positives, 1), (negatives, 0)):
        mask = data.outcomes == value
        np.add.at(count, (lo[mask], hi[mask]), 1)
    return positives, negatives


@njit(cache=True)
def gibbs_partition(adjacency, z, sizes, successes, failures, alpha, crp, gamma,
                    gamma_total, rng):
    n, slots = len(z), len(sizes)
    for i in rng.permutation(n):
        old = z[i]
        e = np.zeros(slots, np.int64)
        f = np.zeros(slots, np.int64)
        for j in range(n):
            if i != j:
                if adjacency[i, j] == 1:
                    e[z[j]] += 1
                elif adjacency[i, j] == 0:
                    f[z[j]] += 1
        touched = np.flatnonzero(e + f)
        sizes[old] -= 1
        for g in touched:
            a, b = min(old, g), max(old, g)
            successes[a, b] -= e[g]
            failures[a, b] -= f[g]
        score = np.full(slots, -np.inf)
        empty_available = True
        for new in range(slots):
            if crp and sizes[new] == 0:
                if not empty_available:
                    continue
                empty_available = False
                prior = alpha
            else:
                prior = sizes[new] if crp else sizes[new] + alpha / slots
            value = np.log(prior)
            for g in touched:
                a, b = min(new, g), max(new, g)
                se, fa = successes[a, b], failures[a, b]
                value += (gamma[se + e[g]] - gamma[se] + gamma[fa + f[g]] - gamma[fa]
                          - gamma_total[se + e[g] + fa + f[g]] + gamma_total[se + fa])
            score[new] = value
        cumulative = np.cumsum(np.exp(score - np.max(score)))
        new = np.searchsorted(cumulative, rng.random() * cumulative[-1], side="right")
        z[i] = new
        sizes[new] += 1
        for g in touched:
            a, b = min(new, g), max(new, g)
            successes[a, b] += e[g]
            failures[a, b] += f[g]


def fit_bayesian(data: Training, spec: Spec, budget: Budget, seed: int) -> Fit:
    n, i, j = data.n, *data.dyads
    observed = data.observed
    y = data.outcomes[observed]
    crp = spec.partition == "crp"
    slots = n if crp else spec.blocks
    gamma = gammaln(spec.beta_shape + np.arange(observed.sum() + 1))
    gamma_total = gammaln(2 * spec.beta_shape + np.arange(observed.sum() + 1))
    count = budget.chains * budget.sbm_draws
    membership = np.empty((count, n), dtype=np.int16)
    predictions = np.empty((count, len(i)), dtype=np.float32)
    coassignment = np.zeros((n, n))
    traces = {
        key: np.empty((budget.chains, budget.sbm_draws))
        for key in ("occupied", "mean_probability", "training_log_likelihood")
    }
    for chain, sequence in enumerate(np.random.SeedSequence(seed).spawn(budget.chains)):
        rng = np.random.default_rng(sequence)
        initial = min(3 + chain, n) if crp else slots
        z = initial_partition(data, initial, rng)
        sizes = np.bincount(z, minlength=slots)
        successes, failures = block_counts(z, slots, data)
        draw = 0
        for scan in range(budget.sbm_warmup + budget.sbm_draws * budget.sbm_thin):
            gibbs_partition(data.adjacency, z, sizes, successes, failures,
                            spec.alpha, crp, gamma, gamma_total, rng)
            if scan >= budget.sbm_warmup and (scan + 1 - budget.sbm_warmup) % budget.sbm_thin == 0:
                row = chain * budget.sbm_draws + draw
                ids = np.minimum(z[i], z[j]) * slots + np.maximum(z[i], z[j])
                used, reverse = np.unique(ids, return_inverse=True)
                p = rng.beta(successes.ravel()[used] + spec.beta_shape,
                             failures.ravel()[used] + spec.beta_shape)[reverse]
                predictions[row] = p
                membership[row] = z
                coassignment += z[:, None] == z[None, :]
                safe = np.clip(p[observed], 1e-12, 1 - 1e-12)
                traces["occupied"][chain, draw] = np.count_nonzero(sizes)
                traces["mean_probability"][chain, draw] = p.mean()
                traces["training_log_likelihood"][chain, draw] = (y * np.log(safe) + (1 - y) * np.log1p(-safe)).sum()
                draw += 1
        expected = block_counts(z, slots, data)
        if not (np.array_equal(successes, expected[0]) and np.array_equal(failures, expected[1])):
            raise RuntimeError("Incremental block counts differ from the observed-data counts.")
    coassignment /= count
    losses = [np.square((z[:, None] == z[None, :]) - coassignment).sum() for z in membership]
    return Fit(predictions.mean(axis=0, dtype=np.float64), predictions, traces=traces,
               coassignment=coassignment, memberships=membership[np.argmin(losses)], assignments=membership)


def fit_classical(data: Training, spec: Spec, seed: int) -> Fit:
    rng = np.random.default_rng(seed)
    n, i, j = data.n, *data.dyads
    k = spec.blocks
    z = initial_partition(data, k, rng)
    for _ in range(20):
        positives, negatives = block_counts(z, k, data)
        p = (positives + .5) / (positives + negatives + 1)
        old = z.copy()
        for node in rng.permutation(n):
            if np.count_nonzero(z == z[node]) < 2:
                continue
            neighborhood = np.flatnonzero((data.adjacency[node] >= 0) & (np.arange(n) != node))
            labels = z[neighborhood]
            outcome = data.adjacency[node, neighborhood]
            score = np.empty(k)
            for block in range(k):
                chance = p[np.minimum(block, labels), np.maximum(block, labels)]
                score[block] = (outcome * np.log(chance) + (1 - outcome) * np.log1p(-chance)).sum()
            z[node] = np.argmax(score)
        if np.array_equal(z, old):
            break
    ids = np.minimum(z[i], z[j]) * k + np.maximum(z[i], z[j])
    blocks = np.unique(ids)
    design = [(ids[:, None] == blocks).astype(float)]
    penalty = [np.full(len(blocks), .25)]
    if spec.role:
        design.append(data.role_count[:, None])
        penalty.append(np.array([.25]))
    if spec.degree:
        nodes = np.arange(n)
        design.append(((i[:, None] == nodes) | (j[:, None] == nodes)).astype(float))
        penalty.append(np.full(n, 2.0))
    x = np.column_stack(design)
    ridge = np.concatenate(penalty)
    xt = x[data.observed]
    yt = data.outcomes[data.observed]

    def objective(beta):
        eta = xt @ beta
        loss = np.sum(np.logaddexp(0, eta) - yt * eta) + .5 * np.dot(beta * ridge, beta)
        gradient = xt.T @ (expit(eta) - yt) + beta * ridge
        return loss, gradient

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 300, "ftol": 1e-12})
    coef = [{"term": "leadership", "estimate": result.x[len(blocks)], "uncertainty": "plug-in"}] if spec.role else []
    return Fit(expit(x @ result.x), memberships=z, coefficients=coef,
               diagnostics={"optimizer_success": bool(result.success), "optimizer_message": str(result.message)})

