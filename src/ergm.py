"""Constrained heat-bath simulation and penalized observed-score fitting."""
import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit

from .data import Training, pairs, symmetric
from .types import Budget, Fit, Spec


DECAY = 0.5
TERMS = ("edges", "gwdegree", "gwesp", "leadership")


def weights(n):
    q = 1 - np.exp(-DECAY)
    powers = q ** np.arange(n)
    return powers, (1 - powers) / (1 - q)


def statistics(a, lead, weighted):
    upper = pairs(len(a))
    edge = a[upper]
    common = (a.astype(np.int64) @ a)[upper]
    return np.array([edge.sum(), weighted[a.sum(axis=0)].sum(),
                     (weighted[common] * edge).sum(), edge @ lead[upper]])


@njit(cache=True)
def change(a, degree, shared, i, j, powers, weighted, role, closure):
    old = a[i, j]
    gwesp = 0.0
    if closure:
        gwesp = weighted[shared[i, j]]
        for k in range(len(a)):
            if a[i, k] and a[j, k]:
                gwesp += powers[shared[i, k] - old] + powers[shared[j, k] - old]
    return powers[degree[i] - old] + powers[degree[j] - old], gwesp


@njit(cache=True)
def toggle(a, degree, shared, i, j, difference, closure):
    if closure:
        for k in range(len(a)):
            if k != i and k != j:
                if a[j, k]:
                    shared[i, k] += difference
                    shared[k, i] += difference
                if a[i, k]:
                    shared[j, k] += difference
                    shared[k, j] += difference
    degree[i] += difference
    degree[j] += difference
    a[i, j] += difference
    a[j, i] += difference


@njit(cache=True)
def simulate_kernel(a, role, theta, free_i, free_j, upper_i, upper_j, powers, weighted,
                    burn, every, draws, save_graphs, start, closure, rng):
    degree = a.sum(axis=0)
    shared = np.zeros((len(a), len(a)), dtype=np.int64)
    if closure:
        for i in range(len(a)):
            for j in range(i + 1, len(a)):
                count = 0
                for k in range(len(a)):
                    count += a[i, k] * a[j, k]
                shared[i, j] = shared[j, i] = count
    stats = start.copy()
    stats_path = np.empty((draws, 4))
    graph_path = np.empty((draws if save_graphs else 0, len(upper_i)), dtype=np.int8)
    for sweep in range(burn + every * draws):
        for index in rng.permutation(len(free_i)):
            i, j = free_i[index], free_j[index]
            delta_degree, delta_closure = change(a, degree, shared, i, j, powers, weighted, role, closure)
            log_odds = theta[0] + theta[1] * delta_degree + theta[2] * delta_closure + theta[3] * role[i, j]
            u = rng.random()
            proposal = int(np.log(u) - np.log1p(-u) < log_odds)
            difference = proposal - a[i, j]
            if difference:
                toggle(a, degree, shared, i, j, difference, closure)
                stats[0] += difference
                stats[1] += difference * delta_degree
                stats[2] += difference * delta_closure
                stats[3] += difference * role[i, j]
        if sweep >= burn and (sweep + 1 - burn) % every == 0:
            row = (sweep + 1 - burn) // every - 1
            stats_path[row] = stats
            if save_graphs:
                for column in range(len(upper_i)):
                    graph_path[row, column] = a[upper_i[column], upper_j[column]]
    return stats_path, graph_path, a


def simulate(a, role, theta, free, rng, *, burn, every, draws, save_graphs=True, closure=True):
    n = len(a)
    i, j = pairs(n)
    powers, weighted = weights(n)
    start = statistics(a, role, weighted)
    if not closure:
        start[2] = 0.0
    return simulate_kernel(a.copy(), role, theta, i[free], j[free], i, j, powers, weighted,
                           burn, every, draws, save_graphs, start, closure, rng)


def fit_independent(data, spec):
    columns = [np.ones(len(data.outcomes))]
    if spec.role:
        columns.append(data.role_count)
    design = np.column_stack(columns)
    x = design[data.observed]
    y = data.outcomes[data.observed]

    def objective(beta):
        eta = x @ beta
        return (np.logaddexp(0, eta) - y * eta).sum(), x.T @ (expit(eta) - y)

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS",
                      options={"gtol": 1e-8})
    p = expit(x @ result.x)
    se = np.sqrt(np.diag(np.linalg.inv(x.T @ (x * (p * (1 - p))[:, None]))))
    selected = (TERMS[0], TERMS[3]) if spec.role else (TERMS[0],)
    coef = [{"term": name, "estimate": theta, "uncertainty": "Wald",
             "se": error, "lower": theta - 1.96 * error, "upper": theta + 1.96 * error}
            for name, theta, error in zip(selected, result.x, se)]
    return Fit(expit(design @ result.x), coefficients=coef,
               diagnostics={"optimizer_gradient": np.max(np.abs(result.jac))})


def fit_dependent(data: Training, spec: Spec, budget: Budget, seed: int, keep: bool) -> Fit:
    rng = np.random.default_rng(seed)
    m, n = len(data.outcomes), data.n
    p = data.outcomes[data.observed].mean()
    role = symmetric(data.role_count, n)
    free, full = ~data.observed, np.ones(m, dtype=bool)
    known = np.maximum(data.adjacency, 0)
    conditional = symmetric(np.where(free, rng.binomial(1, p, m), data.outcomes).astype(np.int8), n)
    unconditional = symmetric(rng.binomial(1, p, m).astype(np.int8), n)
    indices = np.flatnonzero([True, spec.degree, spec.closure, spec.role])
    center = np.array([np.log(p / (1 - p)), 0.0, 0.0, 0.0])[indices]
    penalty = np.diag(1 / np.array([2.0, .55, .18, .8])[indices]**2)
    limits = np.array([.22, .32, .11, .16])[indices]
    theta = center.copy()
    theta_full = np.zeros(4)
    history, path = [], []
    for step in range(budget.ergm_steps + 1):
        final = step == budget.ergm_steps
        if final:
            theta = np.mean(history[-5:], axis=0)
        theta_full[indices] = theta
        options = dict(burn=16 if final else 8, every=2 if final else 1,
                       draws=budget.ergm_draws * (2 if final else 1),
                       save_graphs=False, closure=spec.closure)
        un, _, unconditional = simulate(unconditional, role, theta_full, full, rng, **options)
        co, _, conditional = simulate(conditional, role, theta_full, free, rng, **options)
        un, co = un[:, indices], co[:, indices]
        score = co.mean(axis=0) - un.mean(axis=0) - penalty @ (theta - center)
        information = np.cov(un, rowvar=False) + penalty
        scaled = np.max(np.abs(score) / np.sqrt(np.diag(information)))
        path.append({"step": step + 1, "final": final, "scaled_score": scaled,
                     "unconditional_density": un[:, 0].mean() / m, "conditional_density": co[:, 0].mean() / m})
        if not final:
            direction = np.linalg.solve(information, score)
            step_limit = min(1.0, np.min(limits / np.maximum(np.abs(direction), 1e-10)))
            theta += .65 / np.sqrt(1 + step / 4) * step_limit * direction
            history.append(theta.copy())
    curvature = information - np.cov(co, rowvar=False)
    positive = np.linalg.eigvalsh(curvature).min() > 0
    se = np.sqrt(np.diag(np.linalg.inv(curvature))) if positive else np.repeat(np.nan, len(indices))
    coefficients = [{"term": TERMS[index], "estimate": estimate,
                     "uncertainty": "local Laplace" if positive else "indefinite curvature",
                     "se": error, "lower": estimate - 1.96 * error, "upper": estimate + 1.96 * error}
                    for index, estimate, error in zip(indices, theta, se)]
    completion, graphs, _ = simulate(conditional, role, theta_full, free, rng, burn=30, every=2,
                                      draws=budget.completion_draws, closure=spec.closure)
    if not np.all(graphs[:, data.observed] == known[data.dyads][data.observed]):
        raise RuntimeError("A constrained ERGM draw changed an observed dyad.")
    replications = None
    if keep:
        _, replications, _ = simulate(unconditional, role, theta_full, full, rng, burn=30, every=3,
                                      draws=budget.replication_draws, closure=spec.closure)
    return Fit((graphs.sum(axis=0) + .5) / (len(graphs) + 1), replicated=replications,
               coefficients=coefficients, optimization=path,
               diagnostics={"scaled_score": scaled, "laplace_available": bool(positive),
                            "completion_density_sd": completion[:, 0].std(ddof=1) / m,
                            "free_dyad_count": int(free.sum())})


def fit_ergm(data: Training, spec: Spec, budget: Budget, seed: int, keep: bool) -> Fit:
    if spec.degree or spec.closure:
        return fit_dependent(data, spec, budget, seed, keep)
    return fit_independent(data, spec)

