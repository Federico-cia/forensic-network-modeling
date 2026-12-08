from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy.special import ndtr

from .ame import fit_ame
from .data import Network, TEST, VALIDATION, make_mask, pairs, symmetric, training_view
from .ergm import fit_ergm, simulate
from .evaluation import adjusted_rand, calibration, chain_diagnostics, network_stats, scores, threshold_for_f1
from .sbm import fit_bayesian, fit_classical
from .types import Budget, Spec


def ame(rank=0, additive=True, role=False, **kwargs):
    return Spec("AME", rank=rank, additive=additive, role=role, **kwargs)


def sbm(blocks=5, partition="finite", **kwargs):
    return Spec("SBM", blocks=blocks, partition=partition, **kwargs)


def ergm(**kwargs):
    return Spec("ERGM", **kwargs)


SPECS = {
    "probit": ame(additive=False, diagnostic_only=True),
    "probit_role": ame(additive=False, role=True, diagnostic_only=True),
    "srm": ame(),
    "srrm": ame(role=True),
    "multiplicative_r2": ame(2, additive=False),
    **{f"ame_r{k}": ame(k) for k in (1, 2, 3, 5)},
    **{f"ame_role_r{k}": ame(k, role=True) for k in (1, 2, 3, 5)},
    "ame_role_r2_tight": ame(2, role=True, beta_scale=.25, diagnostic_only=True),
    "sbm_classical": sbm(partition="classical"),
    **{f"sbm_k{k}": sbm(k) for k in (3, 5, 7)},
    "sbm_dp": sbm(partition="crp"),
    "sbm_dp_alt": sbm(partition="crp", alpha=3., beta_shape=.5, diagnostic_only=True),
    "sbm_degree": sbm(partition="classical", degree=True),
    "sbm_role": sbm(partition="classical", role=True),
    "sbm_degree_role": sbm(partition="classical", role=True, degree=True),
    "ergm_edges": ergm(),
    "ergm_degree": ergm(degree=True),
    "ergm_gwesp": ergm(degree=True, closure=True),
    "ergm_role": ergm(role=True),
    "ergm_role_gwesp": ergm(role=True, degree=True, closure=True),
}
DEMO = ("probit", "srm", "ame_r2", "ame_role_r2", "sbm_k5", "sbm_degree_role",
        "ergm_edges", "ergm_gwesp", "ergm_role", "ergm_role_gwesp")
SYNTHETIC = ("srm", "ame_r2", "sbm_k3", "sbm_dp", "ergm_edges", "ergm_gwesp")
SECONDARY = {"probit", "srm", "ame_r2", "ame_role_r2", "ame_role_r2_tight",
             "sbm_dp", "sbm_dp_alt", "ergm_edges", "ergm_gwesp"}


def model_seed(seed: int, name: str) -> int:
    index = tuple(SPECS).index(name)
    return int(np.random.SeedSequence([seed, index, 87]).generate_state(1)[0])


def fit_model(training, name, budget, seed, keep):
    spec = SPECS[name]
    rng_seed = model_seed(seed, name)
    if spec.family == "AME":
        return fit_ame(training, spec, budget, rng_seed)
    if spec.family == "SBM":
        if spec.partition == "classical":
            return fit_classical(training, spec, rng_seed)
        return fit_bayesian(training, spec, budget, rng_seed)
    return fit_ergm(training, spec, budget, rng_seed, keep)


def replicate(fit, budget, rng):
    if fit.replicated is not None:
        return fit.replicated
    if fit.probability_draws is None:
        p = np.broadcast_to(fit.probability, (budget.replication_draws, len(fit.probability)))
    else:
        draw = rng.choice(len(fit.probability_draws), budget.replication_draws,
                          replace=budget.replication_draws > len(fit.probability_draws))
        p = fit.probability_draws[draw]
    return (rng.random(p.shape) < p).astype(np.int8)


def run_experiment(network: Network, scenario: str, seed: int,
                   budget: Budget, names: tuple[str, ...], keep: bool):
    print(f"{scenario} / {seed}: fitting {len(names)} specifications", flush=True)
    mask = make_mask(network.n, seed)
    training = training_view(network, mask)
    validation_mask, test_mask = mask == VALIDATION, mask == TEST
    truth = network.adjacency[training.dyads]
    tables = {name: [] for name in ("validation", "test", "calibration", "mcmc", "gof",
              "coefficients", "fit_status", "ergm_path", "memberships", "block", "invariants", "networks",
              "chain_traces", "completion_trace")}
    tables["networks"].append(dict(scenario=scenario, seed=seed, nodes=network.n,
                                   **network_stats(network.adjacency, network.locale)))
    fitted, thresholds, winners = {}, {}, {}
    shown = {}
    for name in names:
        spec = SPECS[name]
        model = dict(scenario=scenario, seed=seed, model=name, family=spec.family, cov=spec.role)
        timer = perf_counter()
        fit = fit_model(training, name, budget, seed, keep)
        duration = perf_counter() - timer
        fitted[name] = fit
        p = fit.probability
        thresholds[name] = threshold_for_f1(truth[validation_mask], p[validation_mask])
        row = dict(model, seconds=duration, **scores(truth[validation_mask], p[validation_mask], thresholds[name]))
        tables["validation"].append(row)
        tables["fit_status"].append(dict(model, status="ok", **fit.diagnostics))
        tables["coefficients"].extend(dict(model, **coef) for coef in fit.coefficients)
        tables["ergm_path"].extend(dict(model, **step) for step in fit.optimization)
        tables["mcmc"].extend(dict(model, **diagnostic) for diagnostic in chain_diagnostics(fit.traces))
        if not spec.diagnostic_only:
            group = spec.family, spec.role
            if group not in winners or row["log_loss"] < winners[group][0]:
                winners[group] = row["log_loss"], name
        if keep:
            for term, samples in fit.traces.items():
                tables["chain_traces"].extend(
                    dict(model, term=term, chain=c + 1, draw=d + 1, value=samples[c, d])
                    for c in range(samples.shape[0]) for d in range(samples.shape[1])
                )
        if fit.memberships is not None and network.locale is not None:
            z = fit.memberships
            lo, hi = np.sort(z[np.array(training.dyads)], axis=0)
            for first, second in sorted(set(zip(lo, hi))):
                group = (lo == first) & (hi == second)
                tables["block"].append(dict(model, first=int(first + 1), second=int(second + 1),
                                             probability=p[group].mean(), dyads=int(group.sum())))
            ari = adjusted_rand(z, network.locale)
            row = dict(model, blocks=len(np.unique(z)), ari=ari)
            if fit.assignments is not None:
                aris = np.array([adjusted_rand(assign, network.locale) for assign in fit.assignments])
                low, high = np.quantile(aris, [.025, .975])
                co = fit.coassignment[training.dyads]
                row.update(ari_draw_mean=aris.mean(), ari_draw_q025=low,
                           ari_draw_q975=high, coassignment_ambiguity=(4 * co * (1 - co)).mean())
            tables["memberships"].append(row)
        if keep and (fit.additive is not None or fit.interaction is not None):
            row = dict(model)
            if fit.additive is not None:
                interval = np.quantile(fit.additive, [.025, .975], axis=0)
                row.update(additive_sd=fit.additive.mean(axis=0).std(ddof=1),
                           excluding_zero=int(np.sum(interval[0] * interval[1] > 0)))
            if fit.interaction is not None:
                row["interaction_sd"] = fit.interaction.std(ddof=1)
            tables["invariants"].append(row)
    winners = {winner for _, winner in winners.values()}
    for name in names:
        if name not in winners and not (scenario == "infinito" and name in SECONDARY):
            continue
        model = dict(scenario=scenario, seed=seed, model=name, family=SPECS[name].family, cov=SPECS[name].role)
        fit = fitted[name]
        p = fit.probability
        tables["test"].append(dict(model, selected=name in winners,
                                   **scores(truth[test_mask], p[test_mask], thresholds[name])))
        if keep:
            tables["calibration"].extend(dict(model, **row) for row in calibration(truth[test_mask], p[test_mask]))
            if name in winners or name in {"probit", "srm"}:
                rng = np.random.default_rng(model_seed(seed, name) + 52)
                for replicate_id, adjacency in enumerate(replicate(fit, budget, rng), 1):
                    tables["gof"].append(dict(model, replication=replicate_id,
                                               **network_stats(symmetric(adjacency, network.n), network.locale)))
            if name in {"ame_role_r2", "sbm_dp", "sbm_k5"}:
                shown[name] = dict(additive=fit.additive, interaction=fit.interaction,
                                   traces=fit.traces, coassignment=fit.coassignment)
    print(f"{scenario} / {seed}: complete", flush=True)
    return tables, shown


def synthetic(scenario: str, rep: int, seed: int):
    rng = np.random.default_rng(seed)
    n = (42, 60, 54)[rep - 1]
    strength = (.8, 1.15, .95)[rep - 1]
    i, j = pairs(n)
    z = rng.permutation(n) % 3
    a = rng.normal(0, .7 * strength, n)
    u = rng.normal(0, .7 * strength, (n, 2))
    eta = (-1.6, -2.0, -1.8)[rep - 1] + a[i] + a[j]
    if scenario == "ame":
        eta += (u[i] * u[j]) @ np.array([1., -.65])
    if scenario in {"ame", "additive"}:
        edge = rng.binomial(1, ndtr(eta)).astype(np.int8)
    elif scenario == "sbm":
        edge = rng.binomial(1, np.where(z[i] == z[j], .32 * strength, .045 / strength)).astype(np.int8)
    else:
        theta = np.array([(-2.2, -2.8, -2.5)[rep - 1], -.6, .45 * strength, 0.])
        initial = np.zeros((n, n), dtype=np.int8)
        _, graphs, _ = simulate(initial, initial, theta, np.ones(len(i), dtype=bool),
                                rng, burn=120, every=5, draws=1)
        edge = graphs[0]
    return Network(symmetric(edge, n), np.zeros(n, dtype=np.int8), z if scenario == "sbm" else None)


def simulation_budget(budget):
    return replace(budget, ame_warmup=min(420, budget.ame_warmup), ame_draws=min(180, budget.ame_draws),
                   sbm_warmup=min(280, budget.sbm_warmup), sbm_draws=min(160, budget.sbm_draws))


def sensitivity(network, seed, budget, names=("ame_r5", "ame_role_r2")):
    longer = replace(budget, ame_warmup=2 * budget.ame_warmup, ame_draws=2 * budget.ame_draws)
    mask = make_mask(network.n, seed)
    data = training_view(network, mask)
    valid, test = mask == VALIDATION, mask == TEST
    truth = network.adjacency[data.dyads]
    metric, diagnostic = [], []
    for name in names:
        start = perf_counter()
        fit = fit_model(data, name, longer, seed, False)
        p = fit.probability
        threshold = threshold_for_f1(truth[valid], p[valid])
        metric.append(dict(model=name, seed=seed, warmup=longer.ame_warmup, draws=longer.ame_draws,
                           chains=longer.chains, seconds=perf_counter() - start, **scores(truth[test], p[test], threshold)))
        diagnostic.extend(dict(model=name, seed=seed, **row) for row in chain_diagnostics(fit.traces))
    return metric, diagnostic

