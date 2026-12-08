from collections.abc import Mapping

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import ndtri
from scipy.stats import rankdata

from .data import pairs


def scores(y, probability, threshold=.5):
    y = np.asarray(y)
    p = np.asarray(probability)
    if y.shape != p.shape or not np.isin(y, (0, 1)).all() or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Binary labels and finite probabilities must align.")
    positive = y.sum()
    negative = len(y) - positive
    if not positive or not negative:
        raise ValueError("Each scored mask must contain both classes.")
    rank = rankdata(p)
    auc = (rank[y == 1].sum() - positive * (positive + 1) / 2) / (positive * negative)
    order = np.argsort(-p)
    sorted_p = p[order]
    ends = np.flatnonzero(np.r_[sorted_p[:-1] != sorted_p[1:], True])
    hits = np.cumsum(y[order])[ends]
    recall = hits / positive
    ap = np.dot(np.diff(recall, prepend=0), hits / (ends + 1))
    clipped = np.clip(p, 1e-12, 1 - 1e-12)
    calls = p >= threshold
    tp = y[calls].sum()
    return dict(roc_auc=auc, ap=ap,
                log_loss=-(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)).mean(),
                brier=np.mean((p - y)**2), prevalence=y.mean(),
                precision=tp / calls.sum() if calls.any() else np.nan,
                recall=tp / positive, threshold=threshold, n=len(y), positives=int(positive))


def threshold_for_f1(y, p):
    order = np.argsort(-p)
    p, y = p[order], y[order]
    ends = np.flatnonzero(np.r_[p[:-1] != p[1:], True])
    return p[ends[np.argmax(2 * np.cumsum(y)[ends] / (ends + 1 + y.sum()))]]


def calibration(y, p):
    boundaries = np.array([0, .05, .1, .2, .35, .5, .75, 1])
    for k in range(len(boundaries) - 1):
        a, b = boundaries[k:k + 2]
        group = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if group.any():
            yield dict(bin_lo=a, bin_hi=b, predicted=p[group].mean(), observed=y[group].mean(), n=int(group.sum()))


def choose_two(x):
    return x * (x - 1) / 2


def adjusted_rand(a, b):
    _, i = np.unique(a, return_inverse=True)
    _, j = np.unique(b, return_inverse=True)
    table = np.zeros((i.max() + 1, j.max() + 1), dtype=np.int64)
    np.add.at(table, (i, j), 1)
    both = choose_two(table).sum()
    side_a = choose_two(table.sum(axis=0)).sum()
    side_b = choose_two(table.sum(axis=1)).sum()
    expected = side_a * side_b / choose_two(len(a))
    denominator = .5 * (side_a + side_b) - expected
    return (both - expected) / denominator if denominator else 1.0


def network_stats(adjacency, locale=None):
    a = adjacency.astype(np.int64)
    n = len(a)
    i, j = pairs(n)
    edges = a[i, j] == 1
    degree = a.sum(axis=1)
    wedges = choose_two(degree)
    node_triangles = np.sum((a @ a) * a, axis=1) / 2
    triangles = int(round(node_triangles.sum() / 3))
    two = int(wedges.sum() - 3 * triangles)
    one = int(edges.sum() * (n - 2) - 2 * two - 3 * triangles)
    empty = n * (n - 1) * (n - 2) // 6 - triangles - two - one
    clustering = np.divide(node_triangles, wedges, out=np.zeros(n), where=wedges > 0)
    components, labels = connected_components(csr_matrix(a), directed=False)
    endpoint_i, endpoint_j = degree[i[edges]], degree[j[edges]]
    endpoints = np.r_[endpoint_i, endpoint_j]
    assort = np.nan
    if len(endpoints) and endpoints.std() > 0:
        assort = np.mean((endpoint_i - endpoints.mean()) * (endpoint_j - endpoints.mean())) / endpoints.var()
    result = dict(density=edges.mean(), degree_sd=degree.std(ddof=1), max_degree=int(degree.max()),
                  transitivity=3 * triangles / wedges.sum() if wedges.sum() else 0.,
                  mean_clustering=clustering.mean(), empty=empty, single=one, wedge=two,
                  triangles=triangles, components=components, largest_component=int(np.bincount(labels).max()),
                  degree_assortativity=assort)
    if locale is not None:
        same = locale[i] == locale[j]
        result["within_locale"] = edges[same].mean() - edges[~same].mean()
    return result


def rank_normalize(x):
    ranks = rankdata(x.ravel())
    return ndtri((ranks - 3 / 8) / (len(ranks) + 1 / 4)).reshape(x.shape)


def variance_estimate(chains):
    draws = chains.shape[1]
    within = chains.var(axis=1, ddof=1).mean()
    return within, (draws - 1) / draws * within + chains.mean(axis=1).var(ddof=1)


def rhat_component(chains):
    within, pooled = variance_estimate(chains)
    return np.sqrt(pooled / within) if within > 0 else np.nan


def ess(chains):
    n = chains.shape[1]
    within, pooled = variance_estimate(chains)
    if pooled <= 0:
        return np.nan
    centered = chains - chains.mean(axis=1, keepdims=True)
    fft = np.fft.rfft(centered, n=2 * n, axis=1)
    autocov = np.fft.irfft(fft * fft.conj(), n=2 * n, axis=1)[:, :n].mean(axis=0) / n
    rho = 1 - (within - autocov) / pooled
    rho[0] = 1
    pairs_sum = rho[:n - n % 2].reshape(-1, 2).sum(axis=1)
    nonpositive = np.flatnonzero(pairs_sum < 0)
    kept = pairs_sum[:nonpositive[0]] if len(nonpositive) else pairs_sum
    tau = -1 + 2 * np.minimum.accumulate(kept).sum()
    return chains.size / max(tau, 1 / np.log10(chains.size))


def chain_diagnostics(traces: Mapping[str, np.ndarray]):
    for term, samples in traces.items():
        half = samples.shape[1] // 2
        split = np.concatenate((samples[:, :half], samples[:, -half:]), axis=0)
        lower, upper = np.quantile(samples, [.025, .975])
        rank = rank_normalize(split)
        folded = rank_normalize(np.abs(split - np.median(split)))
        rhat = np.array([rhat_component(rank), rhat_component(folded)])
        low_tail, high_tail = np.quantile(samples, [.05, .95])
        tail = np.array([ess((split <= low_tail).astype(float)), ess((split >= high_tail).astype(float))])
        yield dict(term=term, mean=samples.mean(), lower=lower, upper=upper,
                   rhat=np.nanmax(rhat) if np.isfinite(rhat).any() else np.nan,
                   ess_bulk=ess(rank), ess_tail=np.nanmin(tail) if np.isfinite(tail).any() else np.nan)

