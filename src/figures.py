from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from matplotlib import pyplot as plt
import networkx as nx
import numpy as np

from .data import symmetric
from .evaluation import adjusted_rand, network_stats


PALETTE = {"AME": "#087582", "SBM": "#A65622", "ERGM": "#715097"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.labelsize": 9,
    "figure.facecolor": "white", "axes.edgecolor": "#475569", "legend.frameon": False,
})


def save(fig, destination: Path, name: str):
    for extension in ("png", "pdf"):
        fig.savefig(destination / f"{name}.{extension}", dpi=240)
    plt.close(fig)


def exploratory(network):
    a, locale = network.adjacency, network.locale
    mask = np.triu(np.ones(a.shape, dtype=bool), 1)
    within = (locale[:, None] == locale[None, :])[mask]
    same_role = (network.leadership[:, None] == network.leadership[None, :])[mask]
    edges = a[mask]
    graph = nx.from_numpy_array(a)
    communities = nx.community.louvain_communities(graph, seed=100)
    membership = np.empty(network.n, dtype=int)
    for k, members in enumerate(communities):
        membership[list(members)] = k
    observed = dict(nodes=network.n, edges=int(a.sum() // 2), dyads=len(edges),
                    within_locale_density=edges[within].mean(), cross_locale_density=edges[~within].mean(),
                    same_role_density=edges[same_role].mean(), different_role_density=edges[~same_role].mean(),
                    louvain_modularity=nx.community.modularity(graph, communities),
                    louvain_ari=adjusted_rand(membership, locale), **network_stats(a, locale))
    measures = {"degree": a.sum(axis=0),
                "betweenness": list(nx.betweenness_centrality(graph).values()),
                "eigenvector": list(nx.eigenvector_centrality_numpy(graph).values())}
    centralities = [dict(measure=name, **{f"q{int(p*100):02}": value
                  for p, value in zip([0, .25, .50, .75, 1], np.quantile(values, [0, .25, .50, .75, 1]))})
                  for name, values in measures.items()]
    return observed, centralities


def draw_figures(destination, network, selected, calibration, gof, observed, shown):
    destination.mkdir(parents=True, exist_ok=True)
    seed = int(selected.seed.min())
    order = np.lexsort((-network.adjacency.sum(axis=0), network.locale))
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), layout="constrained")
    a = network.adjacency
    degree = a.sum(axis=0)
    axes[0].imshow(a[np.ix_(order, order)], cmap="bone_r", interpolation="nearest")
    _, counts = np.unique(network.locale, return_counts=True)
    for boundary in counts.cumsum()[:-1] - .5:
        axes[0].axhline(boundary, color="#94a3b8", lw=.65)
        axes[0].axvline(boundary, color="#94a3b8", lw=.65)
    axes[0].set(title="Recorded co-attendance", xlabel="Nodes ordered by locale", ylabel="Node",
                xticks=[0, 19, 39, 59, 83], yticks=[0, 19, 39, 59, 83],
                xticklabels=[1, 20, 40, 60, 84], yticklabels=[1, 20, 40, 60, 84])
    axes[1].hist(degree, bins=np.arange(0, degree.max() + 6, 4), color=PALETTE["AME"], edgecolor="white")
    axes[1].axvline(degree.mean(), color="#9b4524", linewidth=1.5, label="Mean")
    axes[1].set(title="Degree distribution", xlabel="Recorded co-attendees", ylabel="People")
    axes[1].legend()
    save(fig, destination, "eda")

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.5), sharey=True, layout="constrained")
    for cov, ax in zip((False, True), axes):
        part = selected[selected["cov"] == cov]
        for x, (family, color) in enumerate(PALETTE.items()):
            v = part[part.family == family].log_loss.to_numpy()
            if len(v):
                jitter = np.linspace(-.12, .12, len(v)) if len(v) > 1 else np.zeros(1)
                ax.scatter(x + jitter, v, s=22, color=color, zorder=3)
                ax.hlines(v.mean(), x - .24, x + .24, colors=color, lw=2)
        ax.set(title="Recorded leadership" if cov else "Topology only",
               xticks=range(3), xticklabels=list(PALETTE), xlim=(-.48, 2.48))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Test log loss")
    save(fig, destination, "prediction")

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.8), sharex=True, sharey=True, layout="constrained")
    for cov, ax in zip((False, True), axes):
        ax.plot([0, 1], [0, 1], "--", c="#a0a9b5", linewidth=1)
        for family, color in PALETTE.items():
            names = selected.loc[(selected.seed == seed) & (selected["cov"] == cov) & (selected.family == family), "model"]
            values = calibration[calibration.model.isin(names)].sort_values("predicted")
            if len(values):
                ax.plot(values.predicted, values.observed, color=color, label=family)
                ax.scatter(values.predicted, values.observed, s=7 + 4*np.sqrt(values.n), color=color)
        ax.set(title="Recorded leadership" if cov else "Topology only", xlabel="Mean predicted probability",
               xlim=(-.01, 1.01), ylim=(-.01, 1.01), aspect="equal")
    axes[0].set_ylabel("Recorded test-edge proportion")
    axes[0].legend(loc="upper left")
    save(fig, destination, "calibration")

    first = selected[(selected.seed == seed) & ~selected["cov"]]
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.3), layout="constrained")
    for ax, term, title in zip(axes, ["degree_sd", "transitivity", "within_locale"],
                               ["Degree dispersion", "Transitivity", "Locale contrast"]):
        values = [gof[gof.model.isin(first.loc[first.family == family, "model"])][term] for family in PALETTE]
        plot = ax.boxplot(values, patch_artist=True, showfliers=False, tick_labels=list(PALETTE))
        for box, color in zip(plot["boxes"], PALETTE.values()):
            box.set(facecolor=color, alpha=.26, edgecolor=color)
        ax.axhline(observed[term], c="#b03530", ls="--", lw=1.2, label="Observed")
        ax.set_title(title)
        ax.grid(axis="y", alpha=.15)
    axes[0].legend(loc="upper right", fontsize=8)
    save(fig, destination, "replication")

    ame = shown.get("ame_role_r2")
    dp = shown.get("sbm_dp") or shown.get("sbm_k5")
    if ame is not None and dp is not None:
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), layout="constrained")
        interaction = symmetric(ame["interaction"], network.n, diagonal=np.nan)[np.ix_(order, order)]
        limit = np.nanmax(np.abs(interaction))
        matrices = [axes[0].imshow(interaction, cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="none"),
                    axes[1].imshow(dp["coassignment"][np.ix_(order, order)], cmap="Blues", vmin=0, vmax=1, interpolation="none")]
        for ax, image, title, scale in zip(axes, matrices, ["AME mean interaction", "SBM co-assignment"],
                                            ["Probit scale", "Probability"]):
            ax.set(title=title, xlabel="Nodes ordered by locale", ylabel="Node", xticks=[], yticks=[])
            fig.colorbar(image, ax=ax, shrink=.83, label=scale)
        save(fig, destination, "latent")

    if ame is not None:
        effects = np.quantile(ame["additive"], [.025, .5, .975], axis=0)
        x = np.arange(network.n)
        idx = np.argsort(effects[1])
        fig, ax = plt.subplots(figsize=(7.7, 3.3), layout="constrained")
        ax.vlines(x, effects[0, idx], effects[2, idx], color=PALETTE["AME"], alpha=.45, linewidth=1)
        ax.scatter(x, effects[1, idx], color=PALETTE["AME"], s=10)
        ax.axhline(0, linestyle="--", color="#64748b", linewidth=1)
        ax.set(title="AME additive effects", xlabel="Nodes ordered by posterior median",
               ylabel="Effect on the probit scale")
        save(fig, destination, "additive")
        fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.3), layout="constrained")
        for ax, key, title in zip(axes, ["leadership", "interaction_rms"], ["Leadership coefficient", "Interaction RMS"]):
            for chain, y in enumerate(ame["traces"][key], 1):
                ax.plot(np.arange(1, len(y)+1), y, lw=.8, label=f"Chain {chain}", alpha=.8)
            ax.set(title=title, xlabel="Retained draw", ylabel="Probit scale")
        axes[0].legend(fontsize=8, loc="best")
        save(fig, destination, "traces")

