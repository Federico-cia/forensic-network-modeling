from collections import Counter
from importlib.metadata import version
import platform

import numpy as np
import pandas as pd

from .data import SHA256
from .experiment import SPECS
from .figures import draw_figures, exploratory


def save_csv(frame, destination, name):
    frame.to_csv(destination / f"{name}.csv", index=False, lineterminator="\n")


def tex_rows(path, rows):
    content = [" & ".join(map(str, row)) + r" \\" for row in rows] + [r"\bottomrule"]
    path.write_text("\n".join(content) + "\n", encoding="utf-8")


def tex_number(v, digits=3):
    return f"{v:.{digits}f}" if np.isfinite(v) else "--"


def tex_summary(directory, selected, summary, simulation, e, gof, config):
    first = selected[selected.seed == selected.seed.min()]
    labels = {
        "StudySplits": selected.seed.nunique(), "Edges": e["edges"], "Density": tex_number(e["density"]),
        "Transitivity": tex_number(e["transitivity"]), "DegreeSD": tex_number(e["degree_sd"]),
        "DegreeMax": e["max_degree"], "Triangles": e["triangles"],
        "MeanClustering": tex_number(e["mean_clustering"]), "GroupContrast": tex_number(e["within_locale"]),
        "Components": e["components"], "DegreeAssort": tex_number(e["degree_assortativity"]),
        "AmeChains": config["budget"]["chains"], "AmeWarmup": config["budget"]["ame_warmup"],
        "AmeDraws": config["budget"]["ame_draws"], "AmeThin": config["budget"]["ame_thin"],
        "SbmWarmup": config["budget"]["sbm_warmup"], "SbmDraws": config["budget"]["sbm_draws"],
        "SbmThin": config["budget"]["sbm_thin"], "ErgmSteps": config["budget"]["ergm_steps"],
        "ErgmDraws": config["budget"]["ergm_draws"], "CompletionDraws": config["budget"]["completion_draws"],
        "ReplicationDraws": config["budget"]["replication_draws"], "SimulationGraphs": (
            simulation.seed.nunique() if len(simulation) else 0
        ),
    }
    for role, suffix in ((False, "Blind"), (True, "Role")):
        best = summary[summary["cov"] == role].iloc[0]
        labels[f"Best{suffix}Family"] = best.family
        labels[f"Best{suffix}Loss"] = tex_number(best.log_loss)
    (directory / "numbers.tex").write_text(
        "\n".join(r"\newcommand{\%s}{%s}" % pair for pair in labels.items()) + "\n", encoding="utf-8"
    )
    tex_rows(directory / "predictive.tex",
             ([r.family, "Role-informed" if r.cov else "Topology-only", *map(tex_number, (
                r.roc_auc, r.ap, r.log_loss, r.sd_log_loss, r.brier)), r.splits]
              for r in summary.itertuples()))
    gof_rows = []
    for field, label, digits in (("density", "Density", 3), ("degree_sd", "Degree SD", 2),
        ("transitivity", "Transitivity", 3), ("triangles", "Triangles", 0), ("within_locale", "Locale contrast", 3)):
        values = [label, tex_number(e[field], digits)]
        for family in ("AME", "SBM", "ERGM"):
            name = first.loc[(first.family == family) & ~first["cov"], "model"].iloc[0]
            vals = gof.loc[gof.model == name, field]
            low, mid, high = map(lambda value: tex_number(value, digits), vals.quantile([.05, .5, .95]))
            values.append(f"{mid} [{low}, {high}]")
        gof_rows.append(values)
    tex_rows(directory / "gof.tex", gof_rows)
    if len(simulation):
        sm = (simulation[simulation.selected].groupby(["scenario", "family"], as_index=False)
              .agg(log_loss=("log_loss", "mean"), ap=("ap", "mean"), graphs=("seed", "size")))
        tex_rows(directory / "simulation.tex", (
            (r.scenario.upper() if r.scenario != "additive" else "Additive",
             r.family, tex_number(r.log_loss), tex_number(r.ap), r.graphs) for r in sm.itertuples()))
        return sm
    tex_rows(directory / "simulation.tex", [[r"\multicolumn{5}{l}{No synthetic runs in the demo.}"]])
    return pd.DataFrame()


def narrative(directory, frames, summary, sm, selected, extra, e):
    test, gof, diag = frames["test"], frames["gof"], frames["mcmc"]
    seed = int(selected.seed.min())
    first = selected[selected.seed == seed]
    primary = test[(test.seed == seed) & ~test["cov"]].set_index("model")
    srm = primary.loc["srm", "log_loss"]
    probit = primary.loc["probit", "log_loss"]
    winner_counts = selected.loc[selected.family == "AME"].groupby("cov").model.apply(list)
    ranks = {
        role: ", ".join(f"$R={k}$ ({v} {'splits' if v > 1 else 'split'})" for k, v in
                       sorted(Counter(SPECS[name].rank for name in winner_counts[role]).items()))
        for role in (False, True)
    }
    lines = [
        r"\paragraph{Reconstruction.} Table~\ref{tab:predictive} reports the validation-selected candidates. "
        f"On split {seed}, independent probit had test log loss {probit:.3f} and the additive SRM had "
        f"loss {srm:.3f}. Validation selected AME ranks {ranks[False]} with topology only, and "
        f"{ranks[True]} with leadership. "
    ]
    for role in (False, True):
        group = summary[summary["cov"] == role].sort_values("log_loss")
        best = group.iloc[0]
        second = group.iloc[1]
        lines[0] += (f"The lowest split-mean loss with {'leadership' if role else 'topology only'} "
                     f"was {best.log_loss:.3f} for {best.family}, followed by {second.family} at {second.log_loss:.3f}. ")
    selected_fit = {
        r.family: gof[gof.model == r.model] for r in first.loc[~first["cov"]].itertuples()
    }
    median = {family: group.transitivity.median() for family, group in selected_fit.items()}
    closest = min(median, key=lambda family: abs(median[family] - e["transitivity"]))
    medians = ", ".join(f"{family} {value:.3f}" for family, value in median.items())
    lines.append(
        r"\paragraph{Generative checks.} On the first split, the unconditional median transitivity "
        f"was {medians}. {closest} was closest to the recorded value of {e['transitivity']:.3f}. "
        r"Table~\ref{tab:gof} gives the central 90\% replication ranges for degree dispersion, "
        "closure, density and the locale contrast. Measurements of closure on the projected graph "
        "also reflect the size and overlap of recorded meetings."
    )
    mem = frames["memberships"]
    focus = mem[(mem.seed == seed) & (mem.model == "sbm_dp")]
    if len(focus):
        s = focus.iloc[0]
        lines.append(r"\paragraph{Latent structure.} "
                     f"The DP-SBM representative partition had {s.blocks} groups on the first split, "
                     f"with an adjusted Rand index of {s.ari:.3f} against the recorded locales. "
                     "The latent interaction and co-assignment plots display different estimands. "
                     "Both are invariant to permutations of the latent labels or factor columns.")
    b = diag[(diag.seed == seed) & (diag.term == "leadership")].set_index("model")
    if {"ame_role_r2", "ame_role_r2_tight"} <= set(b.index):
        normal, tight = (b.loc[name] for name in ("ame_role_r2", "ame_role_r2_tight"))
        lines.append(r"\paragraph{Prior sensitivity.} "
                     f"The first-split rank-two leadership posterior mean was {normal['mean']:.2f} on "
                     f"the probit scale, with a central interval [{normal.lower:.2f}, {normal.upper:.2f}]. "
                     f"Under the tighter prior it was {tight['mean']:.2f} "
                     f"[{tight.lower:.2f}, {tight.upper:.2f}]. These estimates describe the surveillance-derived "
                     "edge propensity under the stated prior. The posterior does not identify a causal effect.")
    diagnostics = diag[(diag.seed == seed) & (diag.term == "interaction_rms")].set_index("model")
    fit_seconds = frames["validation"].query("scenario == 'infinito'").groupby("family").seconds.median()
    optimum = frames["ergm_path"].query("scenario == 'infinito'")
    final = optimum[optimum.final].scaled_score
    lines.append(
        r"\paragraph{Computation.} "
        f"Median fit times were {fit_seconds['AME']:.1f} s for AME, {fit_seconds['SBM']:.1f} s for SBM, "
        f"and {fit_seconds['ERGM']:.1f} s for ERGM, including first-use JIT compilation and any workstation contention. "
        f"The real-data ERGM scaled score ranged from {final.min():.2f} to {final.max():.2f}. "
        "Large residuals for some dependent candidates limit interpretation as fully optimized estimates. "
    )
    metric, check = extra
    if len(metric):
        first_long = metric.set_index("model").loc["ame_r5"]
        long_rhat = check[(check.model == "ame_r5") & (check.term == "interaction_rms")].iloc[0].rhat
        short = diagnostics.loc["ame_r5"].rhat
        lines[-1] += (f"On the longer rank-five AME run on the first split, test loss was {first_long.log_loss:.3f} "
                      rf"and the interaction RMS $\widehat R$ was {long_rhat:.2f}, compared with {short:.2f} at the study budget. "
                      "The supplement uses the same mask and is separate from model selection. "
                      "Chain diagnostics and model replication are interpreted alongside point prediction.")
    (directory / "findings.tex").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    sim_text = []
    if len(sm):
        for scenario, group in sm.groupby("scenario"):
            ordered = group.sort_values("log_loss").reset_index(drop=True)
            a, b = ordered.iloc[0], ordered.iloc[1]
            sim_text.append(f"Under the {scenario.upper() if scenario != 'additive' else scenario} generator, "
                            f"{a.family} had the lowest mean loss ({a.log_loss:.3f}), "
                            f"followed by {b.family} ({b.log_loss:.3f}).")
        sim_text.append("Each generating family contributes a small number of graphs with changing size and structure. "
                        "These patterns illustrate sensitivity to the generator under the study's finite budgets.")
    (directory / "simulation-findings.tex").write_text(" ".join(sim_text) + "\n", encoding="utf-8")


def write_report(destination, network, results, supplemental, profile, config):
    paths = {part: destination / part for part in ("figures", "tables", "metrics", "diagnostics")}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    records, shown = zip(*results)
    frames = {name: pd.DataFrame(row for record in records for row in record[name]) for name in records[0]}
    real_test = frames["test"].query("scenario == 'infinito'").copy()
    selected = real_test[real_test.selected]
    summary = (selected.groupby(["family", "cov"], as_index=False)
               .agg(roc_auc=("roc_auc", "mean"), ap=("ap", "mean"), log_loss=("log_loss", "mean"),
                    sd_log_loss=("log_loss", "std"), brier=("brier", "mean"),
                    precision=("precision", "mean"), recall=("recall", "mean"), splits=("seed", "size"))
               .sort_values(["cov", "log_loss"]))
    sim = frames["test"].query("scenario != 'infinito'").copy()
    save_csv(summary, paths["tables"], "selected-summary")
    save_csv(real_test, paths["metrics"], "test")
    save_csv(selected, paths["metrics"], "selected-test")
    save_csv(sim, paths["metrics"], "simulation-test")
    for section, names in {
        "metrics": ("validation", "calibration"),
        "tables": ("networks", "memberships", "block", "invariants"),
        "diagnostics": ("mcmc", "gof", "coefficients", "fit_status", "ergm_path", "chain_traces"),
    }.items():
        for name in names:
            save_csv(frames[name], paths[section], name.replace("_", "-"))
    longer = tuple(pd.DataFrame(rows) for rows in supplemental)
    for frame, name in zip(longer, ("longer-chain-metrics", "longer-chain-diagnostics")):
        save_csv(frame, paths["diagnostics"], name)
    e, centralities = exploratory(network)
    save_csv(pd.DataFrame([e]), paths["tables"], "eda")
    save_csv(pd.DataFrame(centralities), paths["tables"], "centrality-quantiles")
    sm = tex_summary(paths["tables"], selected, summary, sim, e, frames["gof"], config)
    narrative(paths["tables"], frames, summary, sm, selected, longer, e)
    draw_figures(paths["figures"], network, selected, frames["calibration"], frames["gof"], e, shown[0])
    packages = ("numpy", "scipy", "numba", "pandas", "rdata", "xarray", "networkx", "matplotlib", "Markdown")
    environment = [f"Python {platform.python_version()}", platform.platform(),
                   f"Profile {profile}", f"Dataset SHA256 {SHA256}", f"Seeds {config['seeds']}",
                   *[f"{name} {version(name)}" for name in packages]]
    (paths["diagnostics"] / "environment.txt").write_text("\n".join(environment) + "\n", encoding="utf-8")
    print(summary.to_string(index=False), flush=True)

