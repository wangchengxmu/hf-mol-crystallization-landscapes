"""Diagnostic plots using the same population and endpoints as the CSV tables."""
from __future__ import annotations

from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from canonical.calculate_linkage_coordinates import SYSTEMS

COLORS = {"NTB": "#147d80", "BTB": "#c55722", "BBC": "#173f5f"}


def linkage_plot(data: pd.DataFrame, windows: pd.DataFrame) -> Figure:
    fig = Figure(figsize=(10, 6), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(1.65, 1))
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    acid = fig.add_subplot(grid[1, :])
    data = data.loc[data.system.isin(SYSTEMS)]
    placed = data.loc[~data.formate_supply_limited]
    norm = Normalize(placed.chi_loop.min(), placed.chi_loop.max())
    cmap = LinearSegmentedColormap.from_list(
        "linkage", ["#E66A32", "#E9B36D", "#42A7A1", "#284F6B"])
    for i, (system, ax) in enumerate(zip(SYSTEMS, axes)):
        part = placed.loc[placed.system.eq(system)]
        for positive, marker, size, edge in [(False, "s", 40, "#222222"), (True, "o", 23, "white")]:
            subset = part.loc[part.analysis_positive.eq(positive)]
            points = ax.scatter(subset.chi_L, subset.chi_SBU, c=subset.chi_loop,
                                marker=marker, s=size, edgecolors=edge,
                                linewidths=0.6, cmap=cmap, norm=norm)
        n = int(part.analysis_positive.sum())
        ax.set_title(f"{system}   ({n} positive, {len(part)-n} other)",
                     color=COLORS[system], fontsize=11)
        ax.set_xlabel(r"$\chi_{\rm L}$")
        for series, set_limits in ((placed.chi_L, ax.set_xlim), (placed.chi_SBU, ax.set_ylim)):
            pad = (series.max() - series.min()) * 0.06
            set_limits(series.min() - pad, series.max() + pad)
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
        values = data.loc[data.system.eq(system) & data.analysis_positive, "formic_acid_M"]
        window = windows.loc[windows.system.eq(system)].iloc[0]
        y = 2 - i
        acid.plot([window.q05_M, window.q95_M], [y, y], color=COLORS[system], lw=5, alpha=0.5)
        acid.scatter(values, y + np.linspace(-0.16, 0.16, len(values)), s=17,
                     c=COLORS[system], edgecolors="white", linewidths=0.3, zorder=3)
    axes[0].set_ylabel(r"$\chi_{\rm SBU}$")
    fig.colorbar(points, ax=axes, label=r"$\chi_{\rm loop}$", shrink=0.88)
    fig.legend(handles=[
        Line2D([], [], color="none", marker="o", markerfacecolor="#657680",
               markeredgecolor="white", label="Target detected"),
        Line2D([], [], color="none", marker="s", markerfacecolor="#657680",
               markeredgecolor="#222222", label="Other outcome"),
    ], loc="outside upper center", ncols=2, frameon=False)
    acid.set(xscale="log", xlabel="Added formic acid (M)", ylim=(-0.5, 2.5))
    counts = windows.set_index("system").n
    acid.set_yticks([2, 1, 0], [f"{name} (n={counts[name]})" for name in SYSTEMS])
    acid.set_title("All positive records   |   bars: 5th–95th percentiles", fontsize=11)
    acid.grid(axis="x", alpha=0.2)
    return fig


def dmf_plot(tables: dict[str, pd.DataFrame]) -> Figure:
    fig = Figure(figsize=(11, 7.5), layout="constrained")
    (a, b), (c, d) = fig.subplots(2, 2)
    raw = tables["dmf_scenarios"]
    summary = tables["dmf_formate_background_sensitivity"]
    proxy = tables["dmf_ntb_proxy_grouped_cv_summary"]
    for x in (1e-4, 1e-3, 1e-2):
        selected = raw.loc[raw.system.eq("NTB") & raw.assumed_dmf_conversion_fraction.eq(x)]
        a.scatter(selected.formic_acid_M, selected.dmf_fraction_of_effective_formate,
                  s=14, alpha=0.6, label=f"{100*x:g}% conversion")
    a.set(xscale="log", xlabel="Added formic acid (M)", ylabel="Fraction supplied by DMF",
          title="NTB: source of total formate")
    subset = summary.loc[summary.system.eq("NTB")]
    for col, label in [
        ("acid_per_hf_descriptive_auc", "Inverse formate/Hf (descriptive)"),
        ("free_anion_ratio_oof_auc_median", "Anion ratio (held out)"),
        ("free_anion_ratio_plus_free_linker_oof_auc_median", "Ratio + free site (held out)"),
    ]:
        b.plot(subset.assumed_dmf_conversion_percent, subset[col], ".-", label=label)
    b.set(ylabel="ROC-AUC", title="NTB: sensitivity of outcome rankings", ylim=(0.52, 0.80))
    for system, part in summary.groupby("system", sort=False):
        c.plot(part.assumed_dmf_conversion_percent, part.maximum_sbu_capacity_over_effective_formate,
               ".-", color=COLORS[system], label=system)
    c.axhline(1, color="#8b4840", linestyle="--", lw=0.8)
    c.set(yscale="log", ylabel="Maximum demand / total formate", title="Formate demand at full node conversion")
    for axis in (b, c):
        axis.set_xscale("symlog", linthresh=0.001)
        axis.set_xlim(-0.0001, 2.5)
        axis.set_xticks([0, 0.001, 0.01, 0.1, 1, 2], ["0", "0.001", "0.01", "0.1", "1", "2"])
        axis.set_xlabel("Assumed DMF conversion (mol%)")
    for axis in (a, b, c):
        axis.legend(frameon=False, fontsize=9)
        axis.grid(alpha=0.2)
    positions = np.arange(len(proxy))
    median = proxy.weighted_oof_auc_median
    d.errorbar(positions, median, yerr=np.vstack([median - proxy.weighted_oof_auc_q025,
                                                 proxy.weighted_oof_auc_q975 - median]),
               fmt="o", capsize=4, color=COLORS["NTB"])
    d.set_xticks(positions, ["Baseline", "+ DMF", "+ Water", "+ Both",
                             "+ Reaction\nproxy", "Five\ninputs"], fontsize=9)
    d.set(ylabel="Held-out ROC-AUC", title="NTB: medians and 2.5th–97.5th percentiles")
    d.grid(axis="y", alpha=0.2)
    return fig


def plot_results(output: Path, tables: dict[str, pd.DataFrame]) -> None:
    figures = {"trial_linkage": linkage_plot(tables["activity_coordinates"],
                                            tables["positive_formic_acid_windows"])}
    if "dmf_scenarios" in tables:
        figures["dmf_conversion"] = dmf_plot(tables)
    for name, fig in figures.items():
        fig.savefig(output / f"{name}.pdf")
        fig.savefig(output / f"{name}.png", dpi=180)
