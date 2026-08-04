"""Place synthesis-map validation and convergence curves below the atlas.

The active-learning goal is reconstruction of a useful synthesis map, not enrichment
of a particular outcome in each acquired batch.  Panels d--f therefore report:

* fixed-initial ROC-AUC -- repeated formulation-grouped cross-fitted ranking
  performance on the complete initial design; and
* synthesis-map convergence -- support-weighted balanced agreement between each
  cumulative model and the completed-data map on the fixed supported atlas.

The second metric reaches 100% by definition at the final stage. It measures
how quickly the empirical map stabilizes, not absolute accuracy. Geometric
coverage and boundary-fidelity diagnostics are reported in Supporting
Information.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import make_five_component_phase_atlas as atlas


ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "outputs" / "active_learning" / "active_learning_map_recovery_summary.csv"
OUTPUT = ROOT / "outputs" / "figure3"
COLORS = {"NTB": "#15989B", "BTB": "#F16A36", "BBC": "#244E6B"}
CONVERGENCE = "#313A3E"
HISTORY = {
    "NTB": "48 initial + 10 × 10 boundary points",
    "BTB": "48 initial + 10 × 10 boundary points",
    "BBC": "92 initial + 12 + 3 × 10 points",
}


def draw_phase_panel(
    axis: plt.Axes,
    audit,
    common_summary: pd.DataFrame,
    system: str,
) -> None:
    """Draw one enlarged atlas panel on the shared Figure 3 column grid."""
    atlas.plot_atlas_panel(
        axis,
        audit,
        "",
        compact=False,
        show_y_label=False,
        clean_title=True,
        show_axis_labels=False,
        show_vertex_text=False,
        show_dispersion_star=False,
        triangle_scale=1.06,
        concentration_only=True,
        show_extrapolation_text=False,
    )
    axis.set_title("", loc="left")
    axis.set_anchor("C")
    axis.tick_params(axis="both", labelsize=7.8, pad=1.2)
    axis.set_xlabel("Formic acid / M", fontsize=8.4, labelpad=3)
    if system == "NTB":
        axis.set_ylabel("Linker / mM", fontsize=8.4, labelpad=3)
    else:
        axis.set_ylabel("")
    axis.text(
        0.02,
        1.095,
        HISTORY[system],
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.2,
        color="#4B565A",
        clip_on=False,
    )
    fraction_row = common_summary.loc[
        common_summary["system"].eq(system)
    ].iloc[0]
    fraction = float(fraction_row["median_model_positive_fraction"])
    low = float(fraction_row["q025_model_positive_fraction"])
    high = float(fraction_row["q975_model_positive_fraction"])
    bar_x, bar_y, bar_w, bar_h = 0.72, 1.095, 0.25, 0.022
    axis.add_patch(
        plt.Rectangle(
            (bar_x, bar_y),
            bar_w,
            bar_h,
            transform=axis.transAxes,
            facecolor="#E7EAEB",
            edgecolor="#697478",
            linewidth=0.5,
            clip_on=False,
            zorder=10,
        )
    )
    axis.add_patch(
        plt.Rectangle(
            (bar_x, bar_y),
            bar_w * fraction,
            bar_h,
            transform=axis.transAxes,
            facecolor=COLORS[system],
            edgecolor="none",
            clip_on=False,
            zorder=11,
        )
    )
    axis.text(
        bar_x + bar_w / 2,
        bar_y + bar_h + 0.006,
        f"$f_{{pos}}$ {100*fraction:.1f}%\n"
        f"[{100*low:.1f}, {100*high:.1f}]",
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=5.9,
        fontweight="bold",
        color="#2F383B",
        clip_on=False,
    )


def label_first_triangle(axis: plt.Axes) -> None:
    vertices = atlas.TERNARY_VERTICES * 1.06 + np.asarray([0.0, 2.0])
    labels = (
        ("H$_2$O", vertices[0], (-0.025, -0.025), "right", "top"),
        ("Hf", vertices[1], (0.0, -0.060), "center", "top"),
        ("TEA", vertices[2], (0.0, 0.048), "center", "bottom"),
    )
    for text_value, vertex, offset, horizontal, vertical in labels:
        axis.text(
            vertex[0] + offset[0],
            vertex[1] + offset[1],
            text_value,
            ha=horizontal,
            va=vertical,
            fontsize=7.2,
            fontweight="bold",
            color="#333C3F",
            zorder=12,
        )


def draw_phase_legend(axis: plt.Axes) -> None:
    axis.axis("off")
    probability_axis = axis.inset_axes([0.01, 0.28, 0.15, 0.24])
    gradient = np.linspace(0, 1, 256).reshape(1, -1)
    probability_axis.imshow(
        gradient, aspect="auto", cmap=atlas.PROBABILITY_CMAP
    )
    probability_axis.set_xticks([0, 255], ["0", "1"], fontsize=6.8)
    probability_axis.set_yticks([])
    probability_axis.tick_params(length=0, pad=1)
    probability_axis.spines[:].set_visible(False)
    axis.text(
        0.01,
        0.72,
        "ensemble outcome score",
        transform=axis.transAxes,
        fontsize=7.1,
        fontweight="bold",
        va="bottom",
    )
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.7,
               markerfacecolor="#515B5F", markeredgecolor="#202629",
               label="MOL detected"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.7,
               markerfacecolor="white", markeredgecolor="#202629",
               label="MOL not detected"),
        Line2D([0], [0], marker="D", linestyle="none", markersize=4.5,
               markerfacecolor="#173F5F", markeredgecolor="#173F5F",
               label="BBC target"),
        Line2D([0], [0], marker="s", linestyle="none", markersize=4.5,
               markerfacecolor="#DEA927", markeredgecolor="#6F5310",
               label="BBC mixed"),
        Line2D([0], [0], marker="x", linestyle="none", markersize=4.7,
               markeredgecolor="#4E8F84", label="BBC other"),
    ]
    axis.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.49, 0.46),
        ncol=5,
        frameon=False,
        fontsize=6.8,
        handletextpad=0.35,
        columnspacing=1.05,
    )
    axis.text(
        0.995,
        0.72,
        "pale / dashed: weak support",
        transform=axis.transAxes,
        fontsize=6.7,
        color="#4B565A",
        va="center",
        ha="right",
    )
def style_axis(axis: plt.Axes, show_ylabel: bool) -> None:
    axis.set_ylim(0.35, 1.025)
    axis.set_yticks([0.4, 0.6, 0.8, 1.0])
    axis.set_yticklabels(["40", "60", "80", "100"] if show_ylabel else [])
    axis.axhline(
        0.5,
        color="#AAB2B4",
        linewidth=0.65,
        linestyle=":",
        zorder=0,
    )
    axis.grid(axis="y", color="#E1E5E7", linewidth=0.5, zorder=0)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#556267")
    axis.tick_params(axis="both", labelsize=7.4, length=2.8, pad=2)
    if show_ylabel:
        axis.set_ylabel("metric / %", fontsize=8.0, labelpad=3)
    axis.set_xlabel("cumulative experiments", fontsize=8.0, labelpad=3)


def draw_learning_curve(
    axis: plt.Axes,
    frame: pd.DataFrame,
    system: str,
    panel: str,
    show_ylabel: bool,
) -> None:
    subset = frame.loc[frame["system"].eq(system)].sort_values("stage_index")
    x = subset["cumulative_experiments"].to_numpy(float)

    accuracy = subset["initial_roc_auc_mean"].to_numpy(float)
    accuracy_lo = subset["initial_roc_auc_q05"].to_numpy(float)
    accuracy_hi = subset["initial_roc_auc_q95"].to_numpy(float)
    convergence = subset["map_completeness_point"].to_numpy(float)
    convergence_lo = subset["map_completeness_q05"].to_numpy(float)
    convergence_hi = subset["map_completeness_q95"].to_numpy(float)

    axis.fill_between(
        x,
        accuracy_lo,
        accuracy_hi,
        color=COLORS[system],
        alpha=0.14,
        linewidth=0,
        zorder=1,
    )
    axis.plot(
        x,
        accuracy,
        color=COLORS[system],
        linewidth=1.45,
        marker="o",
        markersize=3.0,
        markeredgecolor="white",
        markeredgewidth=0.45,
        zorder=4,
    )
    axis.fill_between(
        x,
        convergence_lo,
        convergence_hi,
        color=CONVERGENCE,
        alpha=0.08,
        linewidth=0,
        zorder=1,
    )
    axis.plot(
        x,
        convergence,
        color=CONVERGENCE,
        linewidth=1.35,
        linestyle=(0, (3.2, 1.8)),
        marker="s",
        markersize=2.8,
        markerfacecolor="white",
        markeredgewidth=0.65,
        zorder=5,
    )

    # Label the acquisition stages without crowding the ten-cycle histories.
    if len(subset) > 6:
        tick_indices = np.array([0, 2, 4, 6, 8, 10])
    else:
        tick_indices = np.arange(len(subset))
    axis.set_xticks(x[tick_indices])
    axis.set_xticklabels(
        [
            f"{subset.iloc[index]['stage']}\n{int(x[index])}"
            for index in tick_indices
        ]
    )
    style_axis(axis, show_ylabel)
    axis.text(
        0.99,
        1.055,
        f"map convergence  {convergence[0] * 100:.0f}% \u2192 100%",
        transform=axis.transAxes,
        fontsize=7.0,
        color="#5B666A",
        ha="right",
        va="bottom",
    )


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(METRICS)
    audits = {system: atlas.model_audit(system) for system in atlas.SYSTEMS}
    common_samples = atlas.common_domain_samples(audits)
    common_summary = atlas.make_common_domain_summary(
        audits, common_samples
    )
    support_sensitivity = atlas.make_common_support_sensitivity(
        audits, common_samples
    )
    support_sensitivity.to_csv(
        atlas.OUTPUT / "common_support_phase_fraction_sensitivity.csv",
        index=False,
    )
    atlas.write_outputs(audits, common_summary)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.0,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    figure = plt.figure(figsize=(7.18, 6.58), facecolor="white")
    outer = figure.add_gridspec(
        3,
        1,
        height_ratios=[2.65, 0.46, 1.78],
        hspace=0.14,
        left=0.055,
        right=0.995,
        top=0.975,
        bottom=0.135,
    )

    top_grid = outer[0].subgridspec(1, 3, wspace=0.14)
    top_axes = []
    top_specs = []
    for column, system in enumerate(atlas.SYSTEMS):
        spec = top_grid[0, column]
        axis = figure.add_subplot(spec)
        draw_phase_panel(axis, audits[system], common_summary, system)
        top_axes.append(axis)
        top_specs.append(spec)
    label_first_triangle(top_axes[0])
    phase_legend_axis = figure.add_subplot(outer[1])
    draw_phase_legend(phase_legend_axis)

    lower = outer[2].subgridspec(1, 3, wspace=0.14)
    lower_axes = []
    lower_specs = []
    for column, (system, letter) in enumerate(
        zip(atlas.SYSTEMS, ("d", "e", "f"))
    ):
        spec = lower[0, column]
        axis = figure.add_subplot(spec)
        draw_learning_curve(
            axis, metrics, system, letter, column == 0
        )
        lower_axes.append(axis)
        lower_specs.append(spec)

    # Increase the separation between the upper annotations and panels a--c,
    # while bringing their symbol/probability legend directly beneath the
    # panels and away from the d--f titles.
    figure.canvas.draw()
    for axis in top_axes:
        box = axis.get_position()
        axis.set_position([box.x0, box.y0 - 0.020, box.width, box.height])
    legend_box = phase_legend_axis.get_position()
    phase_legend_axis.set_position(
        [legend_box.x0, legend_box.y0 + 0.040, legend_box.width, legend_box.height]
    )

    # Panel headers are anchored to a shared three-column guide instead of to
    # aspect-adjusted axes. This makes a/d, b/e, and c/f vertically aligned.
    figure.canvas.draw()
    for column, (system, letter) in enumerate(
        zip(atlas.SYSTEMS, ("a", "b", "c"))
    ):
        cell = top_specs[column].get_position(figure)
        axis_box = top_axes[column].get_position()
        figure.text(
            cell.x0,
            axis_box.y1 + 0.172 * axis_box.height,
            f"{letter}  {system}",
            fontsize=10.0,
            fontweight="bold",
            color=COLORS[system],
            ha="left",
            va="bottom",
        )
    for column, (system, letter) in enumerate(
        zip(atlas.SYSTEMS, ("d", "e", "f"))
    ):
        cell = lower_specs[column].get_position(figure)
        axis_box = lower_axes[column].get_position()
        figure.text(
            cell.x0,
            axis_box.y1 + 0.055 * axis_box.height,
            f"{letter}  {system}",
            fontsize=10.0,
            fontweight="bold",
            color=COLORS[system],
            ha="left",
            va="bottom",
        )

    handles = [
        Line2D(
            [0],
            [0],
            color="#667579",
            marker="o",
            markersize=3.2,
            linewidth=1.4,
            label="fixed-initial grouped ROC-AUC",
        ),
        Line2D(
            [0],
            [0],
            color=CONVERGENCE,
            marker="s",
            markerfacecolor="white",
            markersize=3.0,
            linewidth=1.35,
            linestyle=(0, (3.2, 1.8)),
            label="convergence to completed synthesis map",
        ),
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.020),
        ncol=2,
        frameon=False,
        fontsize=7.2,
        handlelength=2.7,
        columnspacing=2.0,
    )
    metrics.to_csv(OUTPUT / "active_learning_map_recovery_plotted.csv", index=False)
    layout = {
        "top_axes": {
            system: list(top_axes[index].get_position().bounds)
            for index, system in enumerate(atlas.SYSTEMS)
        },
        "bottom_axes": {
            system: list(lower_axes[index].get_position().bounds)
            for index, system in enumerate(atlas.SYSTEMS)
        },
        "center_difference_top_minus_bottom": {
            system: (
                top_axes[index].get_position().x0
                + top_axes[index].get_position().width / 2
                - lower_axes[index].get_position().x0
                - lower_axes[index].get_position().width / 2
            )
            for index, system in enumerate(atlas.SYSTEMS)
        },
        "shared_column_wspace": 0.14,
        "triangle_scale": 1.06,
    }
    (OUTPUT / "figure3_panel_layout_audit.json").write_text(
        json.dumps(layout, indent=2) + "\n", encoding="utf-8"
    )
    base = OUTPUT / "figure3_phase_atlas_with_active_learning_v15"
    figure.savefig(base.with_suffix(".png"), dpi=600, facecolor="white")
    figure.savefig(base.with_suffix(".pdf"), facecolor="white")
    figure.savefig(base.with_suffix(".svg"), facecolor="white")
    plt.close(figure)
    print(base.with_suffix(".png").relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
