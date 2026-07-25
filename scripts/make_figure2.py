from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hf_mol.data import load_formulations
from hf_mol.landscapes import (
    DIRECT_AXES,
    bootstrap_validation,
    component_response,
    direct_transform,
    fitted_direct_field,
    full_composition_transform,
    labels_from_formulations,
    repeated_grouped_validation,
)


COLORS = {"NTB": "#168f91", "BTB": "#ed6f40"}
INK = "#173747"
GRID = "#ddd9cf"
UNSUPPORTED = "#eeece6"
BOUNDARY = "#e5aa3d"
FIELD_CMAP = LinearSegmentedColormap.from_list(
    "crystallization_probability",
    ["#fbf8e9", "#dcebe1", "#95c9ba", "#3a9998", "#17465b"],
)
AXES = {
    "NTB": {
        "x_scale": 26.5,
        "y_scale": 24.1,
        "xlabel": "Nominal added formic acid (M)",
        "ylabel": "Nominal Hf precursor (mM)",
    },
    "BTB": {
        "x_scale": 11.4,
        "y_scale": 26.5,
        "xlabel": "Nominal added BTB linker (mM)",
        "ylabel": "Nominal added formic acid (M)",
    },
}
COMPONENT_LABELS = {
    "water_fraction": r"H$_2$O",
    "hf_fraction": "Hf",
    "linker_fraction": "Linker",
    "formic_acid_fraction": "FA",
    "tea_fraction": "TEA",
}

matplotlib.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 8.2,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def panel_letter(axis: plt.Axes, letter: str, x: float = -0.16) -> None:
    axis.text(
        x,
        1.055,
        letter,
        transform=axis.transAxes,
        fontsize=12,
        va="bottom",
        color="black",
        clip_on=False,
    )


def build_results() -> dict[str, dict[str, object]]:
    results: dict[str, dict[str, object]] = {}
    for index, system in enumerate(("NTB", "BTB")):
        frame = load_formulations(system)
        direct = repeated_grouped_validation(
            frame,
            system,
            direct_transform(system),
        )
        full = repeated_grouped_validation(
            frame,
            system,
            full_composition_transform,
        )
        xx, yy, probability = fitted_direct_field(frame, system)
        results[system] = {
            "frame": frame,
            "direct": direct,
            "full": full,
            "direct_bootstrap": bootstrap_validation(
                frame,
                direct,
                seed=20260721 + 100 + index,
            ),
            "full_bootstrap": bootstrap_validation(
                frame,
                full,
                seed=20260721 + 200 + index,
            ),
            "xx": xx,
            "yy": yy,
            "probability": probability,
            "response": component_response(frame, system),
        }
    return results


def plot_map(
    axis: plt.Axes,
    system: str,
    result: dict[str, object],
) -> object:
    axes = AXES[system]
    xx = result["xx"] * axes["x_scale"]
    yy = result["yy"] * axes["y_scale"]
    probability = result["probability"]
    mesh = axis.pcolormesh(
        xx,
        yy,
        np.ma.masked_invalid(probability),
        cmap=FIELD_CMAP,
        norm=Normalize(0, 1),
        shading="auto",
        rasterized=True,
    )
    threshold = result["direct"].threshold
    finite = probability[np.isfinite(probability)]
    if finite.min() < threshold < finite.max():
        axis.contour(
            xx,
            yy,
            probability,
            levels=[threshold],
            colors=["white"],
            linewidths=3.0,
        )
        axis.contour(
            xx,
            yy,
            probability,
            levels=[threshold],
            colors=[BOUNDARY],
            linewidths=1.75,
        )

    frame = result["frame"]
    labels = labels_from_formulations(frame)
    x_name, y_name = DIRECT_AXES[system]
    x = frame[x_name].to_numpy(float) * axes["x_scale"]
    y = frame[y_name].to_numpy(float) * axes["y_scale"]
    axis.scatter(
        x[labels == 0],
        y[labels == 0],
        s=27,
        facecolor="white",
        edgecolor=INK,
        linewidth=0.85,
        zorder=6,
    )
    axis.scatter(
        x[labels == 1],
        y[labels == 1],
        s=27,
        facecolor=INK,
        edgecolor="white",
        linewidth=0.55,
        zorder=7,
    )
    axis.set(
        xlabel=axes["xlabel"],
        ylabel=axes["ylabel"],
        title=system,
    )
    axis.title.set_color(COLORS[system])
    axis.set_facecolor(UNSUPPORTED)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_box_aspect(1)
    return mesh


def plot_response(axis: plt.Axes, results: dict[str, dict[str, object]]) -> None:
    combined = pd.concat(
        [
            result["response"].assign(system=system)
            for system, result in results.items()
        ],
        ignore_index=True,
    )
    order = (
        combined.groupby("component")["normalized_absolute_response"]
        .max()
        .sort_values(ascending=False)
        .index.tolist()
    )
    positions = np.arange(len(order), dtype=float)
    for system, offset in (("NTB", -0.16), ("BTB", 0.16)):
        values = (
            combined.loc[combined["system"] == system]
            .set_index("component")
            .loc[order, "normalized_absolute_response"]
        )
        axis.barh(
            positions + offset,
            values,
            height=0.27,
            color=COLORS[system],
            edgecolor="white",
            linewidth=0.55,
            label=system,
        )
    axis.set_yticks(positions, [COMPONENT_LABELS[item] for item in order])
    axis.invert_yaxis()
    axis.set_xlabel(r"Normalized mean $|\Delta P|$")
    axis.set_title("Full-composition response", loc="left", fontsize=9.4)
    axis.grid(axis="x", color=GRID, linewidth=0.55)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncol=2)


def plot_validation(
    axis: plt.Axes,
    results: dict[str, dict[str, object]],
) -> None:
    positions = [0.0, 0.72, 1.85, 2.57]
    entries = [
        ("NTB", "direct", "NTB\n2D"),
        ("NTB", "full", "NTB\nFull"),
        ("BTB", "direct", "BTB\n2D"),
        ("BTB", "full", "BTB\nFull"),
    ]
    for position, (system, model, _) in zip(positions, entries, strict=True):
        bootstrap = results[system][f"{model}_bootstrap"]
        for metric, offset in (("balanced_accuracy", -0.115), ("roc_auc", 0.115)):
            entry = bootstrap[metric]
            filled = metric == "roc_auc"
            axis.bar(
                position + offset,
                entry["estimate"],
                width=0.22,
                facecolor=COLORS[system] if filled else "white",
                edgecolor=COLORS[system],
                linewidth=1.15,
            )
            axis.errorbar(
                position + offset,
                entry["estimate"],
                yerr=entry["bootstrap_sd"],
                fmt="none",
                ecolor=INK,
                elinewidth=1.05,
                capsize=2.7,
            )
    axis.axhline(0.5, color="#6f777b", linewidth=0.8, linestyle=":")
    axis.axvline(1.285, color=GRID, linewidth=0.8)
    axis.set(
        xlim=(-0.42, 2.99),
        ylim=(0, 1.03),
        xticks=positions,
        xticklabels=[entry[2] for entry in entries],
        yticks=[0, 0.5, 1.0],
        ylabel="Score",
    )
    axis.set_title("Matched validation", loc="left", fontsize=9.4)
    axis.grid(axis="y", color=GRID, linewidth=0.55)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(
        handles=[
            Patch(facecolor="white", edgecolor=INK, label="BA"),
            Patch(facecolor=INK, edgecolor=INK, label="ROC-AUC"),
        ],
        loc="lower right",
        bbox_to_anchor=(1, 1.01),
        ncol=2,
    )


def main() -> None:
    results = build_results()
    figure = plt.figure(figsize=(7.25, 5.55), facecolor="white")
    outer = figure.add_gridspec(
        2,
        1,
        height_ratios=(1.08, 0.72),
        hspace=0.41,
        left=0.09,
        right=0.94,
        top=0.895,
        bottom=0.095,
    )
    top = outer[0].subgridspec(1, 3, width_ratios=(1, 1, 0.045), wspace=0.28)
    bottom = outer[1].subgridspec(1, 2, width_ratios=(1.22, 1.13), wspace=0.34)

    mesh = None
    for column, system in enumerate(("NTB", "BTB")):
        axis = figure.add_subplot(top[0, column])
        mesh = plot_map(axis, system, results[system])
        panel_letter(axis, "a" if column == 0 else "b")
    color_axis = figure.add_subplot(top[0, 2])
    colorbar = figure.colorbar(mesh, cax=color_axis)
    colorbar.ax.set_title(r"$P$(crystal)", fontsize=7.7, pad=6)

    response_axis = figure.add_subplot(bottom[0, 0])
    plot_response(response_axis, results)
    panel_letter(response_axis, "c", x=-0.12)
    validation_axis = figure.add_subplot(bottom[0, 1])
    plot_validation(validation_axis, results)
    panel_letter(validation_axis, "d", x=-0.19)

    figure.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor="white",
                markeredgecolor=INK,
                label="PXRD-",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor=INK,
                markeredgecolor="white",
                label="PXRD+",
            ),
            Line2D([0], [0], color=BOUNDARY, linewidth=1.8, label="2D boundary"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.49, 0.985),
        ncol=3,
        fontsize=7.5,
    )

    output = ROOT / "outputs" / "figure2"
    output.mkdir(parents=True, exist_ok=True)
    for suffix, dpi in (("png", 600), ("pdf", None), ("svg", None)):
        figure.savefig(
            output / f"figure2.{suffix}",
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(figure)

    report = {
        system: {
            model: {
                "balanced_accuracy": results[system][model].balanced_accuracy,
                "roc_auc": results[system][model].roc_auc,
                "threshold": results[system][model].threshold,
                "bootstrap": results[system][f"{model}_bootstrap"],
            }
            for model in ("direct", "full")
        }
        for system in ("NTB", "BTB")
    }
    (output / "figure2_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print("outputs/figure2/figure2.png")


if __name__ == "__main__":
    main()
