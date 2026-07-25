from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hf_mol.data import FRACTION_COLUMNS, load_formulations
from hf_mol.landscapes import (
    direct_transform,
    fitted_direct_field,
    formulation_groups,
    labels_from_formulations,
    marginal_grid,
    marginal_mean,
    optimized_descriptor_gate,
    repeated_grouped_validation,
)
from hf_mol.preassociation import calculated_site_occupancy, fit_dai_exchange


COLORS = {"NTB": "#168f91", "BTB": "#ed6f40"}
INK = "#173747"
GRID = "#dedbd3"
UNSUPPORTED = "#eceae4"
ML_BOUNDARY = "#e5aa3d"
P_BOUNDARY = "#164f6b"
P_CMAP = LinearSegmentedColormap.from_list(
    "site_occupancy",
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

matplotlib.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 8.5,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def panel_letter(axis: plt.Axes, letter: str, x: float = -0.14) -> None:
    axis.text(
        x,
        1.04,
        letter,
        transform=axis.transAxes,
        fontsize=12,
        va="bottom",
        color="black",
        clip_on=False,
    )


def cropped_rgba(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGBA")
    alpha = np.asarray(image)[:, :, 3]
    rows, columns = np.nonzero(alpha > 5)
    if len(rows):
        image = image.crop(
            (
                int(columns.min()),
                int(rows.min()),
                int(columns.max()) + 1,
                int(rows.max()) + 1,
            )
        )
    return np.asarray(image)


def build_results() -> dict[str, dict[str, object]]:
    nmr = pd.read_csv(ROOT / "data" / "processed" / "linker_exchange_nmr.csv")
    results: dict[str, dict[str, object]] = {}
    for system in ("NTB", "BTB"):
        frame = load_formulations(system)
        exchange_rows = nmr.loc[nmr["linker"] == system]
        fit = fit_dai_exchange(
            exchange_rows["solution_linker_to_formic_acid_ratio"],
            exchange_rows["recovered_solid_linker_to_formic_acid_ratio"],
        )
        sample_p = calculated_site_occupancy(
            frame["hf_mM"],
            frame["linker_mM"],
            frame["formic_acid_M"],
            fit.molecular_exchange_coefficient,
        )
        labels = labels_from_formulations(frame)
        groups = formulation_groups(frame)
        gate = optimized_descriptor_gate(labels, sample_p, groups)

        grid = marginal_grid(frame, system)
        recipes = np.asarray(grid["recipes"], dtype=float)
        stock = {
            "NTB": {"hf": 24.1, "linker": 13.0, "acid": 26.5},
            "BTB": {"hf": 24.1, "linker": 11.4, "acid": 26.5},
        }[system]
        grid_p = calculated_site_occupancy(
            recipes[:, FRACTION_COLUMNS.index("hf_fraction")] * stock["hf"],
            recipes[:, FRACTION_COLUMNS.index("linker_fraction")]
            * stock["linker"],
            recipes[:, FRACTION_COLUMNS.index("formic_acid_fraction")]
            * stock["acid"],
            fit.molecular_exchange_coefficient,
        )
        p_mean = marginal_mean(grid_p, grid)

        ml_validation = repeated_grouped_validation(
            frame,
            system,
            direct_transform(system),
        )
        ml_xx, ml_yy, ml_probability = fitted_direct_field(
            frame,
            system,
            resolution=141,
        )
        results[system] = {
            "frame": frame,
            "fit": fit,
            "gate": gate,
            "grid": grid,
            "p_mean": p_mean,
            "ml_threshold": ml_validation.threshold,
            "ml_xx": ml_xx,
            "ml_yy": ml_yy,
            "ml_probability": ml_probability,
        }
    return results


def plot_structures(axis: plt.Axes) -> None:
    axis.axis("off")
    axis.set_title("Linker structures", fontsize=10.2, pad=2)
    for left, system in ((0.02, "NTB"), (0.52, "BTB")):
        inset = axis.inset_axes([left, 0.02, 0.46, 0.84])
        inset.imshow(
            cropped_rgba(ROOT / "assets" / "ligands" / f"{system.lower()}.png")
        )
        inset.axis("off")
        inset.set_title(
            rf"H$_3${system}",
            color=COLORS[system],
            fontsize=10.5,
            pad=1,
        )


def plot_exchange(axis: plt.Axes, results: dict[str, dict[str, object]]) -> None:
    ratio = (
        results["BTB"]["fit"].molecular_exchange_coefficient
        / results["NTB"]["fit"].molecular_exchange_coefficient
    )
    axis.set_title(
        "Competitive linker exchange, 105 \N{DEGREE SIGN}C\n"
        rf"$K_{{\mathrm{{Dai}}}}$(BTB) / $K_{{\mathrm{{Dai}}}}$(NTB) = {ratio:.2f}",
        fontsize=9.3,
        pad=4,
    )
    for y, system in ((1, "NTB"), (0, "BTB")):
        coefficient = results[system]["fit"].site_exchange_coefficient
        axis.barh(
            y,
            coefficient,
            height=0.28,
            color=COLORS[system],
            edgecolor="white",
            linewidth=0.6,
        )
    axis.set_yticks(
        [1, 0],
        [
            f"NTB  {results['NTB']['fit'].site_exchange_coefficient:.2f}",
            f"BTB  {results['BTB']['fit'].site_exchange_coefficient:.2f}",
        ],
    )
    axis.set_xlim(0, 8.65)
    axis.set_ylim(-0.55, 1.55)
    axis.set_xlabel(r"Physical site coefficient, $K_{\mathrm{Dai}}/3$")
    axis.grid(axis="x", color=GRID, linewidth=0.55)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)


def contour_if_crossed(
    axis: plt.Axes,
    xx: np.ndarray,
    yy: np.ndarray,
    values: np.ndarray,
    level: float,
    **kwargs,
) -> None:
    finite = values[np.isfinite(values)]
    if finite.size and finite.min() < level < finite.max():
        axis.contour(xx, yy, values, levels=[level], **kwargs)


def plot_occupancy(
    axis: plt.Axes,
    system: str,
    result: dict[str, object],
) -> object:
    grid = result["grid"]
    axes = AXES[system]
    xx = np.asarray(grid["xx"]) * axes["x_scale"]
    yy = np.asarray(grid["yy"]) * axes["y_scale"]
    displayed = np.asarray(grid["displayed"], dtype=bool)
    p_percent = 100.0 * np.asarray(result["p_mean"])
    mesh = axis.pcolormesh(
        xx,
        yy,
        np.ma.masked_where(~displayed, p_percent),
        cmap=P_CMAP,
        norm=LogNorm(vmin=0.03, vmax=5.0),
        shading="auto",
        rasterized=True,
    )

    ml_xx = result["ml_xx"] * axes["x_scale"]
    ml_yy = result["ml_yy"] * axes["y_scale"]
    contour_if_crossed(
        axis,
        ml_xx,
        ml_yy,
        result["ml_probability"],
        result["ml_threshold"],
        colors=["white"],
        linewidths=3.0,
    )
    contour_if_crossed(
        axis,
        ml_xx,
        ml_yy,
        result["ml_probability"],
        result["ml_threshold"],
        colors=[ML_BOUNDARY],
        linewidths=1.7,
    )
    gate_percent = 100.0 * result["gate"]["threshold"]
    contour_if_crossed(
        axis,
        xx,
        yy,
        np.where(displayed, p_percent, np.nan),
        gate_percent,
        colors=["white"],
        linewidths=2.8,
        linestyles="--",
    )
    contour_if_crossed(
        axis,
        xx,
        yy,
        np.where(displayed, p_percent, np.nan),
        gate_percent,
        colors=[P_BOUNDARY],
        linewidths=1.35,
        linestyles="--",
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


def plot_discrimination(
    axis: plt.Axes,
    results: dict[str, dict[str, object]],
) -> None:
    systems = ("NTB", "BTB")
    aucs = [results[system]["gate"]["roc_auc"] for system in systems]
    axis.bar(
        [0, 1],
        aucs,
        width=0.50,
        color=[COLORS[system] for system in systems],
        edgecolor="white",
    )
    for x, value in enumerate(aucs):
        axis.text(x, value + 0.012, f"{value:.3f}", ha="center", color=INK)
    axis.set(
        ylim=(0.5, 0.9),
        xticks=[0, 1],
        xticklabels=systems,
        ylabel="ROC-AUC",
    )
    axis.set_title(
        r"Threshold-free $p_{\mathrm{calc}}$ discrimination",
        fontsize=9.2,
        pad=5,
    )
    axis.grid(axis="y", color=GRID, linewidth=0.55)
    axis.spines[["top", "right"]].set_visible(False)
    for x, system in enumerate(systems):
        axis.text(
            x,
            -0.13,
            rf"$p^*$ = {100 * results[system]['gate']['threshold']:.3f}%",
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="top",
            color=COLORS[system],
            fontsize=7.4,
            clip_on=False,
        )


def main() -> None:
    results = build_results()
    figure = plt.figure(figsize=(7.25, 6.05), facecolor="white")
    outer = figure.add_gridspec(
        2,
        1,
        height_ratios=(0.90, 1.18),
        hspace=0.34,
        left=0.055,
        right=0.96,
        top=0.95,
        bottom=0.13,
    )
    top = outer[0].subgridspec(1, 2, width_ratios=(1.42, 1.0), wspace=0.22)
    bottom = outer[1].subgridspec(1, 3, width_ratios=(1, 1, 0.90), wspace=0.38)

    structure_axis = figure.add_subplot(top[0, 0])
    plot_structures(structure_axis)
    panel_letter(structure_axis, "a", x=-0.04)
    exchange_axis = figure.add_subplot(top[0, 1])
    plot_exchange(exchange_axis, results)
    panel_letter(exchange_axis, "b", x=-0.16)

    meshes = []
    occupancy_axes = []
    for column, system in enumerate(("NTB", "BTB")):
        axis = figure.add_subplot(bottom[0, column])
        meshes.append(plot_occupancy(axis, system, results[system]))
        occupancy_axes.append(axis)
        panel_letter(axis, "c" if column == 0 else "d", x=-0.18)
    discrimination_axis = figure.add_subplot(bottom[0, 2])
    plot_discrimination(discrimination_axis, results)
    panel_letter(discrimination_axis, "e", x=-0.20)

    color_axis = figure.add_axes([0.12, 0.055, 0.47, 0.018])
    colorbar = figure.colorbar(meshes[0], cax=color_axis, orientation="horizontal")
    colorbar.set_ticks([0.03, 0.1, 0.3, 1.0, 3.0])
    colorbar.set_ticklabels(["0.03", "0.10", "0.30", "1.0", "3.0"])
    colorbar.set_label(
        r"Calculated site occupancy, $p_{\mathrm{calc}}$ (%)",
        labelpad=3,
    )
    figure.text(
        0.12,
        0.086,
        r"Gold: ML boundary; navy dashed: $p_{\mathrm{calc}} = p^*$",
        fontsize=7.4,
        color=INK,
    )

    output = ROOT / "outputs" / "figure3"
    output.mkdir(parents=True, exist_ok=True)
    for suffix, dpi in (("png", 600), ("pdf", None), ("svg", None)):
        figure.savefig(
            output / f"figure3.{suffix}",
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(figure)

    report = {
        system: {
            "exchange_fit": results[system]["fit"].as_dict(),
            "p_calc_gate": results[system]["gate"],
            "ml_boundary_threshold": results[system]["ml_threshold"],
            "nuisance_components": results[system]["grid"]["nuisance_components"],
            "support_cutoff": results[system]["grid"]["support_cutoff"],
        }
        for system in ("NTB", "BTB")
    }
    (output / "figure3_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print("outputs/figure3/figure3.png")


if __name__ == "__main__":
    main()
