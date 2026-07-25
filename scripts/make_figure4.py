from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hf_mol.bbc import fitted_bbc_field, target_lattice_labels, validate_bbc_field
from hf_mol.data import load_formulations


INK = "#17384d"
NAVY = "#173f5f"
TEAL = "#5f918b"
GOLD = "#dda524"
GRAY = "#aeb8bb"
LIGHT_GRAY = "#c8ced0"
WHITE = "#ffffff"
BLACK = "#111111"
GRID = "#d8ddd9"
FIELD_CMAP = LinearSegmentedColormap.from_list(
    "bbc_occurrence",
    ["#fbf8e9", "#dcebe1", "#95c9ba", "#3a9998", "#17465b"],
)
BLOCKS = ["initial", "block_1", "block_2", "block_3", "block_4"]
BLOCK_LABELS = {
    "initial": "Initial",
    "block_1": "Block 1",
    "block_2": "Block 2",
    "block_3": "Block 3",
    "block_4": "Block 4",
}
CLASS_COLORS = {
    "no_target_signature": LIGHT_GRAY,
    "mixed_phase": GOLD,
    "other_crystalline": TEAL,
    "target_phase": NAVY,
}
CLASS_LABELS = {
    "no_target_signature": "No target signature",
    "mixed_phase": "Mixed phase",
    "other_crystalline": "Other crystalline",
    "target_phase": "Target phase",
}

matplotlib.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 8.0,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.linewidth": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def clean_axis(axis: plt.Axes, grid_axis: str | None = None) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(INK)
    axis.tick_params(colors=INK, width=0.9, direction="out", length=3)
    if grid_axis:
        axis.grid(axis=grid_axis, color=GRID, linewidth=0.55)


def cropped_rgba(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGBA")
    array = np.asarray(image)
    visible = (array[:, :, 3] > 5) & (array[:, :, :3].min(axis=2) < 248)
    if visible.any():
        rows, columns = np.where(visible)
        image = image.crop(
            (
                int(columns.min()),
                int(rows.min()),
                int(columns.max()) + 1,
                int(rows.max()) + 1,
            )
        )
    return np.asarray(image)


def plot_structure(axis: plt.Axes) -> None:
    axis.axis("off")
    axis.imshow(cropped_rgba(ROOT / "assets" / "ligands" / "bbc.png"))
    axis.text(
        0.05,
        0.02,
        "BBC",
        transform=axis.transAxes,
        fontsize=10.5,
        color=BLACK,
        va="bottom",
    )


def plot_ledger(axis: plt.Axes, frame: pd.DataFrame) -> list[dict[str, object]]:
    axis.axis("off")
    rows = 7
    tile = 0.90
    gap = 0.95
    cursor = 0.0
    report = []
    for block_name in BLOCKS:
        block = frame.loc[frame["acquisition_block"] == block_name]
        categories = block["pxrd_class"].to_numpy(str)
        width = int(np.ceil(len(block) / rows))
        lattice_count = int(target_lattice_labels(block).sum())
        target_count = int(block["pxrd_class"].eq("target_phase").sum())
        report.append(
            {
                "block": block_name,
                "experiments": int(len(block)),
                "target_lattice_present": lattice_count,
                "target_phase": target_count,
            }
        )
        axis.text(
            cursor + width / 2,
            rows + 0.27,
            f"{BLOCK_LABELS[block_name]}\n{lattice_count}/{len(block)}",
            ha="center",
            va="bottom",
            fontsize=7.25,
            color=BLACK,
            linespacing=1.02,
        )
        for index, category in enumerate(categories):
            column = index // rows
            row = rows - 1 - index % rows
            axis.add_patch(
                Rectangle(
                    (cursor + column + (1 - tile) / 2, row + (1 - tile) / 2),
                    tile,
                    tile,
                    facecolor=CLASS_COLORS[category],
                    edgecolor=WHITE,
                    linewidth=0.52,
                )
            )
        cursor += width + gap
    axis.set_xlim(-0.12, cursor - gap + 0.12)
    axis.set_ylim(-1.10, rows + 1.12)
    axis.set_aspect("equal", adjustable="box")
    axis.legend(
        handles=[
            Patch(
                facecolor=CLASS_COLORS[key],
                edgecolor=WHITE,
                label=CLASS_LABELS[key],
            )
            for key in CLASS_LABELS
        ],
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.50, -0.035),
        columnspacing=1.15,
        handletextpad=0.35,
        fontsize=6.15,
        borderaxespad=0,
    )
    return report


def plot_pxrd(axis: plt.Axes) -> list[dict[str, str]]:
    table = pd.read_csv(
        ROOT / "data" / "processed" / "bbc_representative_pxrd.csv"
    )
    order = [
        "target_phase",
        "other_crystalline",
        "mixed_phase",
        "no_target_signature",
    ]
    spacing = 1.08
    report = []
    for trace_index, pxrd_class in enumerate(order):
        trace = table.loc[table["pxrd_class"] == pxrd_class].sort_values(
            "two_theta_degree"
        )
        offset = trace_index * spacing
        x = trace["two_theta_degree"].to_numpy(float)
        y = trace["processed_normalized_intensity"].to_numpy(float)
        axis.plot(x, y + offset, color=CLASS_COLORS[pxrd_class], lw=1.25)
        label_x = 17.7
        label_y = float(np.interp(label_x, x, y)) + offset + 0.10
        axis.text(
            label_x,
            label_y,
            CLASS_LABELS[pxrd_class],
            color=BLACK,
            fontsize=7.0,
            va="bottom",
            bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.86, "pad": 0.4},
        )
        report.append(
            {
                "sample_id": str(trace["sample_id"].iloc[0]),
                "pxrd_class": pxrd_class,
            }
        )
    axis.set(
        xlim=(4, 20),
        ylim=(-0.08, (len(order) - 1) * spacing + 1.02),
        xlabel=r"$2\theta$ (degree, Cu K$_\alpha$)",
        ylabel="Normalized intensity + offset",
        yticks=[],
    )
    clean_axis(axis)
    return report


def plot_field(
    axis: plt.Axes,
    figure: plt.Figure,
    frame: pd.DataFrame,
) -> dict[str, float]:
    xx, yy, probability = fitted_bbc_field(frame)
    mesh = axis.pcolormesh(
        xx,
        yy,
        probability,
        cmap=FIELD_CMAP,
        vmin=0,
        vmax=1,
        shading="auto",
    )
    finite = probability[np.isfinite(probability)]
    if finite.min() < 0.5 < finite.max():
        axis.contour(
            xx,
            yy,
            probability,
            levels=[0.5],
            colors=[WHITE],
            linewidths=1.65,
        )

    labels = target_lattice_labels(frame).astype(bool)
    target_phase = frame["pxrd_class"].eq("target_phase").to_numpy(bool)
    axis.scatter(
        frame.loc[~labels, "hf_fraction"],
        frame.loc[~labels, "linker_fraction"],
        s=18,
        facecolor=WHITE,
        edgecolor="#6c7a80",
        linewidth=0.68,
        alpha=0.88,
        zorder=3,
    )
    axis.scatter(
        frame.loc[labels & ~target_phase, "hf_fraction"],
        frame.loc[labels & ~target_phase, "linker_fraction"],
        s=27,
        facecolor=GOLD,
        edgecolor="#735215",
        linewidth=0.72,
        zorder=4,
    )
    axis.scatter(
        frame.loc[target_phase, "hf_fraction"],
        frame.loc[target_phase, "linker_fraction"],
        s=39,
        marker="D",
        facecolor=NAVY,
        edgecolor=WHITE,
        linewidth=0.75,
        zorder=5,
    )
    axis.set(
        xlabel="Hf precursor stock fraction",
        ylabel="BBC stock fraction",
    )
    axis.grid(color=WHITE, linewidth=0.48, alpha=0.38)
    clean_axis(axis)
    colorbar = figure.colorbar(mesh, ax=axis, fraction=0.050, pad=0.025)
    colorbar.ax.set_title("P", fontsize=7.2, pad=4)
    axis.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor=WHITE,
                markeredgecolor="#6c7a80",
                label="No target signature",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor=GOLD,
                markeredgecolor="#735215",
                label="Target lattice present",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                linestyle="none",
                markerfacecolor=NAVY,
                markeredgecolor=WHITE,
                label="Target phase",
            ),
        ],
        loc="upper right",
        fontsize=6.4,
        frameon=True,
        facecolor=WHITE,
        edgecolor="none",
        framealpha=0.92,
    )
    validation = validate_bbc_field(frame)
    return {
        "balanced_accuracy_mean": validation.balanced_accuracy_mean,
        "balanced_accuracy_sd": validation.balanced_accuracy_sd,
        "roc_auc_mean": validation.roc_auc_mean,
        "roc_auc_sd": validation.roc_auc_sd,
    }


def plot_enrichment(axis: plt.Axes, frame: pd.DataFrame) -> list[dict[str, float]]:
    records = []
    for block_name in BLOCKS:
        block = frame.loc[frame["acquisition_block"] == block_name]
        count = int(block["pxrd_class"].eq("target_phase").sum())
        records.append(
            {
                "block": block_name,
                "experiments": int(len(block)),
                "target_phase": count,
                "fraction": count / len(block),
            }
        )
    positions = np.arange(len(records))
    fractions = np.asarray([record["fraction"] for record in records])
    axis.bar(
        positions,
        fractions,
        width=0.58,
        color=[LIGHT_GRAY, LIGHT_GRAY, NAVY, NAVY, NAVY],
        edgecolor=INK,
        linewidth=0.55,
    )
    axis.set_xticks(
        positions,
        [
            f"{'Initial' if i == 0 else f'B{i}'}\n"
            f"{record['target_phase']}/{record['experiments']}"
            for i, record in enumerate(records)
        ],
    )
    axis.set_ylim(0, 0.50)
    axis.set_yticks([0, 0.2, 0.4], ["0", "20", "40"])
    axis.set_ylabel("Target-phase outcomes (%)")
    clean_axis(axis, grid_axis="y")
    return records


def main() -> None:
    frame = load_formulations("BBC")
    figure = plt.figure(figsize=(7.25, 8.45), facecolor=WHITE)
    grid = figure.add_gridspec(
        3,
        10,
        height_ratios=[1.03, 1.08, 1.42],
        hspace=0.27,
        wspace=0.95,
    )
    axes = {
        "a": figure.add_subplot(grid[0, 0:3]),
        "b": figure.add_subplot(grid[0, 3:10]),
        "c": figure.add_subplot(grid[1, :]),
        "d": figure.add_subplot(grid[2, 0:6]),
        "e": figure.add_subplot(grid[2, 6:10]),
    }
    plot_structure(axes["a"])
    ledger = plot_ledger(axes["b"], frame)
    pxrd = plot_pxrd(axes["c"])
    field = plot_field(axes["d"], figure, frame)
    enrichment = plot_enrichment(axes["e"], frame)

    figure.subplots_adjust(left=0.09, right=0.965, top=0.955, bottom=0.085)
    c_position = axes["c"].get_position()
    axes["c"].set_position(
        [c_position.x0, c_position.y0 + 0.025, c_position.width, c_position.height]
    )
    e_position = axes["e"].get_position()
    axes["e"].set_position(
        [e_position.x0 + 0.055, e_position.y0, e_position.width - 0.055, e_position.height]
    )
    for letter, axis in axes.items():
        position = axis.get_position()
        figure.text(
            position.x0 - 0.045,
            position.y1 + 0.010,
            letter,
            fontsize=11.5,
            color=BLACK,
            va="top",
        )

    output = ROOT / "outputs" / "figure4"
    output.mkdir(parents=True, exist_ok=True)
    for suffix, dpi in (("png", 600), ("pdf", None), ("svg", None)):
        figure.savefig(
            output / f"figure4.{suffix}",
            dpi=dpi,
            bbox_inches="tight",
            facecolor=WHITE,
        )
    plt.close(figure)
    report = {
        "ledger": ledger,
        "representative_pxrd": pxrd,
        "field_validation": field,
        "target_phase_enrichment": enrichment,
    }
    (output / "figure4_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print("outputs/figure4/figure4.png")


if __name__ == "__main__":
    main()
