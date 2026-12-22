from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "bbc_structure"

INK = "#17252d"
NAVY = "#173f5f"
ORANGE = "#d96b3f"
WHITE = "#ffffff"

matplotlib.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 8.2,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.linewidth": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def clean_axis(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(INK)
    axis.tick_params(colors=INK, width=0.9, direction="out", length=3)


def plot_pxrd(axis: plt.Axes) -> dict[str, object]:
    profile = pd.read_csv(ROOT / "data" / "processed" / "hf_bbc_pxrd_comparison.csv")
    reflections = pd.read_csv(ROOT / "data" / "processed" / "hf_bbc_reflections.csv")
    x = profile["two_theta_deg"].to_numpy(float)
    experiment = profile["experimental_processed"].to_numpy(float)
    simulation = profile["finite_monolayer_debye"].to_numpy(float)

    trace_floor = 0.20
    trace_spacing = 1.15
    traces = [
        ("Simulation: finite monolayer", simulation, ORANGE, 1.35),
        ("Experimental PXRD", experiment, NAVY, 1.65),
    ]
    for index, (label, intensity, color, linewidth) in enumerate(traces):
        offset = trace_floor + index * trace_spacing
        axis.plot(x, intensity + offset, color=color, lw=linewidth)
        label_x = 14.0
        label_y = float(np.interp(label_x, x, intensity)) + offset + 0.10
        axis.text(
            label_x,
            label_y,
            label,
            color=color,
            fontsize=8.2,
            ha="left",
            va="bottom",
            bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.88, "pad": 0.7},
        )

    relative = (
        reflections["integrated_intensity"].to_numpy(float)
        / reflections["integrated_intensity"].max()
    )
    displayed = reflections.loc[
        reflections["debye_peak_maximum_deg"].between(3.0, 20.0)
        & reflections["debye_peak_maximum_deg"].notna()
        & (relative >= 0.02)
    ].copy()
    for row in displayed.itertuples(index=False):
        position = float(row.debye_peak_maximum_deg)
        axis.vlines(
            position,
            trace_floor - 0.015,
            trace_floor + trace_spacing + 1.03,
            color=ORANGE,
            lw=0.65,
            alpha=0.34,
            linestyles="--",
            zorder=0.6,
        )
        axis.vlines(position, -0.055, 0.075, color=ORANGE, lw=1.0)
        axis.text(
            position,
            -0.225,
            str(row.reflection),
            color=ORANGE,
            fontsize=6.3,
            rotation=90,
            ha="center",
            va="bottom",
        )

    axis.set_xlim(3.0, 20.0)
    axis.set_ylim(-0.30, trace_floor + trace_spacing + 1.05)
    axis.set_xticks([3, 6, 9, 12, 15, 18])
    axis.set_xlabel(r"$2\theta$ (degree, Cu K$_{\alpha}$)")
    axis.set_ylabel("Normalized intensity (vertically separated)")
    axis.set_yticks([])
    clean_axis(axis)

    strong = displayed.loc[
        displayed["integrated_intensity"] >= 0.05 * reflections["integrated_intensity"].max()
    ]
    residuals: list[float] = []
    matches: list[dict[str, float | str]] = []
    for row in strong.itertuples(index=False):
        calculated = float(row.debye_peak_maximum_deg)
        local = np.abs(x - calculated) <= 0.24
        if not local.any():
            continue
        local_indices = np.flatnonzero(local)
        observed_index = int(local_indices[np.argmax(experiment[local])])
        observed = float(x[observed_index])
        residuals.append(observed - calculated)
        matches.append(
            {
                "reflection": str(row.reflection),
                "calculated_2theta_deg": calculated,
                "observed_2theta_deg": observed,
                "delta_deg": observed - calculated,
            }
        )
    # Keep the comparison interval distinct from the wider display interval.
    # A maximum in a search window is not necessarily an assigned reflection.
    band = (x >= 3.25) & (x <= 15.0)
    observed_profile, predicted_profile = experiment[band], simulation[band]
    subset = [m for m in matches if 3.25 <= m["calculated_2theta_deg"] <= 15.0]
    if [m["reflection"] for m in subset] != ["(100)", "(110)", "(200)", "(210)", "(220)"]:
        raise ValueError("Unexpected low-angle reflection assignments")
    dx = np.array([m["delta_deg"] for m in subset])
    return {
        "display_range_deg": [3.0, 20.0],
        "comparison_range_deg": [3.25, 15.0],
        "comparison_points": int(band.sum()),
        "pearson_r": float(np.corrcoef(observed_profile, predicted_profile)[0, 1]),
        "cosine_similarity": float(np.dot(observed_profile, predicted_profile)
                                     / np.linalg.norm(observed_profile) / np.linalg.norm(predicted_profile)),
        "peak_position_rmse_deg": float(np.sqrt(np.mean(dx**2))),
        "maximum_abs_peak_residual_deg": float(np.max(np.abs(dx))),
        "peak_matches": subset,
        "display_window_diagnostic": {
            "description": "All strong calculated reflections, including unassigned search-window maxima.",
            "candidate_maxima": matches,
            "rmse_deg": float(np.sqrt(np.mean(np.square(residuals)))),
        },
        "normalization": "Experimental and calculated profiles normalized independently.",
        "zero_shift": "None.",
    }


def plot_structure(axis: plt.Axes) -> None:
    image = Image.open(ROOT / "assets" / "hf_bbc_top_view.png").convert("RGB")
    axis.imshow(image, interpolation="lanczos")
    axis.set_axis_off()
    axis.set_aspect("equal")
    axis.set_anchor("N")


def plot_tem(axis: plt.Axes) -> None:
    image = np.asarray(
        Image.open(ROOT / "assets" / "tem" / "hf_bbc_sheet_morphology.png").convert("L"),
        dtype=float,
    )
    low, high = np.percentile(image, [0.8, 99.7])
    axis.imshow(image, cmap="gray", vmin=low, vmax=high)
    axis.set_axis_off()
    axis.set_anchor("N")


def plot_dark_field_stem(axis: plt.Axes) -> dict[str, float]:
    image = np.asarray(
        Image.open(ROOT / "assets" / "tem" / "hf_bbc_dark_field_stem.png"),
        dtype=float,
    )
    low, high = np.percentile(image, [0.15, 99.85])
    axis.imshow(image, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
    axis.set_axis_off()
    axis.set_anchor("N")

    pixel_size_nm = 0.3255208333333333
    bar_nm = 50.0
    bar_pixels = bar_nm / pixel_size_nm
    size = image.shape[1]
    x0 = 0.68 * size
    x1 = x0 + bar_pixels
    y = 0.93 * image.shape[0]
    axis.plot([x0, x1], [y, y], color="black", lw=4.2, solid_capstyle="butt")
    axis.plot([x0, x1], [y, y], color="white", lw=2.4, solid_capstyle="butt")
    axis.text(
        0.5 * (x0 + x1),
        y - 0.030 * image.shape[0],
        "50 nm",
        color="white",
        fontsize=7.2,
        ha="center",
        va="bottom",
        bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.58, "pad": 0.8},
    )
    return {
        "pixel_size_nm": pixel_size_nm,
        "field_of_view_nm": float(image.shape[1] * pixel_size_nm),
    }


def save_figure(figure: plt.Figure) -> dict[str, str]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for suffix in ("png", "pdf", "svg"):
        path = OUTPUT / f"bbc_structure.{suffix}"
        kwargs = {"dpi": 600} if suffix == "png" else {}
        figure.savefig(path, bbox_inches="tight", facecolor="white", **kwargs)
        paths[suffix] = str(path.relative_to(ROOT))
    return paths


def main() -> None:
    figure = plt.figure(figsize=(7.25, 5.95))
    grid = figure.add_gridspec(
        2,
        3,
        width_ratios=[1.16, 1.0, 1.0],
        height_ratios=[1.22, 0.70],
        hspace=0.24,
        wspace=0.34,
    )
    axes = [
        figure.add_subplot(grid[0, :]),
        figure.add_subplot(grid[1, 0]),
        figure.add_subplot(grid[1, 1]),
        figure.add_subplot(grid[1, 2]),
    ]

    pxrd = plot_pxrd(axes[0])
    plot_structure(axes[1])
    plot_tem(axes[2])
    stem = plot_dark_field_stem(axes[3])
    figure.subplots_adjust(left=0.08, right=0.985, top=0.95, bottom=0.08)
    for label, axis in zip("abcd", axes, strict=True):
        bounds = axis.get_position()
        figure.text(
            bounds.x0 - 0.028,
            bounds.y1 + 0.006,
            label,
            fontsize=12.0,
            color=INK,
            ha="left",
            va="bottom",
        )

    paths = save_figure(figure)
    plt.close(figure)
    report = {
        "title": "Structural evidence for the optimized Hf-BBC target phase",
        "pxrd": pxrd,
        "structure": {
            "model": "PXRD-constrained Hf6-BBC finite-sheet structural model.",
            "cif": "data/structures/hf_bbc_structural_model.cif",
        },
        "microscopy": {
            "sheet_morphology": "Micron-scale folded sheet-like morphology.",
            "dark_field_stem": stem,
        },
        "scope": (
            "The Debye comparison supports the layered structural assignment but is not a "
            "full crystallographic refinement."
        ),
        "paths": paths,
    }
    (OUTPUT / "bbc_structure_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(Path(paths["png"]).as_posix())


if __name__ == "__main__":
    main()
