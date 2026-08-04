"""Full-page Figure 1 with MOL topology and multistart AIMNet2 profiles.

The molecular panels use the lowest hydrogen-explicit AIMNet2 minima found by
the documented finite multistart search.
The MOL panels are finite topology-preserving visualization models: a
6-connected Hf6 node on its C3 axis joined in-plane to 3-connected tritopic
linkers.  They are not presented as refined crystallographic coordinates.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch, Patch, Polygon
import numpy as np
import pandas as pd
from PIL import Image, ImageChops


ROOT = Path(__file__).resolve().parents[2]
FIGURE_ASSETS = ROOT / "assets" / "figure1"
LINKER_2D = FIGURE_ASSETS
PLANES = FIGURE_ASSETS / "planes"
MOL = FIGURE_ASSETS / "mol_models"
LOCAL_PLANES = FIGURE_ASSETS / "local_planes"
TORSION = ROOT / "data" / "processed" / "aimnet2_profiles"
TARGET_ANGLE = ROOT / "data" / "processed" / "aimnet2_target_angle_energies.csv"
OUTPUT = ROOT / "outputs" / "figure1"

SYSTEMS = ("NTB", "BTB", "BBC")
COMPARISON_SYSTEMS = ("BTC", "NTB", "BTB", "BBC")
COLORS = {
    "BTC": "#6E7477",
    "NTB": "#15989B",
    "BTB": "#F16A36",
    "BBC": "#244E6B",
}
PLANE = "#15989B"
AXIS = "#8A3C56"


def crop_white(path: Path, padding: int = 8) -> Image.Image:
    image = Image.open(path).convert("RGB")
    background = Image.new("RGB", image.size, (255, 255, 255))
    difference = ImageChops.difference(image, background).convert("L")
    box = difference.point(lambda value: 255 if value > 7 else 0).getbbox()
    if box is None:
        return image
    return image.crop(
        (
            max(0, box[0] - padding),
            max(0, box[1] - padding),
            min(image.width, box[2] + padding),
            min(image.height, box[3] + padding),
        )
    )


def add_image(
    axis: plt.Axes, path: Path, padding: int = 8, crop: bool = True
) -> None:
    image = crop_white(path, padding) if crop else Image.open(path).convert("RGBA")
    axis.imshow(image)
    axis.axis("off")


def add_fractional_crop(
    axis: plt.Axes,
    path: Path,
    box: tuple[float, float, float, float],
) -> None:
    """Crop a structural rendering to the chemically relevant local fragment."""
    image = Image.open(path).convert("RGB")
    width, height = image.size
    left, top, right, bottom = box
    image = image.crop(
        (
            int(left * width),
            int(top * height),
            int(right * width),
            int(bottom * height),
        )
    )
    pixels = np.asarray(image).copy()
    chroma = pixels.max(axis=2) - pixels.min(axis=2)
    brightness = pixels.mean(axis=2)
    ghost_mask = (brightness > 170) & (chroma < 35)
    pixels[ghost_mask] = 255
    image = Image.fromarray(pixels)
    background = Image.new("RGB", image.size, "white")
    difference = ImageChops.difference(image, background).convert("L")
    content_box = difference.point(lambda value: 255 if value > 7 else 0).getbbox()
    if content_box is not None:
        image = image.crop(content_box)
    axis.imshow(image)
    axis.axis("off")


def draw_plane_angle_card(
    axis: plt.Axes,
    *,
    title: str,
    angle_deg: float,
    reference_label: str,
    tilted_label: str,
    center_label: str,
    center_face: str,
    center_edge: str,
) -> None:
    """Draw a clean cross-sectional schematic for the angle between two planes."""
    axis.set_xlim(-1.0, 1.0)
    axis.set_ylim(-0.72, 0.78)
    axis.set_aspect("equal")
    axis.axis("off")

    axis.text(
        0.0,
        0.68,
        title,
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#26363A",
    )

    reference_plane = Polygon(
        [(-0.76, -0.055), (0.76, -0.055), (0.60, 0.055), (-0.60, 0.055)],
        closed=True,
        facecolor="#D8EFEE",
        edgecolor="#15989B",
        linewidth=1.25,
        alpha=0.92,
    )
    axis.add_patch(reference_plane)

    theta = np.deg2rad(angle_deg)
    direction = np.array([np.cos(theta), np.sin(theta)]) * 0.64
    normal = np.array([-np.sin(theta), np.cos(theta)]) * 0.040
    tilted_plane = Polygon(
        [
            tuple(-direction - normal),
            tuple(direction - normal),
            tuple(direction + normal),
            tuple(-direction + normal),
        ],
        closed=True,
        facecolor="#FBE2D4",
        edgecolor="#F16A36",
        linewidth=1.25,
        alpha=0.96,
    )
    axis.add_patch(tilted_plane)

    node_angles = np.deg2rad(np.arange(0, 360, 60))
    node = Polygon(
        [
            (0.115 * np.cos(value), 0.115 * np.sin(value))
            for value in node_angles
        ],
        closed=True,
        facecolor=center_face,
        edgecolor=center_edge,
        linewidth=1.0,
        zorder=5,
    )
    axis.add_patch(node)
    axis.text(
        0.0,
        0.0,
        center_label,
        ha="center",
        va="center",
        fontsize=6.1,
        fontweight="bold",
        color=center_edge,
        zorder=6,
    )

    axis.add_patch(
        Arc(
            (0.0, 0.0),
            0.52,
            0.52,
            theta1=0.0,
            theta2=angle_deg,
            color="#37484D",
            linewidth=1.05,
            zorder=7,
        )
    )
    label_angle = np.deg2rad(angle_deg / 2)
    axis.text(
        0.34 * np.cos(label_angle),
        0.34 * np.sin(label_angle),
        f"{angle_deg:.1f}°",
        ha="center",
        va="center",
        fontsize=6.5,
        fontweight="bold",
        color="#26363A",
        bbox={
            "boxstyle": "round,pad=0.14",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.88,
        },
        zorder=8,
    )
    axis.text(
        0.0,
        -0.17,
        reference_label,
        ha="center",
        va="top",
        fontsize=5.9,
        fontweight="bold",
        color="#127F82",
    )
    axis.text(
        0.24,
        0.55,
        tilted_label,
        ha="left",
        va="center",
        fontsize=5.9,
        fontweight="bold",
        color="#D75C2C",
    )


def panel_heading(
    axis: plt.Axes, letter: str, text: str, y: float = 1.06
) -> None:
    axis.text(
        -0.025,
        y,
        f"{letter}  {text}",
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.4,
        fontweight="bold",
        color="#000000",
        clip_on=False,
    )


def row_heading(
    figure: plt.Figure,
    spec,
    letter: str,
    text: str,
    y: float = 1.015,
) -> None:
    """Anchor every row heading to the same full-width layout guide."""
    guide = figure.add_subplot(spec, frameon=False)
    guide.set_axis_off()
    guide.set_zorder(20)
    guide.text(
        0.0,
        y,
        f"{letter}  {text}",
        transform=guide.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.4,
        fontweight="bold",
        color="#000000",
        clip_on=False,
    )


def rotation_mark(
    axis: plt.Axes,
    center: tuple[float, float],
    color: str,
    radius_x: float = 0.024,
    radius_y: float = 0.078,
    linewidth: float = 0.62,
) -> None:
    """One narrow, vertical 270-degree rotation arrow on a selected bond."""
    cx, cy = center
    axis.add_patch(
        Arc(
            (cx, cy),
            2 * radius_x,
            2 * radius_y,
            theta1=22,
            theta2=294,
            transform=axis.transAxes,
            color=color,
            linewidth=linewidth,
            zorder=30,
        )
    )
    theta = np.deg2rad(294)
    tangent = theta + np.pi / 2
    end = np.array(
        [
            cx + radius_x * np.cos(theta),
            cy + radius_y * np.sin(theta),
        ]
    )
    start = end - 0.015 * np.array([np.cos(tangent), np.sin(tangent)])
    axis.add_patch(
        FancyArrowPatch(
            tuple(start),
            tuple(end),
            transform=axis.transAxes,
            arrowstyle="-|>",
            mutation_scale=6,
            linewidth=max(0.50, linewidth - 0.04),
            color=color,
            zorder=31,
        )
    )


def connection_arrows(axis: plt.Axes) -> None:
    for theta in np.deg2rad(np.arange(0, 360, 60)):
        start = (0.5 + 0.34 * np.cos(theta), 0.5 + 0.34 * np.sin(theta))
        end = (0.5 + 0.47 * np.cos(theta), 0.5 + 0.47 * np.sin(theta))
        axis.annotate(
            "",
            xy=end,
            xytext=start,
            xycoords="axes fraction",
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#405D64",
                "linewidth": 1.1,
                "mutation_scale": 9,
            },
            zorder=40,
    )


def read_aimnet2_profile(
    system: str, torsion_class: str
) -> pd.DataFrame:
    slug = torsion_class.lower().replace("-", "_").replace(" ", "_")
    return pd.read_csv(
        TORSION / f"{system.lower()}__{slug}__multistart_profile.csv"
    ).sort_values("angle_target_deg")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target_angle = pd.read_csv(TARGET_ANGLE).set_index("system")
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.4,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    figure = plt.figure(figsize=(7.18, 10.45), facecolor="white")
    outer = figure.add_gridspec(
        5,
        1,
        height_ratios=[1.48, 1.54, 1.70, 1.50, 1.42],
        hspace=0.30,
        left=0.070,
        right=0.992,
        top=0.985,
        bottom=0.050,
    )

    # a | Large chemical structures and the minimum illustrative rotors.
    grid_a = outer[0].subgridspec(1, 4, wspace=0.055)
    structures = {
        "BTC": LINKER_2D / "btc_2d.png",
        "NTB": LINKER_2D / "ntb_2d.png",
        "BTB": LINKER_2D / "btb_2d.png",
        "BBC": LINKER_2D / "bbc_2d.png",
    }
    rotor_metadata = {
        item["system"]: item
        for item in json.loads(
            (LINKER_2D / "rotor_metadata.json").read_text(encoding="utf-8")
        )
    }
    for index, system in enumerate(COMPARISON_SYSTEMS):
        axis = figure.add_subplot(grid_a[0, index])
        axis.set_axis_off()
        image_bounds = (
            [0.075, 0.205, 0.850, 0.735]
            if system == "BTC"
            else [0.0, 0.13, 1.0, 0.87]
        )
        image_axis = axis.inset_axes(image_bounds)
        add_image(image_axis, structures[system], crop=False)
        axis.text(
            0.50,
            0.020,
            f"H$_3${system}",
            transform=axis.transAxes,
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=COLORS[system],
            clip_on=False,
        )
        for x_fraction, y_fraction in rotor_metadata[system][
            "backbone_rotor_centers_fraction"
        ]:
            # imshow uses a downward-positive image y direction, whereas axes
            # fractions use upward-positive y.
            rotation_mark(
                image_axis,
                (float(x_fraction), 1.0 - float(y_fraction)),
                COLORS[system],
            )
        x_fraction, y_fraction = rotor_metadata[system][
            "aryl_carboxyl_rotor_center_fraction"
        ]
        rotation_mark(
            image_axis,
            (float(x_fraction), 1.0 - float(y_fraction)),
            "#A87922",
            radius_x=0.020,
            radius_y=0.066,
            linewidth=0.56,
        )
    row_heading(
        figure,
        outer[0],
        "a",
        "Linker geometry and rotatable junctions",
    )

    # b | Two fitted planes on hydrogen-explicit representative conformers.
    grid_b = outer[1].subgridspec(1, 4, wspace=0.045)
    plane_angles = {
        item["system"]: float(item["angle_deg"])
        for item in json.loads(
            (PLANES / "plane_dihedral_metadata.json").read_text(
                encoding="utf-8"
            )
        )
    }
    for index, system in enumerate(COMPARISON_SYSTEMS):
        axis = figure.add_subplot(grid_b[0, index])
        axis.set_axis_off()
        image_axis = axis.inset_axes([0.0, 0.0, 1.0, 0.84])
        add_image(
            image_axis,
            PLANES / f"{system.lower()}_two_plane_dihedral.png",
            padding=4,
        )
        axis.text(
            0.225,
            0.955,
            system,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=9.0,
            fontweight="bold",
            color=COLORS[system],
        )
        axis.text(
            0.985,
            0.955,
            (
                rf"$\tau_{{\mathrm{{min}}}}$ = {plane_angles[system]:.1f}°"
                if system == "BTC"
                else rf"$\phi_{{\mathrm{{min}}}}$ = {plane_angles[system]:.1f}°"
            ),
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color="#27363A",
            bbox={
                "boxstyle": "round,pad=0.16",
                "facecolor": "white",
                "edgecolor": "#D2D7D8",
                "linewidth": 0.6,
                "alpha": 0.92,
            },
        )
    row_heading(
        figure,
        outer[1],
        "b",
        "Lowest-energy neutral conformers and fitted planes",
    )

    # c | Correct finite 3,6-connected layer fragments.
    grid_c = outer[2].subgridspec(1, 3, wspace=0.055)
    for index, system in enumerate(SYSTEMS):
        axis = figure.add_subplot(grid_c[0, index])
        axis.set_axis_off()
        image_axis = axis.inset_axes([0.0, 0.0, 1.0, 0.875])
        add_image(
            image_axis,
            MOL / f"{system.lower()}_mol_top_polyhedra.png",
            padding=5,
        )
        axis.text(
            0.50,
            0.955,
            f"{system}-MOL",
            transform=axis.transAxes,
            ha="center",
            va="top",
            fontsize=8.7,
            fontweight="bold",
            color=COLORS[system],
        )
    row_heading(
        figure,
        outer[2],
        "c",
        "Structure of the MOL layers",
    )

    # d | Reduce the local-geometry argument to the two angles being compared.
    panel_d = figure.add_subplot(outer[3])
    panel_d.set_axis_off()
    row_heading(
        figure,
        outer[3],
        "d",
        "Matched local connection angles",
    )

    local_angles = json.loads(
        (LOCAL_PLANES / "plane_geometry_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    left_angle = float(local_angles["sbu_OCO_vs_connection_plane_deg"])
    right_angle = float(
        local_angles["mol_terminal_benzoate_vs_central_plane_deg"]
    )
    left_card = panel_d.inset_axes([0.035, 0.015, 0.405, 0.90])
    draw_plane_angle_card(
        left_card,
        title=r"Hf$_6$ node",
        angle_deg=left_angle,
        reference_label="connection plane",
        tilted_label="carboxylate plane",
        center_label=r"Hf$_6$",
        center_face="#CBEAEC",
        center_edge="#2E7A80",
    )
    right_card = panel_d.inset_axes([0.560, 0.015, 0.405, 0.90])
    draw_plane_angle_card(
        right_card,
        title="BTB-MOL",
        angle_deg=right_angle,
        reference_label="central layer plane",
        tilted_label="terminal benzoate plane",
        center_label="L",
        center_face="#EEF1F1",
        center_edge="#526267",
    )
    panel_d.text(
        0.50,
        0.56,
        r"$\approx$",
        transform=panel_d.transAxes,
        ha="center",
        va="center",
        fontsize=18,
        fontweight="bold",
        color="#627176",
    )
    panel_d.text(
        0.50,
        0.32,
        rf"$\Delta\theta = {abs(left_angle - right_angle):.1f}^\circ$",
        transform=panel_d.transAxes,
        ha="center",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color="#26363A",
        bbox={
            "boxstyle": "round,pad=0.24",
            "facecolor": "#F5F7F7",
            "edgecolor": "#CBD4D5",
            "linewidth": 0.6,
        },
    )

    # e | Backbone and terminal aryl-C(O) profiles on separate angle ranges.
    grid_e = outer[4].subgridspec(
        1, 2, width_ratios=[1.16, 0.84], wspace=0.31
    )
    backbone_axis = figure.add_subplot(grid_e[0, 0])
    carboxyl_axis = figure.add_subplot(grid_e[0, 1])
    backbone_profiles = (
        ("NTB", "N-aryl", "-"),
        ("BTB", "central-aryl", "-"),
        ("BBC", "central-inner aryl", "-"),
        ("BBC", "inner-terminal aryl", "--"),
    )
    backbone_labels = {
        ("NTB", "N-aryl"): "NTB N–aryl",
        ("BTB", "central-aryl"): "BTB central–aryl",
        ("BBC", "central-inner aryl"): "BBC central–inner",
        ("BBC", "inner-terminal aryl"): "BBC inner–terminal",
    }
    for system, torsion_class, linestyle in backbone_profiles:
        frame = read_aimnet2_profile(system, torsion_class)
        angle = frame["angle_target_deg"].to_numpy(dtype=float)
        energy = frame["relative_energy_kcal_mol"].to_numpy(dtype=float).copy()
        energy -= np.nanmin(energy)
        backbone_axis.plot(
            angle,
            energy,
            color=COLORS[system],
            linestyle=linestyle,
            linewidth=1.65,
            marker="o",
            markersize=2.0,
            markevery=max(1, len(frame) // 18),
            markeredgewidth=0,
            label=backbone_labels[(system, torsion_class)],
        )
    for system in COMPARISON_SYSTEMS:
        frame = read_aimnet2_profile(system, "aryl-carboxyl")
        angle = frame["angle_target_deg"].to_numpy(dtype=float)
        energy = frame["relative_energy_kcal_mol"].to_numpy(dtype=float).copy()
        energy -= np.nanmin(energy)
        carboxyl_axis.plot(
            angle,
            energy,
            color=COLORS[system],
            linewidth=1.65,
            marker="o",
            markersize=1.9,
            markevery=3,
            markeredgewidth=0,
            label=system,
        )
    target_color = "#7F3F58"
    for target_branch in (51.4, 128.6):
        backbone_axis.axvline(
            target_branch,
            color=target_color,
            linewidth=0.65,
            linestyle=(0, (2.5, 2.0)),
            alpha=0.68,
            zorder=0,
        )
    for target_branch in (51.4, 128.6, 231.4, 308.6):
        carboxyl_axis.axvline(
            target_branch,
            color=target_color,
            linewidth=0.55,
            linestyle=(0, (2.5, 2.0)),
            alpha=0.52,
            zorder=0,
        )
    for system in ("NTB", "BTB"):
        selected = float(
            target_angle.loc[system, "selected_equivalent_torsion_deg"]
        )
        energy = float(
            target_angle.loc[system, "minimum_target_energy_kcal_mol"]
        )
        backbone_axis.scatter(
            [selected],
            [energy],
            s=25,
            c=COLORS[system],
            edgecolors="white",
            linewidths=0.65,
            zorder=8,
        )
    bbc_rows = target_angle.loc["BBC"]
    bbc_target_row = (
        bbc_rows.iloc[0] if isinstance(bbc_rows, pd.DataFrame) else bbc_rows
    )
    bbc_target_energy = float(
        bbc_target_row["minimum_target_energy_kcal_mol"]
    )
    btc_selected = float(
        target_angle.loc["BTC", "selected_equivalent_torsion_deg"]
    )
    btc_energy = float(
        target_angle.loc["BTC", "minimum_target_energy_kcal_mol"]
    )
    carboxyl_axis.scatter(
        [btc_selected],
        [btc_energy],
        s=25,
        c=COLORS["BTC"],
        edgecolors="white",
        linewidths=0.65,
        zorder=8,
    )
    for axis in (backbone_axis, carboxyl_axis):
        axis.tick_params(labelsize=7.2)
        axis.grid(axis="y", color="#D9DDDF", linewidth=0.50)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlabel("constrained dihedral angle, \u03c6 / degrees")
    backbone_axis.set_xlim(0, 180)
    backbone_axis.set_ylim(0, 4.8)
    backbone_axis.set_xticks(np.arange(0, 181, 30))
    backbone_axis.set_ylabel("relative energy / kcal mol$^{-1}$")
    backbone_axis.axhspan(
        0.0,
        0.5,
        facecolor="#DCEFE9",
        alpha=0.52,
        edgecolor="none",
        zorder=0,
    )
    backbone_axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, 1.01),
        ncol=4,
        frameon=False,
        fontsize=5.15,
        handlelength=1.55,
        columnspacing=0.62,
        handletextpad=0.35,
    )
    backbone_axis.text(
        0.50,
        0.81,
        "$\\Delta E \\leq 0.5$ kcal mol$^{-1}$ span: "
        "NTB 85°, BTB 50°, BBC 45\u201350°\n"
        f"At 51.4°: NTB 0.19, BTB 0.16, BBC {bbc_target_energy:.2f} "
        "kcal mol$^{-1}$",
        transform=backbone_axis.transAxes,
        ha="center",
        va="center",
        fontsize=5.45,
        color="#39474B",
        bbox={
            "boxstyle": "round,pad=0.20",
            "facecolor": "white",
            "edgecolor": "#D2D7D8",
            "linewidth": 0.55,
            "alpha": 0.94,
        },
    )
    # Keep the terminal 360-degree tick inside the panel rather than on the
    # figure boundary, where its label can be clipped in raster exports.
    carboxyl_axis.set_xlim(0, 365)
    carboxyl_axis.set_ylim(0, 9.5)
    carboxyl_axis.set_xticks(np.arange(0, 361, 60))
    carboxyl_axis.set_ylabel("relative energy / kcal mol$^{-1}$")
    carboxyl_axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, 1.01),
        ncol=4,
        frameon=False,
        fontsize=6.2,
        handlelength=1.8,
        columnspacing=1.0,
    )
    carboxyl_axis.text(
        0.965,
        0.82,
        "BTC at 51.4°\n"
        r"$\Delta E = 3.23\ \mathrm{kcal\ mol^{-1}}$",
        transform=carboxyl_axis.transAxes,
        ha="right",
        va="center",
        fontsize=5.55,
        color="#39474B",
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": "white",
            "edgecolor": "#D2D7D8",
            "linewidth": 0.55,
            "alpha": 0.94,
        },
    )
    row_heading(
        figure,
        outer[4],
        "e",
        "Multistart relaxed energy profiles",
    )

    base = OUTPUT / "Figure_01_geometry_flexibility_v29"
    figure.savefig(base.with_suffix(".png"), dpi=600, facecolor="white")
    figure.savefig(base.with_suffix(".pdf"), facecolor="white")
    figure.savefig(base.with_suffix(".svg"), facecolor="white")
    plt.close(figure)
    print(base.with_suffix(".png").name)


if __name__ == "__main__":
    main()
