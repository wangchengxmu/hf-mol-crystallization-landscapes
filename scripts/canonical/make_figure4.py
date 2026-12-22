"""Figure 4: elementary exchange, three-step coordinates, and mechanism."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.text import Text
import numpy as np
import pandas as pd

import figure4_base as base


ROOT = Path(__file__).resolve().parents[2]
base.DATA = ROOT / "outputs" / "trials" / "activity_coordinates.csv"
OUTPUT = ROOT / "outputs" / "figure4"


GRAY_TEXT_COLORS = {
    "#222A2D",
    "#26363A",
    "#334347",
    "#354347",
    "#46575D",
    "#4C595D",
    "#526266",
    "#536064",
    "#566268",
    "#56686D",
    "#5C676B",
    "#5D797D",
    "#607176",
    "#667378",
    "#728589",
    "#9AA8AB",
    "#AEB7BA",
}


def blacken_gray_text(fig) -> None:
    """Use black for explanatory text while preserving chemical accent colors."""
    for artist in fig.findobj(match=Text):
        try:
            color = matplotlib.colors.to_hex(artist.get_color()).upper()
        except (TypeError, ValueError):
            continue
        if color in GRAY_TEXT_COLORS:
            artist.set_color("#000000")


def panel_label(ax, letter: str, title: str) -> None:
    ax.text(
        0.0,
        0.993,
        f"{letter}  {title}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.0,
        fontweight="bold",
        color="#222A2D",
        clip_on=False,
    )


def triangle(
    ax,
    center: tuple[float, float],
    radius: float = 0.032,
    angle: float = np.pi / 2,
    label: bool = True,
) -> list[tuple[float, float]]:
    # Marker geometry remains isotropic even in this physically wide panel.
    ax.scatter(
        [center[0]],
        [center[1]],
        s=max(72.0, 160000.0 * radius**2),
        marker=(3, 0, np.degrees(angle) - 90),
        c="#F0B65D",
        edgecolors="#9D641D",
        linewidths=0.80,
        zorder=6,
    )
    if label:
        ax.text(
            center[0],
            center[1] - 0.001,
            "L",
            fontsize=6.65,
            ha="center",
            va="center",
            zorder=7,
        )
    return []


def hf6_circle(
    ax, center: tuple[float, float], radius: float = 0.026
) -> None:
    ax.scatter(
        [center[0]],
        [center[1]],
        s=max(74.0, 145000.0 * radius**2),
        marker="o",
        c="#59BBC2",
        edgecolors="#356E73",
        linewidths=0.85,
        zorder=6,
    )
    ax.text(
        center[0],
        center[1],
        "Hf$_6$",
        fontsize=6.05,
        ha="center",
        va="center",
        zorder=7,
    )


def physical_y_scale(ax) -> float:
    """Convert an x-axis fraction to an equal physical y-axis distance."""
    position = ax.get_position()
    return (
        position.width
        * ax.figure.get_figwidth()
        / (position.height * ax.figure.get_figheight())
    )


def mol_hexagon(
    ax,
    center: tuple[float, float],
    radius: float = 0.058,
    missing_component: int | None = None,
    open_bond: tuple[int, int] | None = None,
) -> list[tuple[float, float]]:
    y_scale = physical_y_scale(ax)
    points = [
        (
            center[0] + radius * np.cos(np.pi / 6 + k * np.pi / 3),
            center[1]
            + radius * y_scale * np.sin(np.pi / 6 + k * np.pi / 3),
        )
        for k in range(6)
    ]
    ax.add_patch(
        Polygon(
            points,
            closed=True,
            facecolor="#EDF5F5",
            edgecolor="none",
            linewidth=0,
            zorder=1,
        )
    )
    for index in range(6):
        next_index = (index + 1) % 6
        if open_bond and set((index, next_index)) == set(open_bond):
            style = (0, (2, 2))
            color = "#AEB7BA"
        else:
            style = "solid"
            color = "#5D797D"
        ax.plot(
            [points[index][0], points[next_index][0]],
            [points[index][1], points[next_index][1]],
            color=color,
            linewidth=1.0,
            linestyle=style,
            zorder=2,
        )
    for index, point in enumerate(points):
        if index == missing_component:
            ax.scatter(
                [point[0]],
                [point[1]],
                s=16,
                marker="o",
                facecolors="white",
                edgecolors="#AEB7BA",
                linewidths=0.65,
                zorder=4,
            )
            continue
        if index % 2 == 0:
            hf6_circle(ax, point, radius * 0.16)
        else:
            triangle(ax, point, radius * 0.19, label=False)
    return points


def equilibrium_arrow(ax, start, end) -> None:
    y_scale = physical_y_scale(ax)
    offset = 0.0048 * y_scale
    ax.add_patch(
        FancyArrowPatch(
            (start[0], start[1] + offset),
            (end[0], end[1] + offset),
            arrowstyle="-|>",
            mutation_scale=7.5,
            linewidth=0.72,
            color="#536064",
            zorder=5,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (end[0], end[1] - offset),
            (start[0], start[1] - offset),
            arrowstyle="-|>",
            mutation_scale=7.5,
            linewidth=0.72,
            color="#536064",
            zorder=5,
        )
    )


def boundary_fragment(
    ax,
    center: tuple[float, float],
    *,
    terminus: str,
    attached: bool,
) -> None:
    """Draw a growing MOL fragment with an explicitly external growth site."""
    y_step = 0.024 * physical_y_scale(ax)
    cx, cy = center
    if terminus == "hf6":
        components = [
            ("L", (cx - 0.060, cy)),
            ("Hf6", (cx - 0.030, cy + y_step)),
            ("Hf6", (cx - 0.030, cy - y_step)),
            ("L", (cx, cy)),
            ("Hf6", (cx + 0.030, cy + y_step)),
        ]
        bonds = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]
        if attached:
            components.append(("L", (cx + 0.060, cy)))
            bonds.append((4, 5))
    else:
        components = [
            ("Hf6", (cx - 0.060, cy)),
            ("L", (cx - 0.030, cy + y_step)),
            ("L", (cx - 0.030, cy - y_step)),
            ("Hf6", (cx, cy)),
            ("L", (cx + 0.030, cy + y_step)),
        ]
        bonds = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]
        if attached:
            components.append(("Hf6", (cx + 0.060, cy)))
            bonds.append((4, 5))
    for first, second in bonds:
        ax.plot(
            [components[first][1][0], components[second][1][0]],
            [components[first][1][1], components[second][1][1]],
            color="#5D797D",
            linewidth=1.15,
            solid_capstyle="round",
            zorder=2,
        )
    for component, position in components:
        if component == "Hf6":
            hf6_circle(ax, position, radius=0.018)
        else:
            triangle(ax, position, radius=0.020, label=True)


def four_member_fragment(
    ax,
    center: tuple[float, float],
    *,
    external: str | None = None,
    open_bond: bool = False,
) -> None:
    """Draw one 60/120-degree Hf6-linker four-member ring."""

    cx, cy = center
    y_scale = physical_y_scale(ax)
    half_x = 0.037
    half_y = (half_x / np.sqrt(3.0)) * y_scale
    points = {
        "hf_left": (cx - half_x, cy),
        "l_top": (cx, cy + half_y),
        "hf_right": (cx + half_x, cy),
        "l_bottom": (cx, cy - half_y),
    }
    bonds = [
        ("hf_left", "l_top"),
        ("l_top", "hf_right"),
        ("hf_right", "l_bottom"),
        ("l_bottom", "hf_left"),
    ]
    for index, (first, second) in enumerate(bonds):
        dashed = open_bond and index == 1
        ax.plot(
            [points[first][0], points[second][0]],
            [points[first][1], points[second][1]],
            color="#AEB7BA" if dashed else "#5D797D",
            linewidth=1.20,
            linestyle=(0, (2, 2)) if dashed else "solid",
            solid_capstyle="round",
            zorder=2,
        )

    # Hf6 nodes occupy the 60-degree vertices; linkers occupy the
    # 120-degree vertices and point toward their unused connection direction.
    hf6_circle(ax, points["hf_left"], radius=0.025)
    hf6_circle(ax, points["hf_right"], radius=0.025)
    triangle(ax, points["l_top"], radius=0.028, angle=np.pi / 2)
    triangle(ax, points["l_bottom"], radius=0.028, angle=3 * np.pi / 2)

    if external == "linker":
        endpoint = (points["hf_right"][0] + 0.050, points["hf_right"][1])
        ax.plot(
            [points["hf_right"][0], endpoint[0]],
            [points["hf_right"][1], endpoint[1]],
            color="#5D797D",
            linewidth=1.20,
            solid_capstyle="round",
            zorder=2,
        )
        # The ligand corner points back toward the Hf6-linkage direction.
        triangle(ax, endpoint, radius=0.030, angle=np.pi)
    elif external == "hf6":
        endpoint = (
            points["l_top"][0],
            points["l_top"][1] + 0.046 * y_scale,
        )
        ax.plot(
            [points["l_top"][0], endpoint[0]],
            [points["l_top"][1], endpoint[1]],
            color="#5D797D",
            linewidth=1.20,
            solid_capstyle="round",
            zorder=2,
        )
        hf6_circle(ax, endpoint, radius=0.026)


def hf6_cluster_icon(ax, center: tuple[float, float]) -> None:
    """Compact Hf6 node icon that remains legible at journal scale."""
    ax.scatter(
        [center[0]],
        [center[1]],
        s=132,
        marker="h",
        c="#CBEAEC",
        edgecolors="#2E7A80",
        linewidths=0.9,
        zorder=5,
    )
    ax.text(
        center[0],
        center[1],
        r"Hf$_6$",
        fontsize=5.7,
        fontweight="bold",
        color="#225E63",
        ha="center",
        va="center",
        zorder=6,
    )


def linker_icon(
    ax,
    center: tuple[float, float],
    *,
    orientation: float = 0.0,
    connected_arm: int | None = None,
) -> None:
    """Draw a tritopic linker as a small three-arm molecular glyph."""
    y_scale = physical_y_scale(ax)
    arm = 0.027
    angles = [orientation + index * 2 * np.pi / 3 for index in range(3)]
    for index, angle in enumerate(angles):
        endpoint = (
            center[0] + arm * np.cos(angle),
            center[1] + arm * y_scale * np.sin(angle),
        )
        ax.plot(
            [center[0], endpoint[0]],
            [center[1], endpoint[1]],
            color="#46575D",
            linewidth=1.25,
            solid_capstyle="round",
            zorder=3,
        )
        if index != connected_arm:
            ax.scatter(
                [endpoint[0]],
                [endpoint[1]],
                s=15,
                marker="o",
                c="#E5A53A",
                edgecolors="#9A661C",
                linewidths=0.55,
                zorder=5,
            )
    ax.scatter(
        [center[0]],
        [center[1]],
        s=76,
        marker="h",
        c="white",
        edgecolors="#46575D",
        linewidths=0.85,
        zorder=5,
    )
    ax.text(
        center[0],
        center[1],
        "L",
        fontsize=5.5,
        fontweight="bold",
        color="#46575D",
        ha="center",
        va="center",
        zorder=6,
    )


def mol_tag(ax, center: tuple[float, float], target: tuple[float, float]) -> None:
    """Indicate which reactant is already part of the growing layer."""
    y_scale = physical_y_scale(ax)
    width = 0.036
    height = 0.020 * y_scale
    ax.add_patch(
        FancyBboxPatch(
            (center[0] - width / 2, center[1] - height / 2),
            width,
            height,
            boxstyle="round,pad=0.002,rounding_size=0.006",
            facecolor="#EEF3F3",
            edgecolor="#A8B5B8",
            linewidth=0.65,
            zorder=2,
        )
    )
    ax.text(
        center[0],
        center[1],
        "MOL",
        fontsize=4.35,
        fontweight="bold",
        color="#56686D",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.plot(
        [center[0] + width / 2, target[0]],
        [center[1], target[1]],
        color="#728589",
        linewidth=1.05,
        solid_capstyle="round",
        zorder=2,
    )


def formate_cap(
    ax,
    node: tuple[float, float],
    *,
    direction: str = "right",
) -> None:
    """Show one exchangeable formate-capped node site."""
    y_scale = physical_y_scale(ax)
    if direction == "right":
        end = (node[0] + 0.034, node[1])
    elif direction == "left":
        end = (node[0] - 0.034, node[1])
    else:
        end = (node[0], node[1] + 0.027 * y_scale)
    ax.plot(
        [node[0], end[0]],
        [node[1], end[1]],
        color="#D99125",
        linewidth=1.45,
        solid_capstyle="round",
        zorder=3,
    )
    ax.scatter(
        [end[0]],
        [end[1]],
        s=18,
        marker="s",
        c="#F3C26C",
        edgecolors="#A56B18",
        linewidths=0.60,
        zorder=5,
    )


def node_linker_bond(
    ax,
    node: tuple[float, float],
    linker: tuple[float, float],
    *,
    linker_orientation: float,
) -> None:
    arm = 0.027
    attachment = (
        linker[0] + arm * np.cos(linker_orientation),
        linker[1]
        + arm * physical_y_scale(ax) * np.sin(linker_orientation),
    )
    ax.plot(
        [node[0], attachment[0]],
        [node[1], attachment[1]],
        color="#D99125",
        linewidth=1.55,
        solid_capstyle="round",
        zorder=2,
    )
def open_pair_enclosure(
    ax,
    node: tuple[float, float],
    linker: tuple[float, float],
    y: float,
) -> None:
    y_scale = physical_y_scale(ax)
    ax.add_patch(
        FancyBboxPatch(
            (node[0] - 0.034, y - 0.045 * y_scale),
            linker[0] - node[0] + 0.068,
            0.090 * y_scale,
            boxstyle="round,pad=0.003,rounding_size=0.010",
            facecolor="#F4F7F7",
            edgecolor="#AAB7BA",
            linewidth=0.65,
            linestyle=(0, (2.2, 1.8)),
            zorder=1,
        )
    )
    ax.text(
        (node[0] + linker[0]) / 2,
        y - 0.032 * y_scale,
        "same MOL",
        fontsize=4.45,
        color="#607176",
        ha="center",
        va="top",
    )


def reaction_cartoon(ax, y: float, kind: int) -> None:
    """Chemically explicit formate-for-linker exchange cartoons."""
    if kind == 1:
        node_r = (0.073, y)
        linker_r = (0.171, y)
        mol_tag(ax, (0.025, y), node_r)
        hf6_cluster_icon(ax, node_r)
        formate_cap(ax, node_r, direction="right")
        ax.text(0.128, y, "+", fontsize=7.4, va="center", ha="center")
        linker_icon(ax, linker_r, orientation=np.pi)
        ax.text(0.171, y - 0.080, r"L-CO$_2$H", fontsize=4.8, ha="center")
        equilibrium_arrow(ax, (0.198, y), (0.226, y))
        node_p = (0.280, y)
        linker_p = (0.324, y)
        mol_tag(ax, (0.246, y), node_p)
        node_linker_bond(
            ax,
            node_p,
            linker_p,
            linker_orientation=np.pi,
        )
        hf6_cluster_icon(ax, node_p)
        linker_icon(
            ax,
            linker_p,
            orientation=np.pi,
            connected_arm=0,
        )
        ax.text(0.356, y, "+ HCOOH", fontsize=5.35, va="center")
    elif kind == 2:
        linker_r = (0.073, y)
        node_r = (0.151, y)
        mol_tag(ax, (0.025, y), linker_r)
        linker_icon(ax, linker_r, orientation=0.0)
        ax.text(0.073, y - 0.080, r"L-CO$_2$H", fontsize=4.8, ha="center")
        ax.text(0.119, y, "+", fontsize=7.4, va="center", ha="center")
        hf6_cluster_icon(ax, node_r)
        formate_cap(ax, node_r, direction="top")
        equilibrium_arrow(ax, (0.190, y), (0.218, y))
        linker_p = (0.272, y)
        node_p = (0.316, y)
        mol_tag(ax, (0.238, y), linker_p)
        node_linker_bond(
            ax,
            node_p,
            linker_p,
            linker_orientation=0.0,
        )
        linker_icon(ax, linker_p, orientation=0.0, connected_arm=0)
        hf6_cluster_icon(ax, node_p)
        ax.text(0.348, y, "+ HCOOH", fontsize=5.35, va="center")
    else:
        node_r = (0.067, y)
        linker_r = (0.143, y)
        open_pair_enclosure(ax, node_r, linker_r, y)
        hf6_cluster_icon(ax, node_r)
        formate_cap(ax, node_r, direction="right")
        linker_icon(ax, linker_r, orientation=np.pi)
        ax.plot(
            [node_r[0] + 0.034, linker_r[0] - 0.026],
            [y, y],
            color="#9AA8AB",
            linewidth=0.9,
            linestyle=(0, (2, 2)),
            zorder=2,
        )
        equilibrium_arrow(ax, (0.190, y), (0.218, y))
        node_p = (0.272, y)
        linker_p = (0.316, y)
        mol_tag(ax, (0.238, y), node_p)
        node_linker_bond(
            ax,
            node_p,
            linker_p,
            linker_orientation=np.pi,
        )
        hf6_cluster_icon(ax, node_p)
        linker_icon(
            ax,
            linker_p,
            orientation=np.pi,
            connected_arm=0,
        )
        ax.text(0.348, y, "+ HCOOH", fontsize=5.35, va="center")


def draw_equations(ax) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_label(ax, "a", "Formate exchange in three elementary linkage steps")
    rows = [
        (
            0.815,
            r"free-linker-capture reaction quotient, $Q_L$",
            r"$Q_L=\dfrac{a(\mathrm{MOL{-}Hf_6{-}L})\,a(\mathrm{HCOOH})}"
            r"{a(\mathrm{MOL{-}Hf_6})\,a(\mathrm{LCOOH})}$",
            r"$\chi_L=\log_{10}\dfrac{a(\mathrm{HCOOH})}{a(\mathrm{LCOOH})}"
            r"-\log_{10}K_L$",
        ),
        (
            0.515,
            r"free-node-capture reaction quotient, $Q_{\mathrm{SBU}}$",
            r"$Q_{\mathrm{SBU}}=\dfrac{a(\mathrm{MOL{-}L{-}Hf_6})\,a(\mathrm{HCOOH})}"
            r"{a(\mathrm{MOL{-}LCOOH})\,a(\mathrm{Hf_6})}$",
            r"$\chi_{\mathrm{SBU}}=\log_{10}\dfrac{a(\mathrm{HCOOH})}"
            r"{a(\mathrm{Hf_6})}-\log_{10}K_L$",
        ),
        (
            0.215,
            r"intralayer-loop-closure reaction quotient, $Q_{\mathrm{loop}}$",
            r"$Q_{\mathrm{loop}}=\dfrac{a(\mathrm{MOL{-}closed})\,a(\mathrm{HCOOH})}"
            r"{a(\mathrm{MOL{-}open})}$",
            r"$\chi_{\mathrm{loop}}=\log_{10}a(\mathrm{HCOOH})"
            r"-\log_{10}K_L$",
        ),
    ]
    for idx, (y, title, quotient, coordinate) in enumerate(rows, start=1):
        ax.add_patch(
            FancyBboxPatch(
                (0.01, y - 0.135),
                0.680,
                0.270,
                boxstyle="round,pad=0.006,rounding_size=0.010",
                facecolor="#F7F9F9",
                edgecolor="#D6DDDF",
                linewidth=0.65,
            )
        )
        reaction_cartoon(ax, y - 0.020, idx)
        ax.text(
            0.012,
            y + 0.128,
            f"{idx}. {title}",
            fontsize=6.45,
            fontweight="bold",
            va="top",
            color="#26363A",
        )
        ax.text(0.423, y + 0.040, quotient, fontsize=6.00, va="center")
        ax.text(
            0.423,
            y - 0.056,
            coordinate,
            fontsize=6.15,
            va="center",
            color="#205E62",
        )
    ax.add_patch(
        FancyBboxPatch(
            (0.700, 0.065),
            0.292,
            0.885,
            boxstyle="round,pad=0.007,rounding_size=0.010",
            facecolor="#F4F7F8",
            edgecolor="#C9D4D6",
            linewidth=0.70,
        )
    )
    ax.text(
        0.714,
        0.928,
        "Acid–base equilibria and mass balances",
        fontsize=6.90,
        fontweight="bold",
        color="#26363A",
        va="top",
    )
    balance_lines = [
        r"$K_{\mathrm{a,F}}=\dfrac{a_{\mathrm{H^+}}a_{\mathrm{HCOO^-}}}"
        r"{a_{\mathrm{HCOOH}}}$",
        r"$K_{\mathrm{a,L}}=\dfrac{a_{\mathrm{H^+}}a_{\mathrm{LCOO^-}}}"
        r"{a_{\mathrm{LCOOH}}}$",
        r"$K_{\mathrm{a,BH^+}}=\dfrac{a_{\mathrm{H^+}}a_{\mathrm{TEA}}}"
        r"{a_{\mathrm{TEAH^+}}}$",
        r"$C_{\mathrm{F}}^*=[\mathrm{HCOOH}]+[\mathrm{HCOO^-}]$",
        (
            r"$C_{\mathrm{F}}^*=\max(C_{\mathrm{F,add}}+C_{\mathrm{F,DMF}}"
            r"-2f_{\mathrm{SBU}}C_{\mathrm{Hf}},0)$"
        ),
        r"$3C_L=[\mathrm{LCOOH}]+[\mathrm{LCOO^-}]$",
        r"$C_{\mathrm{TEA}}=[\mathrm{TEA}]+[\mathrm{TEAH^+}]$",
        (
            r"$[\mathrm{H^+}]+[\mathrm{TEAH^+}]=[\mathrm{HCOO^-}]"
            r"+[\mathrm{LCOO^-}]+[\mathrm{OH^-}]$"
        ),
        r"$a_i\approx[i]/(1\ \mathrm{mol\,L^{-1}})$",
        r"$K_L\equiv K_{\mathrm{site,app}}$: apparent linker-for-formate exchange",
        r"NTB 7.16; BTB 11.64; BBC 1.46 (low-loading regime)",
    ]
    y_positions = [
        0.842,
        0.775,
        0.708,
        0.635,
        0.565,
        0.490,
        0.415,
        0.340,
        0.265,
        0.180,
        0.105,
    ]
    for y_value, line in zip(y_positions, balance_lines):
        ax.text(
            0.714,
            y_value,
            line,
            fontsize=(
                4.42
                if y_value in (0.180, 0.105)
                else (4.38 if y_value == 0.565 else 4.86)
            ),
            va="center",
            color="#354347",
        )
    ax.text(
        0.714,
        0.067,
        "aqueous 25 °C pK$_a$ reference: 3.75, 4.20, 10.75",
        fontsize=4.50,
        color="#667378",
        va="bottom",
    )


def draw_3d_maps(fig, spec, frame: pd.DataFrame) -> None:
    holder = fig.add_subplot(spec)
    holder.axis("off")
    panel_label(
        holder,
        "b",
        "Validated classifier in the three activity coordinates",
    )
    holder.text(
        0.005,
        0.925,
        (
            "larger χ: more product-side HCOOH, weaker forward drive, "
            "and a more reversible step"
        ),
        transform=holder.transAxes,
        fontsize=5.7,
        color="#526266",
        ha="left",
        va="top",
    )
    for index, system in enumerate(base.SYSTEMS):
        ax = holder.inset_axes(
            [0.055 + index * 0.314, 0.125, 0.300, 0.720],
            projection="3d",
        )
        sub = frame.loc[frame["system"].eq(system)].copy()
        regular = sub.loc[~sub["formate_supply_limited"]].copy()
        model = base.model_for(regular)
        base.add_probability_surface(ax, model, base.COLORS[system])
        neg = regular.loc[regular["desired"].eq(0)]
        pos = regular.loc[regular["desired"].eq(1)]
        ax.scatter(
            neg["chi_L"],
            neg["chi_SBU"],
            neg["chi_loop"],
            s=11,
            facecolors="white",
            edgecolors="#59666B",
            linewidths=0.55,
            alpha=0.85,
            depthshade=False,
        )
        ax.scatter(
            pos["chi_L"],
            pos["chi_SBU"],
            pos["chi_loop"],
            s=14,
            c=base.COLORS[system],
            edgecolors="white",
            linewidths=0.35,
            alpha=0.94,
            depthshade=False,
        )
        ax.set(xlim=base.XLIM, ylim=base.YLIM, zlim=base.ZLIM)
        ax.set_xticks([2, 3, 4])
        ax.set_yticks([3, 4])
        ax.set_zticks([0, 0.6, 1.2])
        ax.tick_params(labelsize=5.2, pad=-1)
        ax.set_xlabel(r"$\chi_L$", fontsize=6.0, labelpad=-5)
        ax.set_ylabel(r"$\chi_{\rm SBU}$", fontsize=6.0, labelpad=-5)
        ax.set_zlabel("")
        ax.set_title(
            system,
            fontsize=8.2,
            fontweight="bold",
            color=base.COLORS[system],
            pad=-5,
        )
        ax.view_init(elev=19, azim=-57)
        ax.grid(True)
        ax.xaxis.pane.set_alpha(0.04)
        ax.yaxis.pane.set_alpha(0.04)
        ax.zaxis.pane.set_alpha(0.04)
    holder.text(
        0.010,
        0.47,
        r"$\chi_{\rm loop}$",
        transform=holder.transAxes,
        rotation=90,
        fontsize=6.5,
        fontweight="bold",
        color="#334347",
        ha="center",
        va="center",
        clip_on=False,
    )
    holder.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                color="none",
                markerfacecolor="#15989B",
                markeredgecolor="white",
                label="MOL",
            ),
            Line2D(
                [],
                [],
                marker="o",
                color="none",
                markerfacecolor="white",
                markeredgecolor="#59666B",
                label="other product",
            ),
            Line2D(
                [],
                [],
                color="#5C8588",
                lw=5,
                alpha=0.25,
                label=r"$P(\mathrm{MOL})=0.5$ surface",
            ),
        ],
        loc="lower right",
        bbox_to_anchor=(0.995, -0.005),
        frameon=False,
        ncol=3,
        fontsize=5.7,
        handletextpad=0.35,
        columnspacing=0.75,
    )


def draw_activity_projection(fig, spec, frame: pd.DataFrame) -> None:
    """Two-coordinate projection with loop-closure activity encoded by color."""

    holder = fig.add_subplot(spec)
    holder.axis("off")
    panel_label(
        holder,
        "b",
        "Measured outcomes in linkage-activity coordinates",
    )
    holder.text(
        0.006,
        0.915,
        (
            r"larger $\chi_L$ or $\chi_{\rm SBU}$: weaker forward "
            "linkage driving force"
        ),
        transform=holder.transAxes,
        fontsize=5.8,
        color="#526266",
        ha="left",
        va="top",
    )

    regular = frame.loc[~frame["formate_supply_limited"]].copy()
    x_values = regular["chi_L"].to_numpy(dtype=float)
    y_values = regular["chi_SBU"].to_numpy(dtype=float)
    x_padding = 0.055 * (x_values.max() - x_values.min())
    y_padding = 0.055 * (y_values.max() - y_values.min())
    x_limits = (x_values.min() - x_padding, x_values.max() + x_padding)
    y_limits = (y_values.min() - y_padding, y_values.max() + y_padding)

    norm = Normalize(
        vmin=float(regular["chi_loop"].min()),
        vmax=float(regular["chi_loop"].max()),
    )
    # Low chi_loop means stronger forward driving force (orange); high
    # chi_loop means weaker drive and greater reversibility (blue).
    drive_cmap = LinearSegmentedColormap.from_list(
        "linkage_drive",
        ["#E66A32", "#E9B36D", "#42A7A1", "#284F6B"],
        N=256,
    )

    for index, system in enumerate(base.SYSTEMS):
        ax = holder.inset_axes([0.055 + index * 0.295, 0.120, 0.260, 0.600])
        subset = regular.loc[regular["system"].eq(system)]
        negative = subset.loc[subset["desired"].eq(0)]
        positive = subset.loc[subset["desired"].eq(1)]

        ax.scatter(
            negative["chi_L"],
            negative["chi_SBU"],
            c=negative["chi_loop"],
            cmap=drive_cmap,
            norm=norm,
            marker="s",
            s=18,
            edgecolors="#1C2428",
            linewidths=0.55,
            alpha=0.92,
            zorder=2,
        )
        ax.scatter(
            positive["chi_L"],
            positive["chi_SBU"],
            c=positive["chi_loop"],
            cmap=drive_cmap,
            norm=norm,
            marker="o",
            s=18,
            edgecolors="white",
            linewidths=0.55,
            alpha=0.98,
            zorder=3,
        )

        ax.set_xlim(x_limits)
        ax.set_ylim(y_limits)
        x_tick_min = int(np.ceil(x_limits[0]))
        x_tick_max = int(np.floor(x_limits[1]))
        y_tick_min = int(np.ceil(y_limits[0]))
        y_tick_max = int(np.floor(y_limits[1]))
        ax.set_xticks(np.arange(x_tick_min, x_tick_max + 1))
        ax.set_yticks(np.arange(y_tick_min, y_tick_max + 1))
        ax.tick_params(labelsize=5.8, length=2.2, pad=1.4)
        ax.grid(which="major", color="#D9DFE1", linewidth=0.48, zorder=0)
        ax.set_xlabel(r"$\chi_L$", fontsize=6.5, labelpad=1.5)
        if index == 0:
            ax.set_ylabel(r"$\chi_{\rm SBU}$", fontsize=6.5, labelpad=1.5)
        else:
            ax.set_yticklabels([])
        ax.set_title(
            system,
            fontsize=7.7,
            fontweight="bold",
            color=base.COLORS[system],
            pad=3.0,
        )
        ax.text(
            0.97,
            0.035,
            (
                rf"$n_+={int(positive.shape[0])},\ "
                rf"n_-={int(negative.shape[0])}$"
            ),
            transform=ax.transAxes,
            fontsize=5.0,
            color="#566268",
            ha="right",
            va="bottom",
        )

    color_axis = holder.inset_axes([0.947, 0.150, 0.012, 0.535])
    scalar_mappable = matplotlib.cm.ScalarMappable(norm=norm, cmap=drive_cmap)
    colorbar = fig.colorbar(scalar_mappable, cax=color_axis)
    colorbar.set_label(r"$\chi_{\rm loop}$", fontsize=6.4, labelpad=3.0)
    colorbar.ax.tick_params(labelsize=5.5, width=0.5, length=2.2, pad=1.2)
    colorbar.outline.set_linewidth(0.55)
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#7C8589",
            markeredgecolor="white",
            markeredgewidth=0.65,
            markersize=5.3,
            label="target MOL",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor="#7C8589",
            markeredgecolor="#1C2428",
            markeredgewidth=0.65,
            markersize=5.0,
            label="other outcome",
        ),
    ]
    holder.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.745, 0.942),
        ncol=2,
        frameon=False,
        fontsize=5.8,
        handletextpad=0.45,
        columnspacing=1.25,
    )


def add_break_marks(left, right) -> None:
    size = 0.025
    kwargs_left = {
        "transform": left.transAxes,
        "color": "#445155",
        "clip_on": False,
        "lw": 0.8,
    }
    kwargs_right = {
        "transform": right.transAxes,
        "color": "#445155",
        "clip_on": False,
        "lw": 0.8,
    }
    left.plot((1 - size, 1 + size), (-size, +size), **kwargs_left)
    right.plot((-size, +size), (-size, +size), **kwargs_right)


def draw_positive_windows(fig, spec, frame: pd.DataFrame) -> None:
    holder = fig.add_subplot(spec)
    holder.axis("off")
    panel_label(
        holder,
        "c",
        "MOL-positive formic-acid window",
    )
    left = holder.inset_axes([0.00, 0.14, 0.22, 0.55])
    right = holder.inset_axes([0.285, 0.14, 0.705, 0.55])
    rows = {"NTB": 2, "BTB": 1, "BBC": 0}
    for axis in (left, right):
        axis.set_ylim(-0.55, 2.55)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="x", which="major", color="#DDE1E2", lw=0.55)
    left.set_xscale("linear")
    right.set_xscale("log")
    left.set_xlim(3.8e-4, 6.2e-4)
    right.set_xlim(0.35, 18.0)
    right.axvspan(0.35, 0.75, color="#F2A65A", alpha=0.17, lw=0)
    right.axvspan(10.0, 18.0, color="#6E8EA6", alpha=0.15, lw=0)
    for system in base.SYSTEMS:
        values = (
            frame.loc[
                frame["system"].eq(system) & frame["desired"].eq(1),
                "formic_acid_M",
            ]
            .astype(float)
            .to_numpy()
        )
        y = rows[system]
        jitter = np.linspace(-0.10, 0.10, len(values))
        low_mask = values < 0.01
        for axis, mask in ((left, low_mask), (right, ~low_mask)):
            axis.scatter(
                values[mask],
                y + jitter[mask],
                s=14,
                c=base.COLORS[system],
                edgecolors="white",
                linewidths=0.35,
                alpha=0.86,
                zorder=4,
            )
        if len(values):
            q05, q95 = np.quantile(values, [0.05, 0.95])
            right.plot(
                [q05, q95],
                [y, y],
                color=base.COLORS[system],
                lw=5.0,
                solid_capstyle="round",
                zorder=3,
            )
    left.set_yticks([0, 1, 2], ["BBC", "BTB", "NTB"])
    right.set_yticks([0, 1, 2], ["", "", ""])
    for label, system in zip(
        left.get_yticklabels(), ("BBC", "BTB", "NTB")
    ):
        label.set_color(base.COLORS[system])
        label.set_fontweight("bold")
    left.set_xticks([5e-4], ["0.0005"])
    right.set_xticks([0.5, 1, 5, 10], ["0.5", "1", "5", "10"])
    left.minorticks_off()
    right.minorticks_off()
    left.tick_params(axis="x", labelsize=5.8)
    right.tick_params(axis="x", labelsize=5.8)
    add_break_marks(left, right)
    holder.text(
        0.52,
        0.005,
        "total added formic acid / mol L$^{-1}$",
        transform=holder.transAxes,
        ha="center",
        va="top",
        fontsize=6.6,
    )
    holder.text(
        0.255,
        0.76,
        "strong drive\nexchange too slow",
        transform=holder.transAxes,
        ha="center",
        va="center",
        fontsize=5.5,
        color="#8B4C14",
    )
    holder.text(
        0.840,
        0.76,
        "weak drive\nconformational entropy",
        transform=holder.transAxes,
        ha="center",
        va="center",
        fontsize=5.5,
        color="#34546A",
    )
    holder.text(
        0.99,
        0.875,
        "bars: 5th–95th percentile",
        transform=holder.transAxes,
        ha="right",
        va="top",
        fontsize=5.2,
        color="#5C676B",
    )


def energy_curve(
    x: np.ndarray,
    wells: list[tuple[float, float, float]],
    baseline: float,
) -> np.ndarray:
    y = np.full_like(x, baseline, dtype=float)
    for center, depth, width in wells:
        y -= depth * np.exp(-((x - center) / width) ** 2)
    return y


def draw_landscape(
    ax,
    x0: float,
    width: float,
    title: str,
    color: str,
    flexible: bool,
    reversible: bool,
) -> None:
    x = np.linspace(0, 1, 400)
    if not flexible:
        y = 1.1 - 1.65 * x + 0.18 * np.sin(2.2 * np.pi * x)
        trap_centers: list[float] = []
    elif not reversible:
        y = energy_curve(
            x,
            [(0.22, 0.52, 0.10), (0.48, 0.72, 0.10), (0.72, 0.60, 0.10)],
            0.92,
        )
        y -= 0.85 * x
        trap_centers = [0.22, 0.48, 0.72]
    else:
        y = energy_curve(
            x,
            [(0.24, 0.20, 0.12), (0.50, 0.26, 0.12), (0.74, 0.22, 0.12)],
            0.72,
        )
        y -= 0.36 * x
        trap_centers = []
    xx = x0 + width * x
    ax.plot(xx, y, color=color, lw=1.6)
    ax.text(
        x0 + width / 2,
        1.17,
        title,
        fontsize=6.0,
        ha="center",
        va="bottom",
        color=color,
        fontweight="bold",
    )
    if trap_centers:
        trap_indices = [int(center * (len(x) - 1)) for center in trap_centers]
        ax.scatter(
            xx[trap_indices],
            y[trap_indices],
            s=10,
            c=color,
            edgecolors="white",
            linewidths=0.4,
            zorder=6,
        )
    final_index = int(np.argmin(y))
    ax.scatter(
        [xx[final_index]],
        [y[final_index]],
        marker="*",
        s=38,
        c="white" if flexible and not reversible else "#F5C247",
        edgecolors=color,
        linewidths=0.8,
        zorder=8,
    )
    ax.text(
        xx[final_index],
        max(y[final_index] - 0.13, -0.76),
        "ordered MOL",
        fontsize=4.9,
        color=color,
        ha="left" if final_index < len(x) / 2 else "right",
        va="top",
    )


def draw_energy(ax) -> None:
    panel_label(
        ax,
        "d",
        "Accessible geometry with limited conformational multiplicity",
    )
    ax.set_xlim(0, 3.15)
    ax.set_ylim(-0.95, 1.42)
    ax.set_xticks([])
    ax.set_ylabel("free energy")
    ax.set_yticks([])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    draw_landscape(
        ax,
        0.04,
        0.90,
        "matched + accessible",
        base.COLORS["NTB"],
        flexible=False,
        reversible=False,
    )
    draw_landscape(
        ax,
        1.12,
        0.90,
        "many states, strong drive",
        base.COLORS["BTB"],
        flexible=True,
        reversible=False,
    )
    draw_landscape(
        ax,
        2.18,
        0.90,
        "many states, reversible",
        base.COLORS["BBC"],
        flexible=True,
        reversible=True,
    )
    ax.text(0.10, -0.88, "direct assembly", fontsize=5.2, color="#4C595D")
    ax.text(1.21, -0.88, "kinetic traps", fontsize=5.2, color="#4C595D")
    ax.text(2.30, -0.88, "shallow exchange", fontsize=5.2, color="#4C595D")
    ax.set_xlabel("linkage progress / conformational states", labelpad=3)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(base.DATA)
    frame = frame.loc[frame["system"].isin(base.SYSTEMS)].copy()
    frame["desired"] = frame.analysis_positive.astype(int)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial"],
            "font.size": 7.0,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.sf": "Arial",
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(7.18, 8.62), facecolor="white")
    grid = GridSpec(
        3,
        2,
        figure=fig,
        height_ratios=[1.78, 1.22, 1.02],
        width_ratios=[0.78, 1.22],
        hspace=0.085,
        wspace=0.21,
        left=0.060,
        right=0.987,
        top=0.982,
        bottom=0.065,
    )
    draw_equations(fig.add_subplot(grid[0, :]))
    draw_activity_projection(fig, grid[1, :], frame)
    draw_positive_windows(fig, grid[2, 0], frame)
    draw_energy(fig.add_subplot(grid[2, 1]))
    blacken_gray_text(fig)
    base_path = OUTPUT / "trial_linkage_coordinates"
    fig.savefig(base_path.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(base_path.with_suffix(".pdf"), facecolor="white")
    fig.savefig(base_path.with_suffix(".svg"), facecolor="white")
    plt.close(fig)
    summary = (
        frame.loc[frame["desired"].eq(1)]
        .groupby("system")["formic_acid_M"]
        .quantile([0.05, 0.95])
        .unstack()
        .rename(columns={0.05: "q05_M", 0.95: "q95_M"})
    )
    summary.to_csv(OUTPUT / "positive_formic_acid_windows.csv")
    coordinate_frame = frame[
        [
            "system",
            "sample_id", "reaction_time_min", "linker_mM", "formulation_group_id",
            "desired",
            "formic_acid_M",
            "chi_L",
            "chi_SBU",
            "chi_loop",
            "formate_supply_limited",
        ]
    ]
    coordinate_frame.to_csv(
        OUTPUT / "figure4_activity_coordinates.csv", index=False
    )
    coordinate_frame.to_csv(OUTPUT / "figure4_coordinates.csv", index=False)
    print(base_path.with_suffix(".png").relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
