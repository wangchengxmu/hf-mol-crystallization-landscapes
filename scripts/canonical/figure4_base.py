"""Figure 4 v6: three linkage steps, a 3D activity projection, and the
flexibility/reversibility interpretation.

The exact reaction quotients are shown in panel a.  Panel b uses three reduced
recipe coordinates, not thermodynamic free energies:

    chi_L    = log10[a(HCOOH)/a(LCOOH)]
    chi_SBU  = log10[a(HCOOH)/a(Hf6-F)]
    chi_loop = log10[a(HCOOH)]

For loop closure, all tethered-state activities and the effective molarity are
absorbed into K_loop,eff; HCOOH is only the variable bulk-solution term.
Activities are ideal-concentration proxies from the documented charge-balance
and SBU-formate-sink calculation.  The panels therefore report a sensitivity
analysis rather than measured thermodynamic activities.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skimage.measure import marching_cubes


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "outputs" / "linkage" / "activity_coordinate_reference_formulations.csv"
OUTPUT = ROOT / "outputs" / "figure4"
SYSTEMS = ("NTB", "BTB", "BBC")
COLORS = {"NTB": "#15989B", "BTB": "#F16A36", "BBC": "#244E6B"}
XCOL = "exchange_log_hcooh_over_lcooh"
YCOL = "log_a_hcooh"  # subtract log a(Hf6-F) below
ZCOL = "log_a_hcooh"
XLIM = (1.75, 4.15)
YLIM = (2.65, 4.90)
ZLIM = (-0.15, 1.30)
SEED = 20260729


def panel_label(ax, letter: str, title: str) -> None:
    ax.text(
        0.0,
        1.025,
        f"{letter}  {title}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.0,
        fontweight="bold",
        color="#222A2D",
    )


def node(ax, xy, radius=0.035, color="#67C6CC", edge="#356E73"):
    x, y = xy
    points = [
        (x + radius * np.cos(t), y + radius * np.sin(t))
        for t in np.linspace(0, 2 * np.pi, 7)[:-1]
    ]
    ax.add_patch(
        Polygon(points, closed=True, facecolor=color, edgecolor=edge, lw=1.0)
    )
    ax.text(x, y, "Hf$_6$", ha="center", va="center", fontsize=5.2)


def ligand(ax, start, end, color="#A1A9AC", lw=2.0):
    ax.plot(
        [start[0], end[0]],
        [start[1], end[1]],
        color=color,
        lw=lw,
        solid_capstyle="round",
    )
    ax.scatter(
        [start[0], end[0]],
        [start[1], end[1]],
        s=13,
        c="#D84B3E",
        zorder=5,
        edgecolors="white",
        linewidths=0.35,
    )


def reaction_cartoon(ax, y: float, kind: int) -> None:
    """Draw a minimal reactant/product scheme behind each equation."""
    if kind == 1:
        node(ax, (0.055, y))
        ligand(ax, (0.092, y), (0.150, y))
        ax.text(0.117, y + 0.035, "F", fontsize=5.4, ha="center")
        ax.text(0.174, y, "+ H–L", fontsize=6.2, va="center")
        ax.add_patch(
            FancyArrowPatch(
                (0.235, y),
                (0.285, y),
                arrowstyle="<|-|>",
                mutation_scale=8,
                lw=0.75,
                color="#536064",
            )
        )
        node(ax, (0.325, y))
        ligand(ax, (0.362, y), (0.435, y))
        ax.text(0.461, y, "+ HCOOH", fontsize=6.2, va="center")
    elif kind == 2:
        ligand(ax, (0.045, y), (0.115, y), color="#49555A")
        ax.text(0.080, y + 0.035, "MOL–L–H", fontsize=5.3, ha="center")
        ax.text(0.145, y, "+", fontsize=7.0, va="center")
        node(ax, (0.185, y))
        ligand(ax, (0.222, y), (0.270, y))
        ax.text(0.246, y + 0.034, "F", fontsize=5.4, ha="center")
        ax.add_patch(
            FancyArrowPatch(
                (0.292, y),
                (0.338, y),
                arrowstyle="<|-|>",
                mutation_scale=8,
                lw=0.75,
                color="#536064",
            )
        )
        ligand(ax, (0.360, y), (0.400, y), color="#49555A")
        node(ax, (0.435, y))
        ax.text(0.480, y, "+ HCOOH", fontsize=6.2, va="center")
    else:
        node(ax, (0.060, y))
        ligand(ax, (0.097, y), (0.172, y), color="#49555A")
        ax.text(0.137, y + 0.035, "tethered", fontsize=5.1, ha="center")
        node(ax, (0.225, y))
        ax.plot(
            [0.172, 0.205],
            [y, y],
            color="#8F9A9E",
            lw=1.1,
            ls=(0, (2, 2)),
        )
        ax.add_patch(
            FancyArrowPatch(
                (0.270, y),
                (0.320, y),
                arrowstyle="<|-|>",
                mutation_scale=8,
                lw=0.75,
                color="#536064",
            )
        )
        node(ax, (0.365, y))
        ligand(ax, (0.402, y), (0.470, y), color="#49555A")
        node(ax, (0.507, y))
        ax.plot([0.470, 0.507], [y, y], color="#49555A", lw=2.0)
        ax.text(0.535, y, "+ HCOOH", fontsize=6.2, va="center")


def draw_equations(ax) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_label(ax, "a", "Three elementary linkage steps")
    rows = [
        (
            0.80,
            "free-linker capture",
            r"$Q_L=\dfrac{a(\mathrm{Hf_6{-}L})\,a(\mathrm{HCOOH})}"
            r"{a(\mathrm{Hf_6{-}F})\,a(\mathrm{LCOOH})}$",
            r"$\chi_L=\log_{10}\dfrac{a(\mathrm{HCOOH})}{a(\mathrm{LCOOH})}$",
        ),
        (
            0.50,
            "free-SBU capture",
            r"$Q_{\mathrm{SBU}}=\dfrac{a(\mathrm{MOL{-}L{-}Hf_6})\,a(\mathrm{HCOOH})}"
            r"{a(\mathrm{MOL{-}LCOOH})\,a(\mathrm{Hf_6{-}F})}$",
            r"$\chi_{\mathrm{SBU}}=\log_{10}\dfrac{a(\mathrm{HCOOH})}{a(\mathrm{Hf_6{-}F})}$",
        ),
        (
            0.20,
            "intralayer loop closure",
            r"$Q_{\mathrm{loop}}=\dfrac{a(\mathrm{closed})\,a(\mathrm{HCOOH})}"
            r"{a(\mathrm{tethered\ LCOOH})\,a(\mathrm{tethered\ Hf_6{-}F})}$",
            r"$\chi_{\mathrm{loop}}=\log_{10}a(\mathrm{HCOOH})$"
            r"$\quad(K_{\mathrm{loop,eff}}\ \mathrm{contains\ tethering})$",
        ),
    ]
    for idx, (y, title, quotient, coordinate) in enumerate(rows, start=1):
        ax.add_patch(
            FancyBboxPatch(
                (0.01, y - 0.115),
                0.98,
                0.235,
                boxstyle="round,pad=0.006,rounding_size=0.010",
                facecolor="#F7F9F9",
                edgecolor="#D6DDDF",
                linewidth=0.65,
            )
        )
        reaction_cartoon(ax, y + 0.030, idx)
        ax.text(
            0.012,
            y + 0.115,
            f"{idx}. {title}",
            fontsize=6.6,
            fontweight="bold",
            va="top",
            color="#26363A",
        )
        ax.text(0.625, y + 0.050, quotient, fontsize=5.75, va="center")
        ax.text(
            0.625,
            y - 0.055,
            coordinate,
            fontsize=5.90 if idx < 3 else 5.25,
            va="center",
            color="#205E62",
        )


def model_for(frame: pd.DataFrame):
    features = frame[["chi_L", "chi_SBU", "chi_loop"]].to_numpy(float)
    target = frame["desired"].to_numpy(int)
    return make_pipeline(
        StandardScaler(),
        SVC(
            C=2.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=SEED,
        ),
    ).fit(features, target)


def add_probability_surface(ax, model, color: str) -> None:
    n = 30
    gx = np.linspace(*XLIM, n)
    gy = np.linspace(*YLIM, n)
    gz = np.linspace(*ZLIM, n)
    xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
    points = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    probability = model.predict_proba(points)[:, 1].reshape((n, n, n))
    if probability.min() > 0.5 or probability.max() < 0.5:
        return
    vertices, faces, _, _ = marching_cubes(
        probability,
        level=0.5,
        spacing=(
            (XLIM[1] - XLIM[0]) / (n - 1),
            (YLIM[1] - YLIM[0]) / (n - 1),
            (ZLIM[1] - ZLIM[0]) / (n - 1),
        ),
    )
    vertices += np.asarray([XLIM[0], YLIM[0], ZLIM[0]])
    surface = Poly3DCollection(
        vertices[faces],
        facecolor=color,
        edgecolor="none",
        alpha=0.16,
        zorder=1,
    )
    ax.add_collection3d(surface)


def draw_3d_maps(fig, spec, frame: pd.DataFrame) -> None:
    holder = fig.add_subplot(spec)
    holder.axis("off")
    panel_label(
        holder,
        "b",
        "Validated classifier projected into the three activity coordinates",
    )
    for index, system in enumerate(SYSTEMS):
        ax = holder.inset_axes(
            [0.005 + index * 0.331, 0.02, 0.320, 0.92],
            projection="3d",
        )
        sub = frame.loc[frame["system"].eq(system)].copy()
        regular = sub.loc[~sub["formate_supply_limited"]].copy()
        model = model_for(regular)
        add_probability_surface(ax, model, COLORS[system])
        neg = regular.loc[regular["desired"].eq(0)]
        pos = regular.loc[regular["desired"].eq(1)]
        ax.scatter(
            neg["chi_L"],
            neg["chi_SBU"],
            neg["chi_loop"],
            s=10,
            facecolors="white",
            edgecolors="#59666B",
            linewidths=0.55,
            alpha=0.82,
            depthshade=False,
        )
        ax.scatter(
            pos["chi_L"],
            pos["chi_SBU"],
            pos["chi_loop"],
            s=13,
            c=COLORS[system],
            edgecolors="white",
            linewidths=0.35,
            alpha=0.92,
            depthshade=False,
        )
        ax.set(xlim=XLIM, ylim=YLIM, zlim=ZLIM)
        ax.set_xticks([2, 3, 4])
        ax.set_yticks([3, 4])
        ax.set_zticks([0, 0.6, 1.2])
        ax.tick_params(labelsize=5.2, pad=-1)
        ax.set_xlabel(r"$\chi_L$", fontsize=6.0, labelpad=-5)
        ax.set_ylabel(r"$\chi_{\rm SBU}$", fontsize=6.0, labelpad=-5)
        ax.set_zlabel(r"$\chi_{\rm loop}$", fontsize=6.0, labelpad=-5)
        ax.set_title(
            system,
            fontsize=8.2,
            fontweight="bold",
            color=COLORS[system],
            pad=-5,
        )
        ax.view_init(elev=19, azim=-57)
        ax.grid(True)
        ax.xaxis.pane.set_alpha(0.04)
        ax.yaxis.pane.set_alpha(0.04)
        ax.zaxis.pane.set_alpha(0.04)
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
        loc="upper center",
        bbox_to_anchor=(0.64, 0.975),
        frameon=False,
        ncol=3,
        fontsize=5.8,
        handletextpad=0.35,
        columnspacing=0.8,
    )


def draw_positive_windows(ax, frame: pd.DataFrame) -> None:
    panel_label(
        ax,
        "c",
        "Observed modeled-positive windows in total added formic acid",
    )
    ax.set_xscale("log")
    rows = {"NTB": 2, "BTB": 1, "BBC": 0}
    ax.axvspan(0.35, 0.75, color="#F2A65A", alpha=0.17, lw=0)
    ax.axvspan(10.0, 18.0, color="#6E8EA6", alpha=0.15, lw=0)
    for system in SYSTEMS:
        sub = frame.loc[
            frame["system"].eq(system) & frame["desired"].eq(1),
            "formic_acid_M",
        ].astype(float)
        y = rows[system]
        jitter = np.linspace(-0.10, 0.10, len(sub))
        ax.scatter(
            sub,
            y + jitter,
            s=13,
            c=COLORS[system],
            edgecolors="white",
            linewidths=0.35,
            alpha=0.82,
            zorder=4,
        )
        q05, q95 = np.quantile(sub, [0.05, 0.95])
        ax.plot(
            [q05, q95],
            [y, y],
            color=COLORS[system],
            lw=5.0,
            solid_capstyle="round",
            zorder=3,
        )
    # Broken-axis symbol visually separates the isolated, very-low-acid NTB
    # point from the majority range without suppressing it.
    ax.axvspan(0.00035, 0.003, color="white", zorder=2)
    ax.text(0.00115, 1.98, "//", fontsize=12, ha="center", va="center", zorder=5)
    ax.set_xlim(3.5e-4, 18)
    ax.set_ylim(-0.55, 2.55)
    ax.set_yticks([0, 1, 2], ["BBC", "BTB", "NTB"])
    for label, system in zip(ax.get_yticklabels(), ("BBC", "BTB", "NTB")):
        label.set_color(COLORS[system])
        label.set_fontweight("bold")
    ax.set_xlabel("total added formic acid / mol L$^{-1}$")
    ax.set_ylabel("")
    ax.grid(axis="x", which="major", color="#DDE1E2", lw=0.55)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.text(
        0.51,
        2.40,
        "strong drive\nexchange too slow",
        ha="center",
        va="top",
        fontsize=5.8,
        color="#8B4C14",
    )
    ax.text(
        13.2,
        2.40,
        "weak drive\nconformer entropy",
        ha="center",
        va="top",
        fontsize=5.8,
        color="#34546A",
    )
    ax.text(
        0.00050,
        2.18,
        "NTB",
        ha="center",
        va="bottom",
        fontsize=5.6,
        color=COLORS["NTB"],
    )
    ax.text(
        0.98,
        0.03,
        "thick bars: 5th–95th percentile of modeled-positive points",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.4,
        color="#5C676B",
    )


def energy_curve(x, wells, baseline):
    y = np.full_like(x, baseline, dtype=float)
    for center, depth, width in wells:
        y -= depth * np.exp(-((x - center) / width) ** 2)
    return y


def draw_landscape(ax, x0, width, title, color, flexible, reversible):
    x = np.linspace(0, 1, 400)
    if not flexible:
        y = 1.1 - 1.65 * x + 0.18 * np.sin(2.2 * np.pi * x)
        ax.plot(x0 + width * x, y, color=color, lw=1.6)
    elif not reversible:
        y = energy_curve(
            x,
            [(0.22, 0.52, 0.10), (0.48, 0.72, 0.10), (0.72, 0.60, 0.10)],
            0.92,
        )
        y -= 0.85 * x
        ax.plot(x0 + width * x, y, color=color, lw=1.6)
    else:
        # Both intermediates and product are deliberately shallower than in
        # the strongly driven flexible case.
        y = energy_curve(
            x,
            [(0.24, 0.20, 0.12), (0.50, 0.26, 0.12), (0.74, 0.22, 0.12)],
            0.72,
        )
        y -= 0.36 * x
        ax.plot(x0 + width * x, y, color=color, lw=1.6)
    ax.text(
        x0 + width / 2,
        1.17,
        title,
        fontsize=6.1,
        ha="center",
        va="bottom",
        color=color,
        fontweight="bold",
    )


def draw_energy(ax) -> None:
    panel_label(
        ax,
        "d",
        "Flexibility changes the usable linkage-driving-force window",
    )
    ax.set_xlim(0, 3.15)
    ax.set_ylim(-0.85, 1.42)
    ax.set_xticks([])
    ax.set_ylabel("free energy")
    ax.set_yticks([])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    draw_landscape(
        ax,
        0.04,
        0.90,
        "locked + matched",
        COLORS["NTB"],
        flexible=False,
        reversible=False,
    )
    draw_landscape(
        ax,
        1.12,
        0.90,
        "flexible, strong drive",
        COLORS["BTB"],
        flexible=True,
        reversible=False,
    )
    draw_landscape(
        ax,
        2.18,
        0.90,
        "flexible, reversible",
        COLORS["BBC"],
        flexible=True,
        reversible=True,
    )
    ax.text(0.10, -0.73, "direct assembly", fontsize=5.5, color="#4C595D")
    ax.text(1.21, -0.73, "kinetic traps", fontsize=5.5, color="#4C595D")
    ax.text(2.30, -0.73, "shallow exchange", fontsize=5.5, color="#4C595D")
    ax.set_xlabel("linkage progress / conformational states", labelpad=3)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DATA)
    frame["chi_L"] = frame[XCOL]
    frame["chi_SBU"] = frame["log_a_hcooh"] - frame["log_a_hf6_supply"]
    frame["chi_loop"] = frame["log_a_hcooh"]
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.0,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(7.18, 8.45), facecolor="white")
    gs = GridSpec(
        3,
        2,
        figure=fig,
        height_ratios=[1.50, 1.46, 1.05],
        width_ratios=[1.17, 0.83],
        hspace=0.36,
        wspace=0.22,
        left=0.055,
        right=0.985,
        top=0.982,
        bottom=0.065,
    )
    draw_equations(fig.add_subplot(gs[0, :]))
    draw_3d_maps(fig, gs[1, :], frame)
    draw_positive_windows(fig.add_subplot(gs[2, 0]), frame)
    draw_energy(fig.add_subplot(gs[2, 1]))
    base = OUTPUT / "figure4_three_step_reversibility_v6"
    fig.savefig(base.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), facecolor="white")
    fig.savefig(base.with_suffix(".svg"), facecolor="white")
    plt.close(fig)
    summary = (
        frame.loc[frame["desired"].eq(1)]
        .groupby("system")["formic_acid_M"]
        .quantile([0.05, 0.95])
        .unstack()
        .rename(columns={0.05: "q05_M", 0.95: "q95_M"})
    )
    summary.to_csv(OUTPUT / "positive_formic_acid_windows.csv")
    frame[
        [
            "system",
            "formulation_group_id",
            "desired",
            "formic_acid_M",
            "chi_L",
            "chi_SBU",
            "chi_loop",
            "formate_supply_limited",
        ]
    ].to_csv(OUTPUT / "figure4_coordinates.csv", index=False)
    print(base.with_suffix(".png").relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
