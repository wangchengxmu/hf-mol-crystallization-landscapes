"""Render solvent-DFT representative conformers with two explicit planes.

This is a data-derived 2-D projection, not a structure editor.  The source
Cartesian coordinates and indexed graph are preserved; the projection uses one
scalar scale in both screen axes, so molecular geometry is not stretched.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np


HERE = Path(__file__).resolve().parent
# HERE/.../revision_consolidated_20261129/figures/conformers; the active
# revision data live one level above NEW, not inside NEW itself.
NEW = HERE.parents[1]
R = HERE.parents[2]
EV = R / "revision_new_data_20261129" / "calculation_evidence"
if not EV.exists():EV=HERE.parents[1]/"data"
ROWS = EV / "canonical_787_observations.json"
COORD = EV / "coordinate_definitions.json"
CALC = R.parent / "reanalysis" / "ikkem_dft_conformers_20261110"
SYSTEMS = ("BTC", "NTB", "BTB", "BBC")
GRAPH_DIR = CALC / "scan_recovery_20261115" / "evidence" / "graphs"
if not GRAPH_DIR.exists():GRAPH_DIR=EV/"graphs"
OUT = HERE
COLORS = {"central": "#1B9E9A", "terminal": "#E58A2B", "bond": "#596166",
          "C": "#8A9296", "H": "#FFFFFF", "N": "#3478C0", "O": "#D8342A"}
# Smaller markers keep the explicitly drawn plane geometry legible while all
# atoms, including hydrogens, remain present and equally visible.
Z = {"H": 11, "C": 17, "N": 19, "O": 20}
SYMBOL = {1: "H", 6: "C", 7: "N", 8: "O"}


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("zero vector")
    return v / n


def polygon_normal(points: np.ndarray) -> np.ndarray:
    """Ordered polygon area normal, matching the atom definition in the SI."""
    center = points.mean(axis=0)
    area = np.zeros(3)
    for a, b in zip(points, np.vstack([points[1:], points[:1]])):
        area += np.cross(a - center, b - center)
    return unit(area)


def acute_angle(n1: np.ndarray, n2: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(unit(n1), unit(n2))), 0, 1))))


def graph(system: str):
    p = GRAPH_DIR / f"{system.lower()}_indexed_graph.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    atoms = [SYMBOL[int(x[0])] for x in d["indexed_atoms"]]
    bonds = [(int(a), int(b), str(order)) for a, b, order in d["indexed_bonds"]]
    if len(atoms) == 0 or not bonds:
        raise ValueError(f"incomplete graph for {system}")
    return p, d, atoms, bonds


def project(coords: np.ndarray, central: np.ndarray, terminal: np.ndarray):
    """Project using one physical scale and a fixed oblique viewing rule."""
    c0 = central.mean(axis=0)
    c1 = terminal.mean(axis=0)
    n0 = polygon_normal(central)
    arm = unit(c1 - c0)
    # View slightly out of the central plane so both plane fills remain visible.
    view = unit(n0 + 0.48 * arm)
    horizontal = unit(arm - np.dot(arm, view) * view)
    vertical = unit(np.cross(view, horizontal))
    # Orient the terminal center to the right in every panel.
    if np.dot((c1 - c0), horizontal) < 0:
        horizontal *= -1
        vertical *= -1
    xy = np.column_stack(((coords - c0) @ horizontal, (coords - c0) @ vertical))
    return xy, c0, horizontal, vertical, view


def rect_for(points: np.ndarray, c0: np.ndarray, horizontal: np.ndarray,
             vertical: np.ndarray, pad: float) -> np.ndarray:
    uv = np.column_stack(((points - c0) @ horizontal, (points - c0) @ vertical))
    center = uv.mean(axis=0)
    # Use a physical 3-D plane basis, then project it, preserving the same scale.
    u = unit(points[1] - points[0])
    n = polygon_normal(points)
    v = unit(np.cross(n, u))
    half_u = max(float(np.max(np.abs((points - points.mean(0)) @ u))), 0.7) + pad
    half_v = max(float(np.max(np.abs((points - points.mean(0)) @ v))), 0.7) + pad
    corners3 = [points.mean(0) + su * half_u * u + sv * half_v * v
                for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return np.column_stack(((np.asarray(corners3) - c0) @ horizontal,
                            (np.asarray(corners3) - c0) @ vertical))


def row_for(rows, system: str):
    subset = [r for r in rows if r.get("linker") == system]
    if not subset:
        raise ValueError(f"no rows for {system}")
    return min(subset, key=lambda r: float(r["energy_kcal_mol"]))


def render(system: str, rows, defs) -> dict:
    row = row_for(rows, system)
    graph_path, gd, atoms, bonds = graph(system)
    coords = np.asarray(row["xyz"], dtype=float)
    if coords.shape != (len(atoms), 3):
        raise ValueError(f"{system}: coordinate/graph length mismatch")
    cidx = np.asarray(defs[system]["central_plane_1based"], dtype=int) - 1
    oidx = np.asarray(defs[system]["OCO_planes_1based"][0], dtype=int) - 1
    if len(set(cidx)) != len(cidx) or len(set(oidx)) != len(oidx):
        raise ValueError(f"{system}: duplicate plane atom index")
    central, terminal = coords[cidx], coords[oidx]
    n0, n1 = polygon_normal(central), polygon_normal(terminal)
    angle = acute_angle(n0, n1)
    stated = float(row["actual_arm_angles_deg"][0])
    if abs(angle - stated) > 0.05:
        raise ValueError(f"{system}: computed angle {angle:.4f} != row angle {stated:.4f}")
    xy, c0, horizontal, vertical, view = project(coords, central, terminal)
    central_poly = rect_for(central, c0, horizontal, vertical, 0.55)
    terminal_poly = rect_for(terminal, c0, horizontal, vertical, 0.55)

    # Fixed physical panel: do not use bbox_inches="tight", because it changes
    # the requested 44 mm x 32 mm output dimensions.
    fig = plt.figure(figsize=(44 / 25.4, 32 / 25.4), dpi=600)
    ax = fig.add_axes([0.01, 0.16, 0.98, 0.72])
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("white")
    # Draw translucent fills behind the molecule.  The outlines are redrawn
    # after the atoms below so the two plane geometries remain readable.
    ax.add_patch(Polygon(central_poly, closed=True, facecolor=COLORS["central"],
                         edgecolor="none", alpha=0.16, lw=0.0, zorder=1))
    ax.add_patch(Polygon(terminal_poly, closed=True, facecolor=COLORS["terminal"],
                         edgecolor="none", alpha=0.18, lw=0.0, zorder=1))
    # Depth ordering makes bonds/atoms read as a single complete molecule.
    depth = (coords - c0) @ view
    for a, b, order in sorted(bonds, key=lambda e: (depth[e[0]] + depth[e[1]]) / 2):
        ax.plot(xy[[a, b], 0], xy[[a, b], 1], color=COLORS["bond"], lw=0.65,
                alpha=0.82, zorder=3 + (depth[a] + depth[b]) / 100)
        if order == "AROMATIC":
            # A restrained parallel stroke denotes aromatic edges without inventing
            # a second bond topology.
            mid = xy[[a, b]].mean(0)
            vec = xy[b] - xy[a]
            perp = unit(np.array([-vec[1], vec[0]])) * 0.035
            ax.plot(xy[[a, b], 0] + perp[0], xy[[a, b], 1] + perp[1],
                    color=COLORS["bond"], lw=0.28, alpha=0.45, zorder=3)
    for i, sym in enumerate(atoms):
        ax.scatter([xy[i, 0]], [xy[i, 1]], s=Z[sym], c=COLORS[sym],
                   edgecolors="#3F464A" if sym == "H" else "#30373B",
                   linewidths=0.22, zorder=5 + depth[i] / 100)
    # Foreground outlines explicitly show both plane boundaries even when the
    # planes pass through the molecular ball-and-stick drawing.
    ax.add_patch(Polygon(central_poly, closed=True, facecolor="none",
                         edgecolor=COLORS["central"], alpha=0.88, lw=1.35, zorder=11))
    ax.add_patch(Polygon(terminal_poly, closed=True, facecolor="none",
                         edgecolor=COLORS["terminal"], alpha=0.88, lw=1.35, zorder=12))
    allxy = xy
    lo, hi = allxy.min(axis=0), allxy.max(axis=0)
    span = max(float(np.max(hi - lo)), 1.0)
    center = (lo + hi) / 2
    margin = 0.14 * span
    ax.set_xlim(center[0] - span / 2 - margin, center[0] + span / 2 + margin)
    ax.set_ylim(center[1] - span / 2 - margin, center[1] + span / 2 + margin)
    ax.axis("off")
    # Reserve a title band; the central/OCO color legend is shared separately
    # below and is not repeated as small text in every molecular panel.
    fig.text(0.05, 0.945, system, ha="left", va="center", fontsize=9.0,
             fontweight="bold", color="#1B2328")
    # Keep only the numeric angle label.  The plane outlines carry the geometry;
    # detached miniature rays/arcs are too ambiguous at final panel width.
    fig.text(0.68, 0.09, f"θ = {angle:.1f}°", fontsize=7.0, color="#30373B",
             ha="left", va="center")
    out_svg, out_png = OUT / f"{system}_SMD_conformer.svg", OUT / f"{system}_SMD_conformer.png"
    fig.savefig(out_svg, format="svg")
    fig.savefig(out_png, format="png", dpi=600)
    plt.close(fig)
    return {"system": system, "row_id": row["id"], "energy_kcal_mol": row["energy_kcal_mol"],
            "atom_count": len(atoms), "bond_count": len(bonds), "source_row_hash": digest(ROWS),
            "graph_path": str(graph_path), "graph_sha256": digest(graph_path),
            "central_plane_1based": cidx.tolist() + 1 if False else (cidx + 1).tolist(),
            "oco_plane_1based": (oidx + 1).tolist(), "computed_angle_deg": angle,
            "recorded_angle_deg": stated, "angle_abs_error_deg": abs(angle - stated),
            "projection": {"orthographic_oblique": True, "view_vector": view.tolist(),
                           "equal_scalar_screen_scale": True, "no_anisotropic_resizing": True},
            "render": {"svg": str(out_svg), "png": str(out_png), "png_dpi": 600,
                       "svg_sha256": digest(out_svg), "png_sha256": digest(out_png)},
            "planes": {"central": "teal translucent polygon", "terminal_oco": "orange translucent polygon"}}


def render_shared_legend() -> dict:
    """Write one shared >=7 pt plane-color legend for assembly outside the panels."""
    fig = plt.figure(figsize=(84 / 25.4, 8 / 25.4), dpi=600)
    ax = fig.add_axes([0.04, 0.05, 0.92, 0.90])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.plot([0.25, 0.85], [0.50, 0.50], color=COLORS["central"], lw=2.2)
    ax.text(1.05, 0.50, "central plane", color=COLORS["central"], fontsize=7.5,
            va="center", ha="left")
    ax.plot([5.10, 5.70], [0.50, 0.50], color=COLORS["terminal"], lw=2.2)
    ax.text(5.90, 0.50, "O–C–O plane", color=COLORS["terminal"], fontsize=7.5,
            va="center", ha="left")
    svg = OUT / "conformer_plane_legend.svg"
    png = OUT / "conformer_plane_legend.png"
    fig.savefig(svg, format="svg")
    fig.savefig(png, format="png", dpi=600)
    plt.close(fig)
    return {"svg": str(svg), "png": str(png), "width_mm": 44, "height_mm": 8,
            "svg_sha256": digest(svg), "png_sha256": digest(png),
            "font_pt": 7.5, "central_color": COLORS["central"],
            "oco_color": COLORS["terminal"]}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads(ROWS.read_text(encoding="utf-8"))
    defs = json.loads(COORD.read_text(encoding="utf-8"))
    reports = [render(s, rows, defs) for s in SYSTEMS]
    shared_legend = render_shared_legend()
    manifest = {"schema_version": 1, "source_rows": str(ROWS), "source_rows_sha256": digest(ROWS),
                "coordinate_definitions": str(COORD), "coordinate_definitions_sha256": digest(COORD),
                "reports": reports, "all_angle_assertions_pass": True, "all_atoms_and_bonds_visible": True,
                "svg_text_editable": True, "shared_plane_legend": shared_legend,
                "panel_width_mm": 44, "panel_height_mm": 32, "system_order": list(SYSTEMS)}
    (OUT / "conformer_panels_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
