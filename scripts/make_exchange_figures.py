from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hf_mol.exchange import dai_site_response


COLORS = {
    "NTB": "#15989B",
    "BTB": "#F16A36",
    "BTC": "#6F7375",
    "BBC": "#244E6B",
}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "font.size": 10,
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            "axes.linewidth": 1.15,
            "xtick.major.width": 1.0,
            "ytick.major.width": 1.0,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def response_molecular(x_molecular: np.ndarray, fit: dict[str, object]) -> np.ndarray:
    return dai_site_response(
        3.0 * np.asarray(x_molecular, dtype=float),
        float(fit["accessible_fraction"]),
        float(fit["site_exchange_coefficient"]),
    ) / 3.0


def save(figure: plt.Figure, name: str) -> None:
    output = ROOT / "outputs" / "exchange" / name
    figure.savefig(output.with_suffix(".png"), dpi=600, facecolor="white")
    figure.savefig(output.with_suffix(".pdf"), facecolor="white")
    figure.savefig(output.with_suffix(".svg"), facecolor="white")


def plot_four_linkers(data: pd.DataFrame, fits: dict[str, object]) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(9.4, 7.2), constrained_layout=True)
    for axis, (linker, fit_key), letter in zip(
        axes.ravel(),
        (("NTB", "NTB"), ("BTB", "BTB"), ("BTC", "BTC"), ("BBC", "BBC_low")),
        "abcd",
        strict=True,
    ):
        subset = data.loc[data["linker"].eq(linker)]
        x = subset["solution_linker_to_formic_acid_ratio"].to_numpy(float)
        y = subset["recovered_solid_linker_to_formic_acid_ratio"].to_numpy(float)
        primary = subset["primary_fit"].astype(str).str.lower().eq("true").to_numpy()
        axis.scatter(
            x[primary], y[primary], s=42, color=COLORS[linker], edgecolor="white",
            linewidth=0.8, zorder=3, label="primary fit data"
        )
        if np.any(~primary):
            axis.scatter(
                x[~primary], y[~primary], s=42, facecolor="white",
                edgecolor=COLORS[linker], linewidth=1.3, zorder=3,
                label="high-loading sensitivity"
            )
        grid = np.linspace(0.16, 1.55, 400)
        fit = fits[fit_key]
        axis.plot(grid, response_molecular(grid, fit), color=COLORS[linker], linewidth=2.2)
        axis.set_title(linker, color=COLORS[linker], pad=7)
        axis.set_xlabel("n(linker)/n(FA) in solution")
        axis.set_ylabel("n(linker)/n(FA) in recovered solid")
        axis.text(-0.12, 1.03, letter, transform=axis.transAxes, fontsize=11, fontweight="bold")
        axis.text(
            0.97, 0.08,
            f"K$_{{site,app}}$ = {float(fit['site_exchange_coefficient']):.2f}\n"
            f"R$^2$ = {float(fit['r_squared']):.2f}",
            transform=axis.transAxes, ha="right", va="bottom", fontsize=8.8
        )
        axis.spines[["top", "right"]].set_visible(False)
    save(figure, "Figure_S11_four_linker_uptake_fits")
    plt.close(figure)


def plot_bbc_sensitivity(data: pd.DataFrame, fits: dict[str, object]) -> None:
    subset = data.loc[data["linker"].eq("BBC")]
    x = subset["solution_linker_to_formic_acid_ratio"].to_numpy(float)
    y = subset["recovered_solid_linker_to_formic_acid_ratio"].to_numpy(float)
    primary = subset["primary_fit"].astype(str).str.lower().eq("true").to_numpy()
    figure, axis = plt.subplots(figsize=(5.4, 4.2), constrained_layout=True)
    axis.scatter(x[primary], y[primary], s=52, color=COLORS["BBC"], edgecolor="white", linewidth=0.8)
    axis.scatter(x[~primary], y[~primary], s=52, facecolor="white", edgecolor=COLORS["BBC"], linewidth=1.4)
    grid = np.linspace(0.16, 1.55, 400)
    low = fits["BBC_low"]
    all_points = fits["BBC_all"]
    axis.plot(grid, response_molecular(grid, low), color=COLORS["BBC"], linewidth=2.3, label="low-loading fit")
    axis.plot(grid, response_molecular(grid, all_points), color="#D89B22", linewidth=2.0, linestyle="--", label="all-six-point sensitivity")
    axis.set_xlabel("n(BBC)/n(FA) in solution")
    axis.set_ylabel("n(BBC)/n(FA) in recovered solid")
    axis.legend(frameon=False, fontsize=8.5)
    axis.spines[["top", "right"]].set_visible(False)
    save(figure, "Figure_S13_BBC_fit_sensitivity")
    plt.close(figure)


def main() -> None:
    configure_matplotlib()
    data = pd.read_csv(ROOT / "data" / "processed" / "linker_exchange_site_equivalent.csv")
    report = json.loads((ROOT / "outputs" / "exchange" / "exchange_fit_parameters.json").read_text(encoding="utf-8"))
    plot_four_linkers(data, report["fits"])
    plot_bbc_sensitivity(data, report["fits"])
    print((ROOT / "outputs" / "exchange").relative_to(ROOT))


if __name__ == "__main__":
    main()
