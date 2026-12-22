"""Construct a binned atlas of the five-component formulation simplex.

Each formulation is a closed one-millilitre mixture, so the five dispensed
fractions contain four independent degrees of freedom rather than five.  The
atlas uses explicit bins in two outer coordinates (formic-acid and linker
fractions).  At every outer bin, a ternary triangle resolves the normalized
residual shares of water, Hf-precursor stock, and TEA stock:

    r = 1 - f_FA - f_L
    (u_water, u_Hf, u_TEA) = (f_water, f_Hf, f_TEA) / r

For each populated outer bin, the model colour is averaged over the distinct
measured formic-acid/linker coordinate pairs in that bin.  This makes the
background and the overlaid observations refer to the same outer-coordinate
support.  Empty outer bins are retained as pale, dashed extrapolations.
Support is encoded continuously by opacity and quantified from nearest-
neighbour distance in standardized isometric log-ratio space.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd
from scipy.linalg import helmert
from sklearn.base import clone
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
OUTPUT = ROOT / "outputs" / "figure3_atlas"
OUTPUT.mkdir(parents=True, exist_ok=True)

SYSTEMS = ("NTB", "BTB", "BBC")
SYSTEM_COLORS = {"NTB": "#15989A", "BTB": "#F26B38", "BBC": "#234A68"}
FRACTION_COLUMNS = [
    "water_fraction",
    "hf_fraction",
    "linker_fraction",
    "formic_acid_fraction",
    "tea_fraction",
]
REMAINDER_COLUMNS = ["water_fraction", "hf_fraction", "tea_fraction"]
OUTER_X = "formic_acid_fraction"
OUTER_Y = "linker_fraction"
X_ANCHORS = np.asarray([0.001, 0.06, 0.18, 0.40], dtype=float)
Y_ANCHORS = np.asarray([0.08, 0.20, 0.38], dtype=float)
FA_STOCK_M = {"NTB": 26.5, "BTB": 26.5, "BBC": 21.74}
LINKER_STOCK_MM = {"NTB": (13.0,), "BTB": (11.4,), "BBC": (5.0, 7.5)}
PARAMETER_GRID = tuple(
    (c_value, gamma_value)
    for c_value in (0.5, 2.0, 8.0, 32.0)
    for gamma_value in (0.08, 0.25, 0.8)
)
OUTER_REPEATS = 4
OUTER_FOLDS = 5
INNER_FOLDS = 3
TRIANGLE_LEVELS = 16

PROBABILITY_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "mol_probability",
    ["#F5F1E8", "#B7DED2", "#4FA7A4", "#173F5F"],
)


@dataclass
class ModelAudit:
    system: str
    frame: pd.DataFrame
    labels: np.ndarray
    groups: np.ndarray
    weights: np.ndarray
    mean_oof_probability: np.ndarray
    repeat_metrics: pd.DataFrame
    fitted_models: list[Pipeline]
    selected_parameters: pd.DataFrame
    support_points: np.ndarray
    support_threshold: float


def load_system(system: str) -> pd.DataFrame:
    frame = pd.read_csv(DATA / f"{system.lower()}_formulations.csv")
    frame["binary_target"] = frame["analysis_positive"].astype(int)
    counts = frame["formulation_group_id"].value_counts()
    frame["formulation_weight"] = (
        1.0 / frame["formulation_group_id"].map(counts).astype(float)
    )
    return frame


def ilr_transform(values: pd.DataFrame | np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    array = np.clip(array, 1e-9, None)
    array /= array.sum(axis=1, keepdims=True)
    basis = helmert(array.shape[1], full=False)
    return np.log(array) @ basis.T


def make_estimator(
    c_value: float, gamma_value: float, seed: int
) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                SVC(
                    kernel="rbf",
                    C=float(c_value),
                    gamma=float(gamma_value),
                    probability=True,
                    class_weight="balanced",
                    random_state=int(seed),
                ),
            ),
        ]
    )


def weighted_auc(
    labels: np.ndarray, probabilities: np.ndarray, weights: np.ndarray
) -> float:
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, probabilities, sample_weight=weights))


def select_inner_parameters(
    x: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    weights: np.ndarray,
    seed: int,
) -> tuple[float, float, float]:
    splitter = StratifiedGroupKFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=seed,
    )
    splits = list(splitter.split(x, labels, groups))
    if any(set(groups[train]) & set(groups[test]) for train, test in splits):
        raise RuntimeError("Inner-fold recipe group leakage")
    rows = []
    for parameter_index, (c_value, gamma_value) in enumerate(PARAMETER_GRID):
        probabilities = np.full(len(labels), np.nan, dtype=float)
        for fold, (train, test) in enumerate(splits):
            estimator = make_estimator(
                c_value,
                gamma_value,
                seed + 1000 * parameter_index + fold,
            )
            estimator.fit(x[train], labels[train], model__sample_weight=weights[train])
            probabilities[test] = estimator.predict_proba(x[test])[:, 1]
        rows.append(
            {
                "C": c_value,
                "gamma": gamma_value,
                "auc": weighted_auc(labels, probabilities, weights),
                "brier": float(
                    np.average((probabilities - labels) ** 2, weights=weights)
                ),
            }
        )
    result = pd.DataFrame(rows).sort_values(
        ["auc", "brier", "C", "gamma"],
        ascending=[False, True, True, True],
    )
    best = result.iloc[0]
    return float(best["C"]), float(best["gamma"]), float(best["auc"])


def choose_threshold(
    labels: np.ndarray, probabilities: np.ndarray, weights: np.ndarray
) -> tuple[float, float]:
    candidates = np.unique(
        np.concatenate(
            [
                np.asarray([0.5]),
                np.linspace(0.05, 0.95, 181),
                probabilities,
            ]
        )
    )
    scores = np.asarray(
        [
            balanced_accuracy_score(
                labels,
                probabilities >= threshold,
                sample_weight=weights,
            )
            for threshold in candidates
        ],
        dtype=float,
    )
    best = float(scores.max())
    tied = candidates[np.isclose(scores, best)]
    threshold = float(tied[np.argmin(np.abs(tied - 0.5))])
    return threshold, best


def model_audit(system: str, frame=None, *, two_variable=False) -> ModelAudit:
    frame = load_system(system) if frame is None else frame.copy()
    x = ilr_transform(frame[FRACTION_COLUMNS])
    if two_variable:
        x = np.log(frame[[OUTER_X, OUTER_Y]].to_numpy(dtype=float))
    labels = frame["binary_target"].to_numpy(dtype=int)
    groups = frame["formulation_group_id"].astype(str).to_numpy()
    weights = frame["formulation_weight"].to_numpy(dtype=float)
    probability_sum = np.zeros(len(frame), dtype=float)
    probability_count = np.zeros(len(frame), dtype=int)
    fitted_models: list[Pipeline] = []
    parameter_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []

    for repeat in range(OUTER_REPEATS):
        splitter = StratifiedGroupKFold(
            n_splits=OUTER_FOLDS,
            shuffle=True,
            random_state=20260727 + repeat,
        )
        fold_assignment = np.full(len(frame), -1)
        repeat_probability = np.full(len(frame), np.nan, dtype=float)
        for fold, (train, test) in enumerate(splitter.split(x, labels, groups)):
            if set(groups[train]) & set(groups[test]) or np.any(fold_assignment[test] != -1):
                raise RuntimeError("Duplicate held-out row or recipe group leakage")
            fold_assignment[test] = fold
            c_value, gamma_value, inner_auc = select_inner_parameters(
                x[train],
                labels[train],
                groups[train],
                weights[train],
                seed=31000 + 100 * repeat + fold,
            )
            estimator = make_estimator(
                c_value,
                gamma_value,
                seed=41000 + 100 * repeat + fold,
            )
            estimator.fit(
                x[train],
                labels[train],
                model__sample_weight=weights[train],
            )
            repeat_probability[test] = estimator.predict_proba(x[test])[:, 1]
            fitted_models.append(estimator)
            parameter_rows.append(
                {
                    "system": system,
                    "outer_repeat": repeat,
                    "outer_fold": fold,
                    "C": c_value,
                    "gamma": gamma_value,
                    "inner_weighted_auc": inner_auc,
                }
            )
        if np.isnan(repeat_probability).any():
            raise RuntimeError(f"Incomplete outer OOF vector for {system}")
        threshold, balanced = choose_threshold(
            labels, repeat_probability, weights
        )
        metric_rows.append(
            {
                "system": system,
                "outer_repeat": repeat,
                "weighted_oof_roc_auc": weighted_auc(
                    labels, repeat_probability, weights
                ),
                "weighted_oof_brier": float(
                    np.average(
                        (repeat_probability - labels) ** 2,
                        weights=weights,
                    )
                ),
                "balanced_accuracy_at_repeat_selected_threshold": balanced,
                "repeat_selected_threshold": threshold,
            }
        )
        frame[f"fold_{repeat}"] = fold_assignment
        frame[f"heldout_score_{repeat}"] = repeat_probability
        probability_sum += repeat_probability
        probability_count += 1

    mean_oof = probability_sum / probability_count
    unique_compositions = (
        frame[FRACTION_COLUMNS].drop_duplicates().reset_index(drop=True)
    )
    support_points = ilr_transform(unique_compositions)
    support_scaler = StandardScaler().fit(support_points)
    support_points_scaled = support_scaler.transform(support_points)
    nearest = NearestNeighbors(n_neighbors=2).fit(support_points_scaled)
    distances = nearest.kneighbors(support_points_scaled)[0][:, 1]
    support_threshold = float(np.quantile(distances, 0.95))

    # Store the support scaler in a lightweight pipeline-shaped object by
    # appending it to the frame attrs; this stays internal and avoids adding a
    # second dataclass field.
    frame.attrs["support_mean"] = support_scaler.mean_.tolist()
    frame.attrs["support_scale"] = support_scaler.scale_.tolist()
    return ModelAudit(
        system=system,
        frame=frame,
        labels=labels,
        groups=groups,
        weights=weights,
        mean_oof_probability=mean_oof,
        repeat_metrics=pd.DataFrame(metric_rows),
        fitted_models=fitted_models,
        selected_parameters=pd.DataFrame(parameter_rows),
        support_points=support_points_scaled,
        support_threshold=support_threshold,
    )


def ensemble_predict(
    audit: ModelAudit, compositions: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = ilr_transform(compositions)
    probabilities = np.vstack(
        [model.predict_proba(x)[:, 1] for model in audit.fitted_models]
    )
    mean = probabilities.mean(axis=0)
    standard_deviation = probabilities.std(axis=0, ddof=1)
    return mean, standard_deviation, support_strength_at(audit, x)


def support_strength_at(audit: ModelAudit, x: np.ndarray) -> np.ndarray:
    support_mean = np.asarray(audit.frame.attrs["support_mean"], dtype=float)
    support_scale = np.asarray(audit.frame.attrs["support_scale"], dtype=float)
    scaled = (x - support_mean) / support_scale
    nearest = NearestNeighbors(n_neighbors=1).fit(audit.support_points)
    distance = nearest.kneighbors(scaled)[0][:, 0]
    ratio = distance / max(audit.support_threshold, 1e-9)
    support_strength = np.exp(-(ratio**2.2))
    return support_strength


def triangle_grid(levels: int = TRIANGLE_LEVELS) -> np.ndarray:
    rows = []
    # A half-step offset avoids exact zeros while still displaying the edges.
    for water in range(levels + 1):
        for hf in range(levels + 1 - water):
            tea = levels - water - hf
            vector = np.asarray([water, hf, tea], dtype=float) + 0.22
            rows.append(vector / vector.sum())
    return np.asarray(rows, dtype=float)


TRIANGLE_POINTS = triangle_grid()
TERNARY_VERTICES = np.asarray(
    [
        [-0.50, -0.29],  # water, lower left
        [0.50, -0.29],  # Hf, lower right
        [0.00, 0.58],  # TEA, top
    ],
    dtype=float,
)


def barycentric_xy(shares: np.ndarray) -> np.ndarray:
    return shares @ TERNARY_VERTICES


def composition_query(
    formic_fraction: float,
    linker_fraction: float,
    residual_shares: np.ndarray,
) -> np.ndarray:
    residual = 1.0 - formic_fraction - linker_fraction
    if residual <= 0:
        raise ValueError("Invalid outer composition; no residual fraction")
    query = np.zeros((len(residual_shares), 5), dtype=float)
    query[:, 0] = residual * residual_shares[:, 0]
    query[:, 1] = residual * residual_shares[:, 1]
    query[:, 2] = linker_fraction
    query[:, 3] = formic_fraction
    query[:, 4] = residual * residual_shares[:, 2]
    return query


def nearest_anchor_indices(values: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    return np.argmin(np.abs(values[:, None] - anchors[None, :]), axis=1)


def grouped_observations(audit: ModelAudit) -> pd.DataFrame:
    frame = audit.frame.copy()
    aggregation: dict[str, object] = {
        **{column: "first" for column in FRACTION_COLUMNS},
        "sample_id": lambda x: "|".join(x),
        "binary_target": "mean",
    }
    if audit.system == "BBC":
        aggregation["pxrd_class"] = lambda values: "|".join(
            sorted(set(values.astype(str)))
        )
    grouped = (
        frame.groupby(["formulation_group_id", "formic_acid_M", "linker_mM", "reaction_time_min"], as_index=False)
        .agg(aggregation)
        .reset_index(drop=True)
    )
    grouped["x_anchor"] = nearest_anchor_indices(
        grouped[OUTER_X].to_numpy(dtype=float), X_ANCHORS
    )
    grouped["y_anchor"] = nearest_anchor_indices(
        grouped[OUTER_Y].to_numpy(dtype=float), Y_ANCHORS
    )
    residual = 1.0 - grouped[OUTER_X] - grouped[OUTER_Y]
    grouped["water_share"] = grouped["water_fraction"] / residual
    grouped["hf_share"] = grouped["hf_fraction"] / residual
    grouped["tea_share"] = grouped["tea_fraction"] / residual
    return grouped


def outer_bin_prediction(
    audit: ModelAudit,
    groups: pd.DataFrame,
    x_index: int,
    y_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Average a ternary score surface over measured outer-coordinate support.

    A populated tile is evaluated at every distinct measured formic-acid/linker
    fraction pair assigned to the tile.  The displayed mean and dispersion are
    then taken over both model members and those measured outer-coordinate
    pairs.  Empty tiles use the historical anchor as an explicitly marked
    extrapolation so that the atlas remains geometrically complete.
    """
    subset = groups.loc[
        groups["x_anchor"].eq(x_index) & groups["y_anchor"].eq(y_index)
    ]
    pairs = subset[[OUTER_X, OUTER_Y]].drop_duplicates()
    if pairs.empty:
        query = composition_query(
            float(X_ANCHORS[x_index]),
            float(Y_ANCHORS[y_index]),
            TRIANGLE_POINTS,
        )
        mean, standard_deviation, support = ensemble_predict(audit, query)
        return mean, standard_deviation, support, 0

    means = []
    variances = []
    supports = []
    for row in pairs.itertuples(index=False):
        query = composition_query(float(row[0]), float(row[1]), TRIANGLE_POINTS)
        mean, standard_deviation, support = ensemble_predict(audit, query)
        means.append(mean)
        variances.append(standard_deviation**2)
        supports.append(support)
    mean_array = np.vstack(means)
    variance_array = np.vstack(variances)
    combined_mean = mean_array.mean(axis=0)
    combined_second_moment = (variance_array + mean_array**2).mean(axis=0)
    combined_deviation = np.sqrt(
        np.maximum(combined_second_moment - combined_mean**2, 0.0)
    )
    combined_support = np.vstack(supports).mean(axis=0)
    return combined_mean, combined_deviation, combined_support, len(pairs)


def format_concentration_range(values: pd.Series, unit: str) -> str:
    """Format the observed concentration range assigned to one outer bin."""
    clean = values.dropna().to_numpy(dtype=float)
    if len(clean) == 0:
        return "not\nsampled"
    low = float(np.min(clean))
    high = float(np.max(clean))
    if unit == "M":
        low_text = f"{low:.2g}"
        high_text = f"{high:.2g}"
    else:
        low_text = f"{low:.1f}"
        high_text = f"{high:.1f}"
    if np.isclose(low, high, rtol=0.0, atol=1e-9):
        return low_text
    return f"{low_text}\N{EN DASH}\n{high_text}"


def format_linker_concentration(system: str, fraction: float) -> str:
    stocks = LINKER_STOCK_MM[system]
    if len(stocks) == 1:
        return f"{fraction * stocks[0]:.1f}"
    low, high = sorted(fraction * np.asarray(stocks))
    return f"{low:.1f}\N{EN DASH}\n{high:.1f}"


def plot_observation(
    axis,
    system: str,
    row: pd.Series,
    center_x: float,
    center_y: float,
    scale: float,
) -> None:
    shares = np.asarray(
        [[row["water_share"], row["hf_share"], row["tea_share"]]],
        dtype=float,
    )
    point = barycentric_xy(shares)[0] * scale + np.asarray([center_x, center_y])
    if system in {"NTB", "BTB"}:
        probability = float(row["binary_target"])
        if np.isclose(probability, 0.5):
            marker = "o"
            face = "#FFFFFF"
            edge = "#202629"
            axis.scatter(
                [point[0]],
                [point[1]],
                marker=marker,
                s=24,
                facecolor=face,
                edgecolor=edge,
                linewidth=0.8,
                zorder=6,
            )
            axis.scatter(
                [point[0]],
                [point[1]],
                marker="o",
                s=9,
                facecolor=SYSTEM_COLORS[system],
                edgecolor="none",
                zorder=7,
            )
        else:
            axis.scatter(
                [point[0]],
                [point[1]],
                marker="o",
                s=24,
                facecolor=(
                    SYSTEM_COLORS[system] if probability > 0.5 else "#FFFFFF"
                ),
                edgecolor="#202629",
                linewidth=0.75,
                zorder=6,
            )
        return

    classes = set(str(row.get("pxrd_class", "")).split("|"))
    if "target_phase" in classes and len(classes) == 1:
        marker, face, edge = "D", "#173F5F", "#173F5F"
    elif "mixed_phase" in classes or "target_phase" in classes:
        marker, face, edge = "s", "#DEA927", "#6F5310"
    elif "other_crystalline" in classes:
        marker, face, edge = "x", "#4E8F84", "#4E8F84"
    else:
        marker, face, edge = "o", "#FFFFFF", "#7E898E"
    if marker == "x":
        axis.scatter(
            [point[0]],
            [point[1]],
            marker=marker,
            s=28,
            color=edge,
            linewidth=0.85,
            zorder=6,
        )
    else:
        axis.scatter(
            [point[0]],
            [point[1]],
            marker=marker,
            s=28,
            facecolor=face,
            edgecolor=edge,
            linewidth=0.85,
            zorder=6,
        )


def plot_atlas_panel(
    axis,
    audit: ModelAudit,
    panel_letter: str,
    *,
    compact: bool = False,
    show_y_label: bool = True,
    clean_title: bool = False,
    show_axis_labels: bool = True,
    show_vertex_text: bool = True,
    show_dispersion_star: bool = True,
    triangle_scale: float = 0.78,
    concentration_only: bool = False,
    show_extrapolation_text: bool = True,
) -> None:
    system = audit.system
    groups = grouped_observations(audit)
    local_xy = barycentric_xy(TRIANGLE_POINTS)
    cmap_norm = mcolors.Normalize(0.0, 1.0)

    for x_index in range(len(X_ANCHORS)):
        for y_index in range(len(Y_ANCHORS)):
            center_x = float(x_index)
            center_y = float(y_index)
            mean, standard_deviation, support, n_outer_pairs = outer_bin_prediction(
                audit, groups, x_index, y_index
            )
            base_rgba = PROBABILITY_CMAP(cmap_norm(mean))
            if n_outer_pairs:
                base_rgba[:, 3] = 0.20 + 0.80 * support
            else:
                base_rgba[:, 3] = 0.05 + 0.16 * support
            coordinates = (
                local_xy * triangle_scale
                + np.asarray([center_x, center_y], dtype=float)
            )
            axis.scatter(
                coordinates[:, 0],
                coordinates[:, 1],
                c=base_rgba,
                s=24,
                marker="h",
                linewidth=0,
                rasterized=True,
                zorder=1,
            )
            boundary = TERNARY_VERTICES * triangle_scale + np.asarray(
                [center_x, center_y]
            )
            median_support = float(np.median(support)) if n_outer_pairs else 0.0
            axis.add_patch(
                Polygon(
                    boundary,
                    closed=True,
                    fill=False,
                    edgecolor=(
                        "#384247" if median_support >= 0.35 else "#9AA3A7"
                    ),
                    linestyle="-" if median_support >= 0.35 else "--",
                    linewidth=0.75,
                    zorder=4,
                )
            )
            if show_extrapolation_text and n_outer_pairs == 0:
                axis.text(
                    center_x,
                    center_y,
                    "outer bin\nunsampled",
                    ha="center",
                    va="center",
                    fontsize=5.4,
                    color="#606A6E",
                    rotation=0,
                    zorder=5,
                )
            if (
                show_dispersion_star
                and float(np.mean(standard_deviation)) > 0.16
            ):
                axis.scatter(
                    [center_x],
                    [center_y - 0.48],
                    marker="*",
                    s=14,
                    color="#8B2F55",
                    zorder=5,
                )

    for _, row in groups.iterrows():
        plot_observation(
            axis,
            system,
            row,
            center_x=float(int(row["x_anchor"])),
            center_y=float(int(row["y_anchor"])),
            scale=triangle_scale,
        )

    if concentration_only:
        x_labels = [
            format_concentration_range(
                groups.loc[groups["x_anchor"].eq(index), "formic_acid_M"], "M"
            )
            for index in range(len(X_ANCHORS))
        ]
        y_labels = [
            format_concentration_range(
                groups.loc[groups["y_anchor"].eq(index), "linker_mM"], "mM"
            )
            for index in range(len(Y_ANCHORS))
        ]
    else:
        x_labels = [
            f"{fraction:g}\n{fraction * FA_STOCK_M[system]:.2g} M"
            for fraction in X_ANCHORS
        ]
        y_labels = [
            f"{fraction:g}  ({format_linker_concentration(system, fraction)} mM)"
            for fraction in Y_ANCHORS
        ]
    tick_size = 4.7 if compact else 7.0
    label_size = 5.5 if compact else 8.2
    title_size = 6.6 if compact else 10.0
    vertex_size = 4.5 if compact else 6.8
    axis.set_xticks(range(len(X_ANCHORS)), x_labels, fontsize=tick_size)
    axis.set_yticks(range(len(Y_ANCHORS)), y_labels, fontsize=tick_size)
    if show_axis_labels:
        axis.set_xlabel(
            "Formic-acid volume fraction\n(nominal concentration)",
            fontsize=label_size,
            labelpad=2 if compact else 4,
        )
    else:
        axis.set_xlabel("")
    if show_y_label and show_axis_labels:
        axis.set_ylabel(
            "Linker volume fraction\n(nominal concentration)",
            fontsize=label_size,
            labelpad=2 if compact else 4,
        )
    else:
        axis.set_ylabel("")
    axis.set_xlim(-0.63, len(X_ANCHORS) - 0.37)
    axis.set_ylim(-0.58, len(Y_ANCHORS) - 0.30)
    axis.set_aspect("equal", adjustable="box")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(False)

    metrics = audit.repeat_metrics
    auc_aggregate = weighted_auc(
        audit.labels,
        audit.mean_oof_probability,
        audit.weights,
    )
    auc_low, auc_high = np.quantile(
        metrics["weighted_oof_roc_auc"], [0.025, 0.975]
    )
    if clean_title:
        title = f"{panel_letter}  {system}"
    else:
        title = (
            f"{panel_letter}  {system}  |  OOF AUC {auc_aggregate:.2f}"
            if compact
            else f"{panel_letter}  {system}  |  grouped OOF ROC-AUC {auc_aggregate:.2f}"
        )
    axis.set_title(
        title,
        loc="left",
        color=SYSTEM_COLORS[system],
        fontsize=title_size,
        fontweight="bold",
        pad=2 if compact else 4,
    )
    if show_vertex_text:
        axis.text(
            0.02,
            0.98,
            "triangle vertices:  H$_2$O / Hf stock / TEA stock",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=vertex_size,
            color="#3F484C",
        )


def common_domain_samples(
    audits: dict[str, ModelAudit],
    requested: int = 50_000,
    seed: int = 20260727,
) -> np.ndarray:
    minima = np.max(
        np.vstack(
            [
                audit.frame[FRACTION_COLUMNS].min().to_numpy(dtype=float)
                for audit in audits.values()
            ]
        ),
        axis=0,
    )
    maxima = np.min(
        np.vstack(
            [
                audit.frame[FRACTION_COLUMNS].max().to_numpy(dtype=float)
                for audit in audits.values()
            ]
        ),
        axis=0,
    )
    rng = np.random.default_rng(seed)
    retained = []
    while sum(len(batch) for batch in retained) < requested:
        candidate = rng.dirichlet(np.ones(5), size=250_000)
        mask = np.all(candidate >= minima, axis=1) & np.all(
            candidate <= maxima, axis=1
        )
        retained.append(candidate[mask])
        if len(retained) > 30:
            raise RuntimeError("Common-domain rejection sampling is inefficient")
    return np.vstack(retained)[:requested]


def make_common_domain_summary(
    audits: dict[str, ModelAudit],
    samples: np.ndarray | None = None,
) -> pd.DataFrame:
    if samples is None:
        samples = common_domain_samples(audits)
    rows = []
    for system, audit in audits.items():
        x = ilr_transform(samples)
        predictions = np.vstack(
            [model.predict_proba(x)[:, 1] for model in audit.fitted_models]
        )
        positive_fraction = (predictions >= 0.5).mean(axis=1)
        rows.append(
            {
                "system": system,
                "reference_domain": (
                    "uniform Dirichlet measure restricted to intersection of "
                    "the three systems' observed componentwise fraction ranges"
                ),
                "n_reference_compositions": len(samples),
                "median_model_positive_fraction": float(
                    np.median(positive_fraction)
                ),
                "q025_model_positive_fraction": float(
                    np.quantile(positive_fraction, 0.025)
                ),
                "q975_model_positive_fraction": float(
                    np.quantile(positive_fraction, 0.975)
                ),
                "interpretation_limit": (
                    "Model-dependent reference-domain measure, not a "
                    "thermodynamic phase volume or a matched prospective "
                    "ligand-effect estimate."
                ),
            }
        )
    return pd.DataFrame(rows)


def make_common_support_sensitivity(
    audits: dict[str, ModelAudit],
    samples: np.ndarray,
) -> pd.DataFrame:
    """Audit f_syn only where all three systems have local data support.

    This is the appropriate companion to the common componentwise-range
    reference domain. It prevents a large modeled positive fraction from being
    mistaken for a directly observed volume when one ligand system lacks
    nearby experiments.
    """

    x = ilr_transform(samples)
    support_by_system = {
        system: support_strength_at(audit, x)
        for system, audit in audits.items()
    }
    minimum_common_support = np.min(
        np.vstack([support_by_system[system] for system in SYSTEMS]),
        axis=0,
    )
    positive = {
        system: np.vstack([model.predict_proba(x)[:, 1] >= .5 for model in audit.fitted_models])
        for system, audit in audits.items()
    }
    rows = []
    for threshold in (0.00, 0.02, 0.05, 0.10, 0.20, 0.35):
        mask = minimum_common_support >= threshold
        retained = int(mask.sum())
        if retained == 0:
            continue
        for system, audit in audits.items():
            fractions = positive[system][:, mask].mean(axis=1)
            rows.append(
                {
                    "system": system,
                    "minimum_common_support_threshold": threshold,
                    "n_reference_compositions": retained,
                    "retained_reference_fraction": retained / len(samples),
                    "median_model_positive_fraction": float(
                        np.median(fractions)
                    ),
                    "q025_model_positive_fraction": float(
                        np.quantile(fractions, 0.025)
                    ),
                    "q975_model_positive_fraction": float(
                        np.quantile(fractions, 0.975)
                    ),
                    "definition": (
                        "Uniform-Dirichlet common componentwise domain, "
                        "restricted to compositions whose local support "
                        "strength is at least the stated threshold for all "
                        "three ligand systems."
                    ),
                }
            )
    return pd.DataFrame(rows)


def plot_encoding_key(axis) -> None:
    axis.axis("off")
    axis.text(
        0.00,
        0.92,
        "a  Exact encoding of a closed five-component formulation",
        transform=axis.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
    )
    axis.text(
        0.00,
        0.69,
        r"Outer tile: $(f_{\rm FA}, f_{\rm linker})$"
        "\n"
        r"Residual: $r=1-f_{\rm FA}-f_{\rm linker}$"
        "\n"
        r"Triangle: $(f_{\rm water},f_{\rm Hf},f_{\rm TEA})/r$",
        transform=axis.transAxes,
        fontsize=8.3,
        va="top",
    )
    triangle_center = np.asarray([0.78, 0.58])
    triangle = TERNARY_VERTICES * 0.25 + triangle_center
    axis.add_patch(
        Polygon(
            triangle,
            transform=axis.transAxes,
            closed=True,
            facecolor="#B7DED2",
            edgecolor="#30393D",
            linewidth=1.0,
        )
    )
    labels = ("H$_2$O", "Hf", "TEA")
    offsets = ((-0.04, -0.07), (0.04, -0.07), (0.0, 0.05))
    for vertex, label, offset in zip(triangle, labels, offsets):
        axis.text(
            vertex[0] + offset[0],
            vertex[1] + offset[1],
            label,
            transform=axis.transAxes,
            fontsize=8.5,
            ha="center",
            va="center",
            fontweight="bold",
        )
    axis.text(
        0.48,
        0.23,
        "colour = ensemble mean P(target)\n"
        "opacity / dashed outline = local support\n"
        "star = high between-model dispersion\n"
        "symbols = direct PXRD observations",
        transform=axis.transAxes,
        fontsize=7.3,
        va="top",
    )


def make_figure(
    audits: dict[str, ModelAudit], common_summary: pd.DataFrame
) -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.5,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure = plt.figure(figsize=(7.18, 4.35), constrained_layout=False)
    grid = figure.add_gridspec(
        2,
        3,
        height_ratios=[0.28, 1.0],
        width_ratios=[1.0, 1.12, 1.0],
        hspace=0.03,
        wspace=0.08,
    )
    key_axis = figure.add_subplot(grid[0, 0])
    plot_encoding_key(key_axis)

    breadth_axis = figure.add_subplot(grid[0, 1])
    x = np.arange(3)
    ordered = common_summary.set_index("system").loc[list(SYSTEMS)]
    center = ordered["median_model_positive_fraction"].to_numpy()
    low = ordered["q025_model_positive_fraction"].to_numpy()
    high = ordered["q975_model_positive_fraction"].to_numpy()
    breadth_axis.bar(
        x,
        center,
        color=[SYSTEM_COLORS[system] for system in SYSTEMS],
        width=0.62,
    )
    breadth_axis.errorbar(
        x,
        center,
        yerr=np.vstack([center - low, high - center]),
        fmt="none",
        ecolor="#252B2E",
        capsize=3,
        linewidth=1.0,
    )
    breadth_axis.set_xticks(x, SYSTEMS)
    breadth_axis.set_ylim(0, 1)
    breadth_axis.set_ylabel("Model-positive fraction")
    breadth_axis.set_title(
        "Common-composition reference domain",
        fontsize=9.5,
        fontweight="bold",
    )
    breadth_axis.grid(axis="y", color="#D9DDDF", linewidth=0.6)
    breadth_axis.spines[["top", "right"]].set_visible(False)

    legend_axis = figure.add_subplot(grid[0, 2])
    legend_axis.axis("off")
    gradient = np.linspace(0, 1, 256).reshape(1, -1)
    legend_axis.imshow(
        gradient,
        aspect="auto",
        cmap=PROBABILITY_CMAP,
        extent=(0.05, 0.95, 0.50, 0.66),
        transform=legend_axis.transAxes,
    )
    legend_axis.text(
        0.05,
        0.72,
        "Ensemble mean P(target)",
        transform=legend_axis.transAxes,
        fontsize=8.7,
        fontweight="bold",
    )
    legend_axis.text(0.05, 0.42, "0", transform=legend_axis.transAxes, fontsize=7)
    legend_axis.text(
        0.95,
        0.42,
        "1",
        transform=legend_axis.transAxes,
        fontsize=7,
        ha="right",
    )
    legend_axis.text(
        0.05,
        0.24,
        "NTB/BTB: filled = desired-product diffraction\n"
        "BBC: diamond = target phase; square = target lattice + second phase;\n"
        "cross = other crystalline; open circle = no target signature",
        transform=legend_axis.transAxes,
        fontsize=6.8,
        va="top",
    )

    for column, (system, letter) in enumerate(zip(SYSTEMS, ("b", "c", "d"))):
        axis = figure.add_subplot(grid[1, column])
        plot_atlas_panel(axis, audits[system], letter)

    figure.suptitle(
        "Five-component Hf–MOL synthesis atlas: two outer fractions × "
        "three-component residual triangles",
        fontsize=13.2,
        fontweight="bold",
    )
    figure.savefig(OUTPUT / "figure3_five_component_phase_atlas.png", dpi=420)
    figure.savefig(OUTPUT / "figure3_five_component_phase_atlas.pdf")
    plt.close(figure)


def make_compact_figure(
    audits: dict[str, ModelAudit], common_summary: pd.DataFrame
) -> None:
    """Main-text atlas with each ligand occupying one journal-column panel.

    The fourth quadrant is used for the acid/base evidence audit.  This avoids
    shrinking the three 12-cell atlases into a single horizontal strip and
    makes the interpretation limit visible in the main figure.
    """
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.2,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure = plt.figure(figsize=(7.18, 7.15), constrained_layout=False)
    grid = figure.add_gridspec(
        3,
        2,
        height_ratios=[0.11, 1.0, 1.0],
        width_ratios=[1.0, 1.0],
        hspace=0.31,
        wspace=0.16,
    )
    legend_axis = figure.add_subplot(grid[0, :])
    legend_axis.axis("off")
    gradient = np.linspace(0, 1, 256).reshape(1, -1)
    legend_axis.imshow(
        gradient,
        aspect="auto",
        cmap=PROBABILITY_CMAP,
        extent=(0.00, 0.18, 0.60, 0.84),
        transform=legend_axis.transAxes,
    )
    legend_axis.text(
        0.00,
        0.94,
        "model P(desired label)",
        transform=legend_axis.transAxes,
        fontsize=6.2,
        fontweight="bold",
        va="bottom",
    )
    legend_axis.text(
        0.00, 0.47, "0", transform=legend_axis.transAxes, fontsize=5.6, va="top"
    )
    legend_axis.text(
        0.18,
        0.47,
        "1",
        transform=legend_axis.transAxes,
        fontsize=5.6,
        ha="right",
        va="top",
    )
    legend_axis.text(
        0.21,
        0.82,
        "pale/dashed = weak local support;  star = high model dispersion",
        transform=legend_axis.transAxes,
        fontsize=5.7,
        va="center",
        color="#394145",
    )
    legend_axis.text(
        0.21,
        0.38,
        "NTB/BTB: filled circle MOL detected; open circle MOL not detected",
        transform=legend_axis.transAxes,
        fontsize=5.7,
        va="center",
        color="#394145",
    )
    legend_axis.text(
        0.64,
        0.82,
        "BBC: diamond target; square target + second phase",
        transform=legend_axis.transAxes,
        fontsize=5.7,
        va="center",
        color="#394145",
    )
    legend_axis.text(
        0.64,
        0.38,
        "cross other crystalline; open circle no target signature",
        transform=legend_axis.transAxes,
        fontsize=5.7,
        va="center",
        color="#394145",
    )

    ordered = common_summary.set_index("system").loc[list(SYSTEMS)]
    positions = ((1, 0), (1, 1), (2, 0))
    for (row, column), system, letter in zip(
        positions, SYSTEMS, ("a", "b", "c")
    ):
        axis = figure.add_subplot(grid[row, column])
        plot_atlas_panel(
            axis,
            audits[system],
            letter,
            compact=False,
            show_y_label=(column == 0),
        )
        center = float(
            ordered.loc[system, "median_model_positive_fraction"]
        )
        low = float(ordered.loc[system, "q025_model_positive_fraction"])
        high = float(ordered.loc[system, "q975_model_positive_fraction"])
        axis.text(
            0.985,
            0.985,
            f"common-domain +: {center:.2f}\n({low:.2f}-{high:.2f})",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=5.8,
            color="#4E565A",
            bbox={
                "facecolor": "white",
                "alpha": 0.82,
                "edgecolor": "none",
                "pad": 1.2,
            },
            zorder=20,
        )

    evidence_grid = grid[2, 1].subgridspec(
        2, 1, height_ratios=[0.90, 1.10], hspace=0.46
    )
    association_axis = figure.add_subplot(evidence_grid[0])
    ablation_axis = figure.add_subplot(evidence_grid[1])

    proxy_audit = pd.read_csv(
        ROOT
        / "reanalysis"
        / "outputs"
        / "reversibility_analysis"
        / "observed_proxy_audit.csv"
    )
    proxy_audit = proxy_audit.loc[
        proxy_audit["proxy"].eq("log_free_HCOOH_over_HCOO")
    ].set_index("system").loc[list(SYSTEMS)]
    x = np.arange(len(SYSTEMS), dtype=float)
    width = 0.34
    low_rate = proxy_audit[
        "weighted_positive_rate_lowest_20pct_proxy"
    ].to_numpy(dtype=float)
    high_rate = proxy_audit[
        "weighted_positive_rate_highest_20pct_proxy"
    ].to_numpy(dtype=float)
    association_axis.bar(
        x - width / 2,
        low_rate,
        width,
        color="#D7E5E2",
        edgecolor="#5A7774",
        linewidth=0.7,
        label="lowest acid-richness quintile",
    )
    association_axis.bar(
        x + width / 2,
        high_rate,
        width,
        color=[SYSTEM_COLORS[system] for system in SYSTEMS],
        edgecolor="#263238",
        linewidth=0.6,
        label="highest acid-richness quintile",
    )
    for index, (low_value, high_value) in enumerate(zip(low_rate, high_rate)):
        association_axis.text(
            index - width / 2,
            low_value + 0.035,
            f"{low_value:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.7,
        )
        association_axis.text(
            index + width / 2,
            high_value + 0.035,
            f"{high_value:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.7,
        )
    association_axis.set_ylim(0, 1.02)
    association_axis.set_xticks(x, SYSTEMS)
    association_axis.set_ylabel("Observed desired-label fraction", fontsize=7.0)
    association_axis.tick_params(labelsize=6.4)
    association_axis.spines[["top", "right"]].set_visible(False)
    association_axis.grid(axis="y", color="#E1E5E5", linewidth=0.5)
    association_axis.set_title(
        "d  Acid-richness association and representation audit",
        loc="left",
        fontsize=9.0,
        fontweight="bold",
        pad=2,
    )
    association_axis.legend(
        frameon=False,
        fontsize=5.4,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.18),
        handlelength=1.3,
        columnspacing=0.8,
    )

    ablation = pd.read_csv(
        ROOT
        / "reanalysis"
        / "outputs"
        / "reversibility_analysis"
        / "representation_ablation_summary.csv"
    )
    representation_order = (
        "water_hf_linker_only",
        "fa_tea_merged",
        "full_five_part",
    )
    representation_labels = (
        "H$_2$O/Hf/L only",
        "FA+TEA merged",
        "FA and TEA resolved",
    )
    for system in SYSTEMS:
        subset = (
            ablation.loc[ablation["system"].eq(system)]
            .set_index("representation")
            .loc[list(representation_order)]
        )
        y = subset["median_weighted_oof_roc_auc"].to_numpy(dtype=float)
        ablation_axis.plot(
            np.arange(3),
            y,
            marker="o",
            markersize=4.0,
            linewidth=1.35,
            color=SYSTEM_COLORS[system],
            label=system,
        )
    ablation_axis.set_xticks(
        np.arange(3), representation_labels, rotation=13, ha="right"
    )
    ablation_axis.set_ylim(0.35, 1.01)
    ablation_axis.set_ylabel("Nested grouped OOF ROC-AUC", fontsize=7.0)
    ablation_axis.tick_params(labelsize=6.2)
    ablation_axis.spines[["top", "right"]].set_visible(False)
    ablation_axis.grid(axis="y", color="#E1E5E5", linewidth=0.5)
    ablation_axis.legend(
        frameon=False,
        fontsize=6.0,
        ncol=3,
        loc="lower right",
        handlelength=1.4,
        columnspacing=0.8,
    )
    ablation_axis.text(
        0.01,
        1.03,
        "Resolving FA from TEA adds little for BBC/BTB; "
        "association is not proof of an exchange-rate requirement.",
        transform=ablation_axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=5.8,
        color="#4E565A",
    )
    figure.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.065,
        top=0.985,
        wspace=0.16,
        hspace=0.31,
    )
    figure.savefig(
        OUTPUT / "figure3_five_component_phase_atlas.png",
        dpi=500,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    figure.savefig(
        OUTPUT / "figure3_five_component_phase_atlas.pdf",
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(figure)


def make_clean_three_column_figure(
    audits: dict[str, ModelAudit],
    common_summary: pd.DataFrame,
) -> None:
    """Three large five-component atlases with compact provenance.

    The top ternary vertex is TEA because the stored barycentric coordinate
    order is (water, Hf, TEA). Only one top-vertex label is shown to avoid
    repeating the key twelve times.
    """
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9.2,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    # This atlas is ultimately placed at the full two-column JACS width.
    # A compact source canvas keeps text legible after placement.
    figure = plt.figure(figsize=(10.2, 5.15), constrained_layout=False)
    grid = figure.add_gridspec(
        2,
        3,
        height_ratios=[1.0, 0.14],
        width_ratios=[1.0, 1.0, 1.0],
        hspace=0.035,
        wspace=0.105,
    )

    history = {
        "NTB": "48 initial + 10 \N{MULTIPLICATION SIGN} 10 boundary points",
        "BTB": "48 initial + 10 \N{MULTIPLICATION SIGN} 10 boundary points",
        "BBC": "92 initial + 12 + 3 \N{MULTIPLICATION SIGN} 10 points",
    }
    axes = []
    for column, (system, letter) in enumerate(
        zip(SYSTEMS, ("a", "b", "c"))
    ):
        axis = figure.add_subplot(grid[0, column])
        axes.append(axis)
        plot_atlas_panel(
            axis,
            audits[system],
            letter,
            compact=False,
            show_y_label=False,
            clean_title=True,
            show_axis_labels=False,
            show_vertex_text=False,
            show_dispersion_star=False,
            triangle_scale=1.00,
            concentration_only=True,
            show_extrapolation_text=False,
        )
        axis.tick_params(axis="both", labelsize=9.2, pad=1.5)
        axis.set_title(
            f"{letter}  {system}",
            loc="left",
            y=1.105,
            pad=0,
            color=SYSTEM_COLORS[system],
            fontsize=13.4,
            fontweight="bold",
        )
        fraction_row = common_summary.loc[common_summary["system"].eq(system)].iloc[0]
        fraction = float(fraction_row["median_model_positive_fraction"])
        low = float(fraction_row["q025_model_positive_fraction"])
        high = float(fraction_row["q975_model_positive_fraction"])
        axis.text(
            0.02,
            1.035,
            history[system],
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.6,
            color="#4B565A",
            clip_on=False,
        )
        # Compact, directly readable representation of the modeled
        # synthesizable-space fraction in the common five-component domain.
        bar_x, bar_y, bar_w, bar_h = 0.72, 1.035, 0.25, 0.022
        axis.add_patch(
            plt.Rectangle(
                (bar_x, bar_y),
                bar_w,
                bar_h,
                transform=axis.transAxes,
                facecolor="#E7EAEB",
                edgecolor="#697478",
                linewidth=0.55,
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
                facecolor=SYSTEM_COLORS[system],
                edgecolor="none",
                clip_on=False,
                zorder=11,
            )
        )
        axis.text(
            bar_x + bar_w / 2,
            bar_y + bar_h + 0.006,
            f"$f_{{syn}}$ {100*fraction:.1f}%\n"
            f"[{100*low:.1f}, {100*high:.1f}]",
            transform=axis.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color="#2F383B",
            clip_on=False,
        )

    # Label all three vertices on the first triangle only.
    first_axis = axes[0]
    first_triangle = TERNARY_VERTICES * 0.95 + np.asarray([0.0, 2.0])
    vertex_labels = (
        ("H$_2$O", first_triangle[0], (-0.025, -0.025), "right", "top"),
        ("Hf", first_triangle[1], (0.0, -0.060), "center", "top"),
        ("TEA", first_triangle[2], (0.0, 0.048), "center", "bottom"),
    )
    for label, vertex, offset, horizontal, vertical in vertex_labels:
        first_axis.text(
            vertex[0] + offset[0],
            vertex[1] + offset[1],
            label,
            ha=horizontal,
            va=vertical,
            fontsize=8.7,
            fontweight="bold",
            color="#333C3F",
            zorder=12,
        )

    for axis in axes:
        axis.set_xlabel("Formic acid / M", fontsize=10.8, labelpad=4)
    axes[0].set_ylabel("Linker / mM", fontsize=10.8, labelpad=4)

    legend_axis = figure.add_subplot(grid[1, :])
    legend_axis.axis("off")
    probability_axis = legend_axis.inset_axes([0.01, 0.20, 0.15, 0.22])
    gradient = np.linspace(0, 1, 256).reshape(1, -1)
    probability_axis.imshow(gradient, aspect="auto", cmap=PROBABILITY_CMAP)
    probability_axis.set_xticks([0, 255], ["0", "1"], fontsize=8.2)
    probability_axis.set_yticks([])
    probability_axis.tick_params(length=0, pad=1)
    probability_axis.spines[:].set_visible(False)
    legend_axis.text(
        0.01,
        0.64,
        "ensemble outcome score",
        transform=legend_axis.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="bottom",
    )
    handles = [
        Line2D(
            [0], [0], marker="o", linestyle="none", markersize=5.6,
            markerfacecolor="#515B5F", markeredgecolor="#202629",
            label="MOL detected",
        ),
        Line2D(
            [0], [0], marker="o", linestyle="none", markersize=5.6,
            markerfacecolor="white", markeredgecolor="#202629",
            label="MOL not detected",
        ),
        Line2D(
            [0], [0], marker="D", linestyle="none", markersize=5.4,
            markerfacecolor="#173F5F", markeredgecolor="#173F5F",
            label="BBC target",
        ),
        Line2D(
            [0], [0], marker="s", linestyle="none", markersize=5.4,
            markerfacecolor="#DEA927", markeredgecolor="#6F5310",
            label="BBC mixed",
        ),
        Line2D(
            [0], [0], marker="x", linestyle="none", markersize=5.6,
            markerfacecolor="#4E8F84", markeredgecolor="#4E8F84",
            label="BBC other",
        ),
    ]
    legend_axis.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.48, 0.43),
        ncol=5,
        frameon=False,
        fontsize=8.2,
        handletextpad=0.4,
        columnspacing=1.25,
    )
    legend_axis.text(
        0.995,
        0.64,
        "pale / dashed: weak support",
        transform=legend_axis.transAxes,
        fontsize=8.1,
        color="#4B565A",
        va="center",
        ha="right",
    )
    legend_axis.text(
        0.995,
        0.055,
        "$f_{syn}$: modeled positive fraction of common 5D domain",
        transform=legend_axis.transAxes,
        fontsize=8.1,
        color="#4B565A",
        ha="right",
        va="center",
    )

    figure.subplots_adjust(
        left=0.045,
        right=0.995,
        bottom=0.025,
        top=0.865,
    )
    for extension in ("png", "pdf", "svg"):
        figure.savefig(
            OUTPUT / f"figure3_phase_atlas_clean.{extension}",
            dpi=420 if extension == "png" else None,
            bbox_inches="tight",
            pad_inches=0.02,
        )
    plt.close(figure)


def write_outputs(
    audits: dict[str, ModelAudit], common_summary: pd.DataFrame
) -> None:
    metric_rows = []
    parameter_rows = []
    oof_rows = []
    outer_bin_rows = []
    for system, audit in audits.items():
        metric_rows.append(audit.repeat_metrics)
        parameter_rows.append(audit.selected_parameters)
        table = audit.frame[
            [
                "sample_id",
                "formulation_group_id",
                "binary_target",
                "formulation_weight",
                *FRACTION_COLUMNS,
                *[f"fold_{i}" for i in range(OUTER_REPEATS)],
                *[f"heldout_score_{i}" for i in range(OUTER_REPEATS)],
            ]
        ].copy()
        table.insert(0, "system", system)
        table["mean_nested_grouped_oof_probability"] = (
            audit.mean_oof_probability
        )
        oof_rows.append(table)
        grouped = grouped_observations(audit)
        grouped.insert(0, "system", system)
        grouped["outer_bin_measured"] = True
        outer_bin_rows.append(grouped)
    metrics = pd.concat(metric_rows, ignore_index=True)
    parameters = pd.concat(parameter_rows, ignore_index=True)
    predictions = pd.concat(oof_rows, ignore_index=True)
    metrics.to_csv(OUTPUT / "nested_grouped_validation_repeats.csv", index=False)
    parameters.to_csv(OUTPUT / "nested_selected_hyperparameters.csv", index=False)
    predictions.to_csv(OUTPUT / "nested_grouped_oof_predictions.csv", index=False)
    pd.concat(outer_bin_rows, ignore_index=True).to_csv(
        OUTPUT / "measured_outer_bin_assignments.csv", index=False
    )
    common_summary.to_csv(
        OUTPUT / "common_composition_model_positive_fraction.csv", index=False
    )
    summary_rows = []
    for system, audit in audits.items():
        threshold, balanced = choose_threshold(
            audit.labels,
            audit.mean_oof_probability,
            audit.weights,
        )
        summary_rows.append(
            {
                "system": system,
                "rows": len(audit.frame),
                "formulation_groups": audit.frame[
                    "formulation_group_id"
                ].nunique(),
                "positive_rows": int(audit.labels.sum()),
                "mean_oof_weighted_roc_auc": weighted_auc(
                    audit.labels,
                    audit.mean_oof_probability,
                    audit.weights,
                ),
                "mean_oof_weighted_brier": float(
                    np.average(
                        (audit.mean_oof_probability - audit.labels) ** 2,
                        weights=audit.weights,
                    )
                ),
                "mean_oof_selected_threshold": threshold,
                "mean_oof_balanced_accuracy": balanced,
                "support_distance_95pct": audit.support_threshold,
                "interpretation_limit": (
                    "Nested formulation-grouped validation; campaign-specific "
                    "labels and experimental support differ across linkers."
                ),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT / "five_component_model_summary.csv", index=False)
    metadata = {
        "encoding": {
            "outer_x": OUTER_X,
            "outer_y": OUTER_Y,
            "residual_components": REMAINDER_COLUMNS,
            "formula": (
                "r=1-f_FA-f_linker; ternary=(f_water,f_Hf,f_TEA)/r"
            ),
            "degrees_of_freedom": 4,
            "reason": "five dispensed fractions close to one",
        },
        "model": {
            "features": FRACTION_COLUMNS,
            "representation": "isometric log-ratio",
            "classifier": (
                "RBF support-vector classifier; the plotted outcome score is the "
                "ensemble mean of the model probability outputs"
            ),
            "validation": (
                f"{OUTER_REPEATS} repeats of {OUTER_FOLDS}-fold outer "
                f"StratifiedGroupKFold; {INNER_FOLDS}-fold grouped "
                "hyperparameter selection"
            ),
            "hyperparameter_grid": [
                {"C": c_value, "gamma": gamma_value}
                for c_value, gamma_value in PARAMETER_GRID
            ],
        },
        "support": {
            "space": "standardized isometric log-ratio coordinates",
            "reference": "95th percentile leave-one-unique-composition NN distance",
            "display": "continuous opacity; extrapolation is pale, not blank",
        },
        "atlas_outer_bins": {
            "assignment": "nearest fixed fraction anchor",
            "populated_tile_background": (
                "ensemble outcome score averaged over distinct measured formic-acid/"
                "linker fraction pairs assigned to the tile"
            ),
            "empty_tile_background": "pale dashed extrapolation at the fixed anchor",
            "audit_table": "measured_outer_bin_assignments.csv",
        },
    }
    (OUTPUT / "atlas_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print()
    print(common_summary.to_string(index=False))


def main() -> None:
    audits = {system: model_audit(system) for system in SYSTEMS}
    common_samples = common_domain_samples(audits)
    common_summary = make_common_domain_summary(audits, common_samples)
    support_sensitivity = make_common_support_sensitivity(
        audits, common_samples
    )
    support_sensitivity.to_csv(
        OUTPUT / "common_support_phase_fraction_sensitivity.csv",
        index=False,
    )
    write_outputs(audits, common_summary)
    make_clean_three_column_figure(audits, common_summary)


if __name__ == "__main__":
    main()
