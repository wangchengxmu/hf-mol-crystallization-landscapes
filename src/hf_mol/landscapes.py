from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.linalg import helmert
from scipy.spatial import ConvexHull
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


FRACTION_COLUMNS = [
    "water_fraction",
    "hf_fraction",
    "linker_fraction",
    "formic_acid_fraction",
    "tea_fraction",
]

MODEL_PARAMETERS = {
    "NTB": {"C": 1.0, "gamma": 0.3},
    "BTB": {"C": 10.0, "gamma": 0.1},
}

DIRECT_AXES = {
    "NTB": ("formic_acid_fraction", "hf_fraction"),
    "BTB": ("linker_fraction", "formic_acid_fraction"),
}


@dataclass(frozen=True)
class ValidationResult:
    probabilities: np.ndarray
    threshold: float
    balanced_accuracy: float
    roc_auc: float


def labels_from_formulations(frame: pd.DataFrame) -> np.ndarray:
    return frame["pxrd_outcome"].eq("product_diffraction_detected").to_numpy(int)


def ilr_transform(composition: pd.DataFrame | np.ndarray) -> np.ndarray:
    values = np.asarray(composition, dtype=float)
    values = np.clip(values, 1e-9, None)
    values /= values.sum(axis=1, keepdims=True)
    basis = helmert(values.shape[1], full=False)
    return np.log(values) @ basis.T


def rbf_estimator(system: str, seed: int = 20260716) -> Pipeline:
    parameters = MODEL_PARAMETERS[system]
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                SVC(
                    kernel="rbf",
                    C=parameters["C"],
                    gamma=parameters["gamma"],
                    class_weight="balanced",
                    probability=True,
                    random_state=seed,
                ),
            ),
        ]
    )


def group_weights(groups: np.ndarray) -> np.ndarray:
    counts = pd.Series(groups).value_counts()
    return pd.Series(groups).map(1.0 / counts).to_numpy(float)


def formulation_groups(frame: pd.DataFrame) -> np.ndarray:
    keys = (
        frame[FRACTION_COLUMNS]
        .round(9)
        .astype(str)
        .agg("|".join, axis=1)
    )
    return pd.factorize(keys, sort=True)[0]


def choose_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float]:
    unique = np.unique(probabilities)
    if len(unique) == 1:
        candidates = unique
    else:
        candidates = (unique[:-1] + unique[1:]) / 2.0
    scores = np.asarray(
        [
            balanced_accuracy_score(
                labels,
                probabilities >= threshold,
                sample_weight=weights,
            )
            for threshold in candidates
        ]
    )
    best = float(scores.max())
    tied = candidates[np.isclose(scores, best)]
    threshold = float(tied[np.argmin(np.abs(tied - 0.5))])
    return threshold, best


def repeated_grouped_validation(
    frame: pd.DataFrame,
    system: str,
    transform: Callable[[pd.DataFrame], np.ndarray],
    repeats: int = 5,
    folds: int = 5,
    split_seed: int = 20260721,
) -> ValidationResult:
    labels = labels_from_formulations(frame)
    groups = formulation_groups(frame)
    weights = group_weights(groups)
    probabilities = np.zeros(len(frame), dtype=float)
    counts = np.zeros(len(frame), dtype=int)
    estimator = rbf_estimator(system)

    for repeat in range(repeats):
        splitter = StratifiedGroupKFold(
            n_splits=folds,
            shuffle=True,
            random_state=split_seed + repeat,
        )
        for train, test in splitter.split(frame, labels, groups):
            fitted = clone(estimator)
            fitted.fit(transform(frame.iloc[train]), labels[train])
            probabilities[test] += fitted.predict_proba(
                transform(frame.iloc[test])
            )[:, 1]
            counts[test] += 1

    if np.any(counts != repeats):
        raise RuntimeError("Grouped validation did not cover each row equally")
    probabilities /= counts
    threshold, balanced_accuracy = choose_threshold(
        labels,
        probabilities,
        weights,
    )
    return ValidationResult(
        probabilities=probabilities,
        threshold=threshold,
        balanced_accuracy=balanced_accuracy,
        roc_auc=float(
            roc_auc_score(labels, probabilities, sample_weight=weights)
        ),
    )


def bootstrap_validation(
    frame: pd.DataFrame,
    validation: ValidationResult,
    seed: int,
    iterations: int = 2_500,
) -> dict[str, dict[str, float]]:
    labels = labels_from_formulations(frame)
    groups = formulation_groups(frame)
    unique_groups = np.unique(groups)
    group_rows = {
        group: np.flatnonzero(groups == group) for group in unique_groups
    }
    predictions = validation.probabilities >= validation.threshold
    rng = np.random.default_rng(seed)
    distributions = {"balanced_accuracy": [], "roc_auc": []}

    for _ in range(iterations):
        sampled = rng.choice(
            unique_groups,
            size=len(unique_groups),
            replace=True,
        )
        multiplicity = pd.Series(sampled).value_counts()
        weights = np.zeros(len(frame), dtype=float)
        for group, count in multiplicity.items():
            indices = group_rows[int(group)]
            weights[indices] = float(count) / len(indices)
        if weights[labels == 0].sum() == 0 or weights[labels == 1].sum() == 0:
            continue
        distributions["balanced_accuracy"].append(
            balanced_accuracy_score(
                labels,
                predictions,
                sample_weight=weights,
            )
        )
        distributions["roc_auc"].append(
            roc_auc_score(
                labels,
                validation.probabilities,
                sample_weight=weights,
            )
        )

    estimates = {
        "balanced_accuracy": validation.balanced_accuracy,
        "roc_auc": validation.roc_auc,
    }
    report: dict[str, dict[str, float]] = {}
    for metric, values in distributions.items():
        array = np.asarray(values, dtype=float)
        low, high = np.quantile(array, [0.025, 0.975])
        report[metric] = {
            "estimate": float(estimates[metric]),
            "bootstrap_sd": float(np.std(array, ddof=1)),
            "bootstrap_95_low": float(low),
            "bootstrap_95_high": float(high),
        }
    return report


def direct_transform(system: str) -> Callable[[pd.DataFrame], np.ndarray]:
    x_name, y_name = DIRECT_AXES[system]
    return lambda frame: frame[[x_name, y_name]].to_numpy(float)


def full_composition_transform(frame: pd.DataFrame) -> np.ndarray:
    return ilr_transform(frame[FRACTION_COLUMNS])


def fitted_direct_field(
    frame: pd.DataFrame,
    system: str,
    resolution: int = 241,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_name, y_name = DIRECT_AXES[system]
    transform = direct_transform(system)
    estimator = rbf_estimator(system)
    estimator.fit(transform(frame), labels_from_formulations(frame))

    x_values = np.linspace(frame[x_name].min(), frame[x_name].max(), resolution)
    y_values = np.linspace(frame[y_name].min(), frame[y_name].max(), resolution)
    xx, yy = np.meshgrid(x_values, y_values)
    query = np.column_stack([xx.ravel(), yy.ravel()])

    observed = frame[[x_name, y_name]].drop_duplicates().to_numpy(float)
    hull = ConvexHull(observed)
    hull_equations = hull.equations
    supported = np.all(
        query @ hull_equations[:, :-1].T + hull_equations[:, -1] <= 1e-12,
        axis=1,
    )
    probability = estimator.predict_proba(query)[:, 1]
    probability[~supported] = np.nan
    return xx, yy, probability.reshape(xx.shape)


def component_response(
    frame: pd.DataFrame,
    system: str,
    step: float = 0.15,
) -> pd.DataFrame:
    estimator = rbf_estimator(system)
    labels = labels_from_formulations(frame)
    base = frame[FRACTION_COLUMNS].to_numpy(float)
    estimator.fit(ilr_transform(base), labels)

    rows = []
    for component_index, component in enumerate(FRACTION_COLUMNS):
        plus = base.copy()
        minus = base.copy()
        plus[:, component_index] *= np.exp(step)
        minus[:, component_index] *= np.exp(-step)
        plus /= plus.sum(axis=1, keepdims=True)
        minus /= minus.sum(axis=1, keepdims=True)
        response = (
            estimator.predict_proba(ilr_transform(plus))[:, 1]
            - estimator.predict_proba(ilr_transform(minus))[:, 1]
        ) / (2.0 * step)
        rows.append(
            {
                "component": component,
                "mean_signed_response": float(np.mean(response)),
                "mean_absolute_response": float(np.mean(np.abs(response))),
            }
        )

    result = pd.DataFrame(rows)
    result["normalized_absolute_response"] = (
        result["mean_absolute_response"]
        / result["mean_absolute_response"].sum()
    )
    return result


def marginal_grid(
    frame: pd.DataFrame,
    system: str,
    resolution: int = 141,
    nuisance_clusters: int = 24,
) -> dict[str, np.ndarray | list[str] | float]:
    x_name, y_name = DIRECT_AXES[system]
    composition = frame[FRACTION_COLUMNS].drop_duplicates().reset_index(drop=True)
    nuisance = [
        component
        for component in FRACTION_COLUMNS
        if component not in {x_name, y_name}
    ]

    ratios = composition[nuisance].to_numpy(float)
    ratios /= ratios.sum(axis=1, keepdims=True)
    clr = np.log(np.clip(ratios, 1e-9, None))
    clr -= clr.mean(axis=1, keepdims=True)
    clusters = min(nuisance_clusters, len(ratios))
    fitted_clusters = KMeans(
        n_clusters=clusters,
        random_state=20260714,
        n_init=20,
    ).fit(clr)
    centers = np.exp(fitted_clusters.cluster_centers_)
    centers /= centers.sum(axis=1, keepdims=True)
    weights = np.bincount(
        fitted_clusters.labels_,
        minlength=clusters,
    ).astype(float)
    weights /= weights.sum()

    x_values = np.linspace(composition[x_name].min(), composition[x_name].max(), resolution)
    y_values = np.linspace(composition[y_name].min(), composition[y_name].max(), resolution)
    xx, yy = np.meshgrid(x_values, y_values)
    query = np.column_stack([xx.ravel(), yy.ravel()])
    observed_2d = composition[[x_name, y_name]].to_numpy(float)
    hull = ConvexHull(observed_2d)
    inside_hull = np.all(
        query @ hull.equations[:, :-1].T + hull.equations[:, -1] <= 1e-12,
        axis=1,
    ).reshape(xx.shape)
    base_valid = (xx + yy < 1.0 - 3e-9) & inside_hull

    valid_flat = np.flatnonzero(base_valid.ravel())
    x_flat = xx.ravel()[valid_flat]
    y_flat = yy.ravel()[valid_flat]
    remaining = 1.0 - x_flat - y_flat
    n_grid = len(valid_flat)
    recipes = np.zeros((n_grid * clusters, len(FRACTION_COLUMNS)), dtype=float)
    recipes[:, FRACTION_COLUMNS.index(x_name)] = np.repeat(x_flat, clusters)
    recipes[:, FRACTION_COLUMNS.index(y_name)] = np.repeat(y_flat, clusters)
    for nuisance_index, component in enumerate(nuisance):
        recipes[:, FRACTION_COLUMNS.index(component)] = (
            np.repeat(remaining, clusters)
            * np.tile(centers[:, nuisance_index], n_grid)
        )

    observed_ilr = ilr_transform(composition)
    scaler = StandardScaler().fit(observed_ilr)
    observed_scaled = scaler.transform(observed_ilr)
    observed_neighbors = NearestNeighbors(n_neighbors=2).fit(observed_scaled)
    second_neighbor = observed_neighbors.kneighbors(observed_scaled)[0][:, 1]
    support_cutoff = float(np.quantile(second_neighbor, 0.95))
    recipe_scaled = scaler.transform(ilr_transform(recipes))
    recipe_distance = (
        NearestNeighbors(n_neighbors=1)
        .fit(observed_scaled)
        .kneighbors(recipe_scaled)[0][:, 0]
    )
    recipe_supported = recipe_distance.reshape(n_grid, clusters) <= support_cutoff
    support_fraction_valid = recipe_supported @ weights
    support_fraction = np.zeros(xx.size, dtype=float)
    support_fraction[valid_flat] = support_fraction_valid
    support_fraction = support_fraction.reshape(xx.shape)
    displayed = base_valid & (support_fraction >= 0.20)
    return {
        "xx": xx,
        "yy": yy,
        "valid_flat": valid_flat,
        "recipes": recipes,
        "recipe_supported": recipe_supported,
        "weights": weights,
        "displayed": displayed,
        "support_fraction": support_fraction,
        "support_cutoff": support_cutoff,
        "nuisance_components": nuisance,
    }


def marginal_mean(
    values: np.ndarray,
    grid: dict[str, np.ndarray | list[str] | float],
) -> np.ndarray:
    recipe_supported = np.asarray(grid["recipe_supported"], dtype=bool)
    weights = np.asarray(grid["weights"], dtype=float)
    n_grid, n_centers = recipe_supported.shape
    matrix = np.asarray(values, dtype=float).reshape(n_grid, n_centers)
    allowed_weights = recipe_supported * weights[None, :]
    denominator = allowed_weights.sum(axis=1)
    means = np.divide(
        (matrix * allowed_weights).sum(axis=1),
        denominator,
        out=np.full(n_grid, np.nan),
        where=denominator > 0,
    )
    xx = np.asarray(grid["xx"])
    result = np.full(xx.size, np.nan)
    result[np.asarray(grid["valid_flat"], dtype=int)] = means
    return result.reshape(xx.shape)


def optimized_descriptor_gate(
    labels: np.ndarray,
    values: np.ndarray,
    groups: np.ndarray,
) -> dict[str, float]:
    weights = group_weights(groups)
    log_values = np.log10(np.clip(np.asarray(values, dtype=float), 1e-30, None))
    thresholds = np.linspace(
        log_values.min() - 0.02,
        log_values.max() + 0.02,
        20_001,
    )
    scores = np.asarray(
        [
            balanced_accuracy_score(
                labels,
                log_values >= threshold,
                sample_weight=weights,
            )
            for threshold in thresholds
        ]
    )
    best_index = int(np.argmax(scores))
    threshold = float(10 ** thresholds[best_index])
    return {
        "threshold": threshold,
        "balanced_accuracy": float(scores[best_index]),
        "roc_auc": float(
            roc_auc_score(labels, log_values, sample_weight=weights)
        ),
    }
