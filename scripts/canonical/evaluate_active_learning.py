"""Evaluate how quickly the active-learning studies stabilize a phase map.

Three quantities are reported separately:

1. Fixed-initial discrimination
   The complete initial design is the fixed evaluation domain.  Within each
   repeated grouped split, held-out initial formulations are never used for
   fitting, while active-learning points acquired up to a cycle are added to
   the training folds. ROC-AUC is the primary fixed-domain metric because
   boundary sampling can improve ranking without improving a fixed 0.5
   threshold. Balanced accuracy is retained in the audit table.

2. Retrospective phase-map convergence
   A cumulative-cycle model is compared with a final-data reference model on
   a fixed grid of anchor compositions. Agreement is the
   support-weighted balanced agreement of the positive and negative map
   regions. The final stage is 100% by definition, so this measures
   stabilization relative to the completed empirical map, not absolute
   accuracy or thermodynamic truth.

3. Direct phase-space coverage
   On the fixed final-supported atlas grid, coverage is the support-weighted
   fraction of grid points lying within one final-design resolution length of
   a formulation measured by the current cycle.  It is classifier-independent
   and is retained as a Supporting Information resolution diagnostic. It is
   not used to validate the modeled synthesizable fraction.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import make_five_component_phase_atlas as atlas


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs" / "active_learning"
OUTPUT.mkdir(parents=True, exist_ok=True)

SYSTEMS = ("NTB", "BTB", "BBC")
INITIAL_N = {"NTB": 48, "BTB": 48, "BBC": 92}
STAGES = {
    "NTB": [48 + 10 * i for i in range(11)],
    "BTB": [48 + 10 * i for i in range(11)],
    "BBC": [92, 104, 114, 124, 134],
}
STAGE_LABELS = {
    "NTB": ["I", *[f"R{i}" for i in range(1, 11)]],
    "BTB": ["I", *[f"R{i}" for i in range(1, 11)]],
    "BBC": ["I", "E", "C1", "C2", "C3"],
}
ACCURACY_REPEATS = 10
COMPLETENESS_BOOTSTRAPS = 40
SEED = 20260728


def group_weights(frame: pd.DataFrame) -> np.ndarray:
    counts = frame["formulation_group_id"].value_counts()
    return (
        1.0 / frame["formulation_group_id"].map(counts).to_numpy(dtype=float)
    )


def stratified_group_splits(
    frame: pd.DataFrame,
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    grouped = (
        frame.groupby("formulation_group_id", as_index=False)["binary_target"]
        .mean()
    )
    grouped["group_class"] = (grouped["binary_target"] >= 0.5).astype(int)
    minimum_class_groups = int(
        grouped["group_class"].value_counts().min()
    )
    actual_splits = min(n_splits, minimum_class_groups)
    if actual_splits < 2:
        raise RuntimeError(
            "At least two formulation groups per class are required"
        )
    splitter = StratifiedKFold(
        n_splits=actual_splits,
        shuffle=True,
        random_state=seed,
    )
    splits = []
    group_ids = grouped["formulation_group_id"].astype(str).to_numpy()
    group_classes = grouped["group_class"].to_numpy(dtype=int)
    frame_groups = frame["formulation_group_id"].astype(str).to_numpy()
    for train_group_index, test_group_index in splitter.split(
        group_ids, group_classes
    ):
        train_groups = set(group_ids[train_group_index])
        test_groups = set(group_ids[test_group_index])
        train = np.flatnonzero(
            np.fromiter(
                (group in train_groups for group in frame_groups),
                dtype=bool,
                count=len(frame_groups),
            )
        )
        test = np.flatnonzero(
            np.fromiter(
                (group in test_groups for group in frame_groups),
                dtype=bool,
                count=len(frame_groups),
            )
        )
        splits.append((train, test))
    return splits


def safe_select_parameters(
    frame: pd.DataFrame,
    seed: int,
) -> tuple[float, float, float]:
    x = atlas.ilr_transform(frame[atlas.FRACTION_COLUMNS])
    labels = frame["binary_target"].to_numpy(dtype=int)
    weights = group_weights(frame)
    splits = stratified_group_splits(frame, n_splits=3, seed=seed)
    rows = []
    for parameter_index, (c_value, gamma_value) in enumerate(
        atlas.PARAMETER_GRID
    ):
        probabilities = np.full(len(frame), np.nan, dtype=float)
        for fold, (train, test) in enumerate(splits):
            estimator = atlas.make_estimator(
                c_value,
                gamma_value,
                seed + 1000 * parameter_index + fold,
            )
            estimator.fit(
                x[train],
                labels[train],
                model__sample_weight=weights[train],
            )
            probabilities[test] = estimator.predict_proba(x[test])[:, 1]
        if np.isnan(probabilities).any():
            raise RuntimeError("Parameter selection left missing predictions")
        rows.append(
            {
                "C": c_value,
                "gamma": gamma_value,
                "auc": roc_auc_score(
                    labels, probabilities, sample_weight=weights
                ),
                "brier": np.average(
                    (probabilities - labels) ** 2, weights=weights
                ),
            }
        )
    result = pd.DataFrame(rows).sort_values(
        ["auc", "brier", "C", "gamma"],
        ascending=[False, True, True, True],
    )
    best = result.iloc[0]
    return float(best["C"]), float(best["gamma"]), float(best["auc"])


def atlas_grid() -> np.ndarray:
    blocks = []
    for linker_fraction in atlas.Y_ANCHORS:
        for formic_fraction in atlas.X_ANCHORS:
            blocks.append(
                atlas.composition_query(
                    float(formic_fraction),
                    float(linker_fraction),
                    atlas.TRIANGLE_POINTS,
                )
            )
    return np.vstack(blocks)


def final_support_weights(
    frame: pd.DataFrame, grid: np.ndarray
) -> tuple[np.ndarray, float, StandardScaler]:
    unique = frame[atlas.FRACTION_COLUMNS].drop_duplicates().to_numpy(dtype=float)
    x_unique = atlas.ilr_transform(unique)
    scaler = StandardScaler().fit(x_unique)
    x_unique_scaled = scaler.transform(x_unique)
    nearest_two = NearestNeighbors(n_neighbors=2).fit(x_unique_scaled)
    nn_distance = nearest_two.kneighbors(x_unique_scaled)[0][:, 1]
    threshold = float(np.quantile(nn_distance, 0.95))
    x_grid_scaled = scaler.transform(atlas.ilr_transform(grid))
    nearest_one = NearestNeighbors(n_neighbors=1).fit(x_unique_scaled)
    distance = nearest_one.kneighbors(x_grid_scaled)[0][:, 0]
    ratio = distance / max(threshold, 1e-9)
    support = np.exp(-(ratio**2.2))
    support = np.where(support >= 0.02, support, 0.0)
    return support, threshold, scaler


def direct_phase_space_coverage(
    frame: pd.DataFrame,
    grid: np.ndarray,
    support: np.ndarray,
    threshold: float,
    scaler: StandardScaler,
) -> float:
    """Support-weighted geometric coverage at the final design resolution."""

    unique = frame[atlas.FRACTION_COLUMNS].drop_duplicates().to_numpy(dtype=float)
    x_unique = scaler.transform(atlas.ilr_transform(unique))
    x_grid = scaler.transform(atlas.ilr_transform(grid))
    distance = (
        NearestNeighbors(n_neighbors=1)
        .fit(x_unique)
        .kneighbors(x_grid)[0][:, 0]
    )
    mask = support > 0
    return float(
        np.average(distance[mask] <= threshold, weights=support[mask])
    )


def weighted_map_agreement(
    reference: np.ndarray,
    candidate: np.ndarray,
    support: np.ndarray,
) -> float:
    reference_class = reference >= 0.5
    candidate_class = candidate >= 0.5
    mask = support > 0
    if np.unique(reference_class[mask]).size < 2:
        return float(
            np.average(
                reference_class[mask] == candidate_class[mask],
                weights=support[mask],
            )
        )
    return float(
        balanced_accuracy_score(
            reference_class[mask],
            candidate_class[mask],
            sample_weight=support[mask],
        )
    )


def boundary_probability_fidelity(
    reference: np.ndarray,
    candidate: np.ndarray,
    support: np.ndarray,
) -> float:
    mask = (support > 0) & (reference >= 0.20) & (reference <= 0.80)
    if not np.any(mask):
        return float("nan")
    difference = np.average(
        np.abs(reference[mask] - candidate[mask]),
        weights=support[mask],
    )
    return float(1.0 - difference)


def fit_fixed_model(
    frame: pd.DataFrame,
    c_value: float,
    gamma_value: float,
    seed: int,
):
    estimator = atlas.make_estimator(c_value, gamma_value, seed)
    x = atlas.ilr_transform(frame[atlas.FRACTION_COLUMNS])
    y = frame["binary_target"].to_numpy(dtype=int)
    estimator.fit(x, y, model__sample_weight=group_weights(frame))
    return estimator


def stratified_group_bootstrap(
    frame: pd.DataFrame, rng: np.random.Generator
) -> tuple[pd.DataFrame, np.ndarray]:
    grouped = (
        frame.groupby("formulation_group_id", as_index=False)["binary_target"]
        .mean()
    )
    grouped["group_class"] = (grouped["binary_target"] >= 0.5).astype(int)
    by_id = frame.groupby("formulation_group_id", sort=False).indices
    selected_rows, selected_weights = [], []
    for class_value in (0, 1):
        choices = grouped.loc[
            grouped["group_class"].eq(class_value), "formulation_group_id"
        ].to_numpy()
        if len(choices) == 0:
            raise RuntimeError("Bootstrap class has no formulation groups")
        sampled = rng.choice(choices, size=len(choices), replace=True)
        for group_id in sampled:
            indices = by_id[group_id]
            selected_rows.extend(indices)
            selected_weights.extend([1.0 / len(indices)] * len(indices))
    # Repeated groups must remain in the bootstrap with their draw multiplicity.
    return frame.iloc[selected_rows].reset_index(drop=True), np.array(selected_weights)


def choose_reference_parameters(
    frame: pd.DataFrame, system_index: int
) -> tuple[float, float, float]:
    return safe_select_parameters(
        frame,
        SEED + 1000 * system_index,
    )


def fixed_initial_accuracy(
    frame: pd.DataFrame, system: str, system_index: int
) -> pd.DataFrame:
    initial_n = INITIAL_N[system]
    initial = frame.iloc[:initial_n].copy()
    x_initial = atlas.ilr_transform(initial[atlas.FRACTION_COLUMNS])
    y_initial = initial["binary_target"].to_numpy(dtype=int)
    groups_initial = initial["formulation_group_id"].astype(str).to_numpy()
    weights_initial = group_weights(initial)
    records = []

    for repeat in range(ACCURACY_REPEATS):
        splits = stratified_group_splits(
            initial,
            n_splits=5,
            seed=SEED + 10_000 * system_index + repeat,
        )
        for stage_index, cumulative_n in enumerate(STAGES[system]):
            probabilities = np.full(initial_n, np.nan, dtype=float)
            for fold, (_, test) in enumerate(splits):
                heldout_groups = set(groups_initial[test])
                cumulative = frame.iloc[:cumulative_n].copy()
                training = cumulative.loc[
                    ~cumulative["formulation_group_id"]
                    .astype(str)
                    .isin(heldout_groups)
                ].copy()
                x_train = atlas.ilr_transform(training[atlas.FRACTION_COLUMNS])
                y_train = training["binary_target"].to_numpy(dtype=int)
                weights_train = group_weights(training)
                c_value, gamma_value, _ = safe_select_parameters(
                    training,
                    SEED
                    + 1_000_000 * system_index
                    + 10_000 * repeat
                    + 100 * stage_index
                    + fold,
                )
                estimator = atlas.make_estimator(
                    c_value,
                    gamma_value,
                    SEED
                    + 2_000_000 * system_index
                    + 10_000 * repeat
                    + 100 * stage_index
                    + fold,
                )
                estimator.fit(
                    x_train,
                    y_train,
                    model__sample_weight=weights_train,
                )
                probabilities[test] = estimator.predict_proba(
                    x_initial[test]
                )[:, 1]
            if np.isnan(probabilities).any():
                raise RuntimeError("Initial-design cross-fit left missing scores")
            records.append(
                {
                    "system": system,
                    "stage_index": stage_index,
                    "stage": STAGE_LABELS[system][stage_index],
                    "cumulative_experiments": cumulative_n,
                    "repeat": repeat,
                    "initial_balanced_accuracy": balanced_accuracy_score(
                        y_initial,
                        probabilities >= 0.5,
                        sample_weight=weights_initial,
                    ),
                    "initial_roc_auc": roc_auc_score(
                        y_initial,
                        probabilities,
                        sample_weight=weights_initial,
                    ),
                }
            )
    return pd.DataFrame(records)


def map_completeness(
    frame: pd.DataFrame, system: str, system_index: int
) -> tuple[pd.DataFrame, dict[str, float]]:
    grid = atlas_grid()
    support, support_threshold, support_scaler = final_support_weights(
        frame, grid
    )
    c_value, gamma_value, inner_auc = choose_reference_parameters(
        frame, system_index
    )
    final_model = fit_fixed_model(
        frame,
        c_value,
        gamma_value,
        SEED + 3_000_000 + system_index,
    )
    x_grid = atlas.ilr_transform(grid)
    final_probability = final_model.predict_proba(x_grid)[:, 1]
    rng = np.random.default_rng(SEED + 4_000_000 + system_index)
    records = []

    for stage_index, cumulative_n in enumerate(STAGES[system]):
        cumulative = frame.iloc[:cumulative_n].copy()
        direct_coverage = direct_phase_space_coverage(
            cumulative,
            grid,
            support,
            support_threshold,
            support_scaler,
        )
        model = fit_fixed_model(
            cumulative,
            c_value,
            gamma_value,
            # Keep the probability-calibration seed fixed.  In particular,
            # the final cumulative fit must be identical to the final-data
            # reference fit; otherwise SVC's randomized Platt calibration can
            # make the nominal final recovery fall below 1.0 even though the
            # training data and hyperparameters are identical.
            SEED + 3_000_000 + system_index,
        )
        probability = model.predict_proba(x_grid)[:, 1]
        records.append(
            {
                "system": system,
                "stage_index": stage_index,
                "stage": STAGE_LABELS[system][stage_index],
                "cumulative_experiments": cumulative_n,
                "bootstrap": -1,
                "direct_phase_space_coverage": direct_coverage,
                "map_completeness": weighted_map_agreement(
                    final_probability, probability, support
                ),
                "boundary_probability_fidelity": boundary_probability_fidelity(
                    final_probability, probability, support
                ),
            }
        )
        for bootstrap in range(COMPLETENESS_BOOTSTRAPS):
            boot, boot_weights = stratified_group_bootstrap(cumulative, rng)
            bootstrap_coverage = direct_phase_space_coverage(
                boot,
                grid,
                support,
                support_threshold,
                support_scaler,
            )
            estimator = atlas.make_estimator(
                c_value,
                gamma_value,
                SEED
                + 6_000_000
                + 10_000 * system_index
                + 100 * stage_index
                + bootstrap,
            )
            estimator.fit(
                atlas.ilr_transform(boot[atlas.FRACTION_COLUMNS]),
                boot["binary_target"].to_numpy(dtype=int),
                model__sample_weight=boot_weights,
            )
            boot_probability = estimator.predict_proba(x_grid)[:, 1]
            records.append(
                {
                    "system": system,
                    "stage_index": stage_index,
                    "stage": STAGE_LABELS[system][stage_index],
                    "cumulative_experiments": cumulative_n,
                    "bootstrap": bootstrap,
                    "direct_phase_space_coverage": bootstrap_coverage,
                    "map_completeness": weighted_map_agreement(
                        final_probability, boot_probability, support
                    ),
                    "boundary_probability_fidelity": (
                        boundary_probability_fidelity(
                            final_probability,
                            boot_probability,
                            support,
                        )
                    ),
                }
            )

    metadata = {
        "C": c_value,
        "gamma": gamma_value,
        "reference_inner_auc": inner_auc,
        "support_threshold": support_threshold,
        "atlas_grid_points": int(len(grid)),
        "support_weight_sum": float(support.sum()),
        "final_reference_positive_fraction": float(
            np.average(final_probability >= 0.5, weights=support)
        ),
    }
    return pd.DataFrame(records), metadata


def summarize(
    accuracy: pd.DataFrame, completeness: pd.DataFrame
) -> pd.DataFrame:
    accuracy_summary = (
        accuracy.groupby(
            ["system", "stage_index", "stage", "cumulative_experiments"],
            as_index=False,
        )
        .agg(
            initial_balanced_accuracy_mean=("initial_balanced_accuracy", "mean"),
            initial_balanced_accuracy_q05=(
                "initial_balanced_accuracy",
                lambda values: np.quantile(values, 0.05),
            ),
            initial_balanced_accuracy_q95=(
                "initial_balanced_accuracy",
                lambda values: np.quantile(values, 0.95),
            ),
            initial_roc_auc_mean=("initial_roc_auc", "mean"),
            initial_roc_auc_q05=(
                "initial_roc_auc",
                lambda values: np.quantile(values, 0.05),
            ),
            initial_roc_auc_q95=(
                "initial_roc_auc",
                lambda values: np.quantile(values, 0.95),
            ),
        )
    )
    point = completeness.loc[completeness["bootstrap"].eq(-1)].copy()
    boot = completeness.loc[completeness["bootstrap"].ge(0)]
    boot_summary = (
        boot.groupby(
            ["system", "stage_index", "stage", "cumulative_experiments"],
            as_index=False,
        )
        .agg(
            map_completeness_q05=(
                "map_completeness",
                lambda values: np.quantile(values, 0.05),
            ),
            map_completeness_q95=(
                "map_completeness",
                lambda values: np.quantile(values, 0.95),
            ),
            boundary_fidelity_q05=(
                "boundary_probability_fidelity",
                lambda values: np.quantile(values, 0.05),
            ),
            boundary_fidelity_q95=(
                "boundary_probability_fidelity",
                lambda values: np.quantile(values, 0.95),
            ),
            direct_coverage_q05=(
                "direct_phase_space_coverage",
                lambda values: np.quantile(values, 0.05),
            ),
            direct_coverage_q95=(
                "direct_phase_space_coverage",
                lambda values: np.quantile(values, 0.95),
            ),
        )
    )
    point = point.rename(
        columns={
            "map_completeness": "map_completeness_point",
            "boundary_probability_fidelity": "boundary_fidelity_point",
            "direct_phase_space_coverage": "direct_coverage_point",
        }
    ).drop(columns=["bootstrap"])
    return (
        accuracy_summary.merge(
            point,
            on=["system", "stage_index", "stage", "cumulative_experiments"],
        )
        .merge(
            boot_summary,
            on=["system", "stage_index", "stage", "cumulative_experiments"],
        )
        .sort_values(["system", "stage_index"])
    )


def run_system(pair):
    system_index, system = pair
    frame = atlas.load_system(system).reset_index(drop=True)
    if len(frame) != STAGES[system][-1]:
        raise RuntimeError(f"{system}: unexpected number of records")
    accuracy = fixed_initial_accuracy(frame, system, system_index)
    print(f"{system}: fixed-initial splits complete", flush=True)
    completeness, info = map_completeness(frame, system, system_index)
    print(f"{system}: bootstrap complete", flush=True)
    return system, accuracy, completeness, info


def main() -> None:
    accuracy_tables = []
    completeness_tables = []
    metadata: dict[str, object] = {
        "accuracy_repeats": ACCURACY_REPEATS,
        "completeness_bootstraps": COMPLETENESS_BOOTSTRAPS,
        "accuracy_definition": (
            "Repeated formulation-grouped cross-fitted ROC-AUC on the "
            "complete initial design. All rows sharing a held-out initial "
            "formulation group are excluded from cumulative-cycle training. "
            "Balanced accuracy is retained as a threshold-dependent audit."
        ),
        "completeness_definition": (
            "Support-weighted fraction of the final-supported atlas grid lying "
            "within one final-design 95th-percentile nearest-neighbor distance "
            "of a formulation measured by the current cycle. This direct "
            "phase-space coverage is classifier-independent."
        ),
        "retrospective_map_convergence_definition": (
            "Support-weighted balanced agreement between the cumulative-cycle "
            "classification and the final-data reference classification on "
            "the fixed anchor grid. Final is 100% by definition; this "
            "measures convergence to the completed empirical map rather than "
            "absolute accuracy."
        ),
        "interpretation_limit": (
            "Retrospective empirical-map recovery; not thermodynamic truth and "
            "not a bitwise replay of the historical acquisition classifiers."
        ),
        "systems": {},
    }
    with ProcessPoolExecutor(max_workers=3) as workers:
        for system, accuracy, completeness, info in workers.map(run_system, enumerate(SYSTEMS)):
            accuracy_tables.append(accuracy)
            completeness_tables.append(completeness)
            metadata["systems"][system] = info

    accuracy_all = pd.concat(accuracy_tables, ignore_index=True)
    completeness_all = pd.concat(completeness_tables, ignore_index=True)
    summary = summarize(accuracy_all, completeness_all)
    accuracy_all.to_csv(OUTPUT / "initial_design_crossfit_scores.csv", index=False)
    completeness_all.to_csv(OUTPUT / "map_completeness_bootstraps.csv", index=False)
    summary.to_csv(OUTPUT / "active_learning_map_recovery_summary.csv", index=False)
    (OUTPUT / "active_learning_map_recovery_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print(OUTPUT.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
