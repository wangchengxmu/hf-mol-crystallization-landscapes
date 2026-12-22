from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def compare_csv(
    observed_path: Path,
    expected_path: Path,
    keys: list[str],
    *,
    atol: float = 1.0e-9,
) -> None:
    observed = pd.read_csv(observed_path).sort_values(keys).reset_index(drop=True)
    expected = pd.read_csv(expected_path).sort_values(keys).reset_index(drop=True)
    if list(observed.columns) != list(expected.columns):
        raise AssertionError(
            f"Column mismatch for {observed_path.name}: "
            f"{list(observed.columns)} != {list(expected.columns)}"
        )
    if len(observed) != len(expected):
        raise AssertionError(f"Row-count mismatch for {observed_path.name}")
    for column in expected.columns:
        if pd.api.types.is_numeric_dtype(expected[column]):
            if not np.allclose(
                observed[column].to_numpy(float),
                expected[column].to_numpy(float),
                rtol=1.0e-9,
                atol=atol,
                equal_nan=True,
            ):
                raise AssertionError(
                    f"Numeric mismatch in {observed_path.name}:{column}"
                )
        else:
            left = observed[column].fillna("").astype(str)
            right = expected[column].fillna("").astype(str)
            if not left.equals(right):
                raise AssertionError(
                    f"Text mismatch in {observed_path.name}:{column}"
                )


def compare_exchange() -> None:
    observed = json.loads(
        (ROOT / "outputs" / "exchange" / "exchange_fit_parameters.json").read_text(
            encoding="utf-8"
        )
    )
    expected = json.loads(
        (ROOT / "data" / "reference" / "exchange_fit_parameters.json").read_text(
            encoding="utf-8"
        )
    )
    for fit_key in ("NTB", "BTB", "BTC", "BBC_low", "BBC_all"):
        for key in (
            "accessible_fraction",
            "accessible_fraction_standard_error",
            "site_exchange_coefficient",
            "site_exchange_coefficient_standard_error",
            "residual_sum_squares",
            "r_squared",
            "site_ratio_rmse",
            "loo_q_squared",
        ):
            if not np.isclose(
                float(observed["fits"][fit_key][key]),
                float(expected["fits"][fit_key][key]),
                # curve_fit termination can vary slightly across SciPy builds.
                # This remains far tighter than the precision reported publicly.
                rtol=5.0e-8,
                atol=1.0e-9,
            ):
                raise AssertionError(f"Exchange mismatch for {fit_key}:{key}")


def main() -> None:
    compare_exchange()
    compare_csv(
        ROOT / "outputs" / "figure3_atlas" / "five_component_model_summary.csv",
        ROOT / "tests" / "map_reference_pinned.csv",
        ["system"],
        atol=1e-8,
    )
    compare_csv(
        ROOT
        / "outputs"
        / "figure3_atlas"
        / "common_composition_model_positive_fraction.csv",
        ROOT
        / "data"
        / "reference"
        / "common_composition_model_positive_fraction.csv",
        ["system"],
    )
    compare_csv(
        ROOT / "outputs" / "active_learning" / "active_learning_map_recovery_summary.csv",
        ROOT / "data" / "reference" / "active_learning_map_recovery_summary.csv",
        ["system", "stage_index"],
        atol=1.0e-8,
    )
    compare_csv(
        ROOT / "outputs" / "aimnet2" / "torsion_profile_summary.csv",
        ROOT / "data" / "reference" / "torsion_profile_summary.csv",
        ["system", "torsion_class"],
        atol=1.0e-10,
    )
    compare_csv(
        ROOT / "outputs" / "linkage" / "activity_coordinate_domain_summary.csv",
        ROOT / "data" / "reference" / "activity_coordinate_domain_summary.csv",
        ["system", "scenario"],
        atol=1.0e-9,
    )
    compare_csv(ROOT / "outputs/figure3_atlas/common_support_phase_fraction_sensitivity.csv",
                ROOT / "data/reference/common_support_phase_fraction_sensitivity.csv",
                ["system", "minimum_common_support_threshold"])
    atlas = ROOT / "outputs/figure3_atlas"
    folds = pd.read_csv(atlas / "fold_assignments.csv")
    if len(folds) != 430 * 4 * 3 or folds.heldout_score.isna().any():
        raise ValueError("Missing held-out predictions")
    if folds.groupby(["system", "analysis", "repeat", "recipe_group"]).fold.nunique().max() != 1:
        raise ValueError("A validation group crossed folds")
    pivot = folds.pivot(index=["sample_id", "repeat"], columns="analysis", values="fold")
    if not pivot.as_recorded.equals(pivot.acid_linker_only):
        raise ValueError("Two-variable comparison changed the split")
    cutoffs = pd.read_csv(atlas / "map_cutoffs.csv")
    primary = cutoffs.query("analysis == 'as_recorded' and cutoff == 0.5")
    np.testing.assert_allclose(primary.set_index("system").loc[["NTB","BTB","BBC"], "median_fraction"],
                               [.92696, .68296, .03293], atol=1e-9)
    trials = pd.read_csv(ROOT / "outputs/trials/positive_formic_acid_windows.csv")
    plot = pd.read_csv(ROOT / "outputs/figure4/positive_formic_acid_windows.csv")
    cols = ["q05_M", "q95_M"]
    np.testing.assert_allclose(trials.set_index("system").sort_index()[cols],
                               plot.set_index("system").sort_index()[cols])
    pxrd = json.loads((ROOT / "outputs/bbc_structure/bbc_structure_report.json").read_text(
        encoding="utf-8"))["pxrd"]
    np.testing.assert_allclose(
        [pxrd["peak_position_rmse_deg"], pxrd["maximum_abs_peak_residual_deg"],
         pxrd["pearson_r"], pxrd["cosine_similarity"]],
        [.005477225575, .010, .7893890433, .8574435108], rtol=0., atol=1e-8)
    if len(pxrd["peak_matches"]) != 5 or len(pxrd["display_window_diagnostic"]["candidate_maxima"]) != 8:
        raise ValueError("Check comparison interval versus display range")
    print("Reaction-analysis regression checks passed within documented tolerances.")


if __name__ == "__main__":
    main()
