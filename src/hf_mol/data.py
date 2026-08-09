from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA = REPOSITORY_ROOT / "data" / "processed"
FRACTION_COLUMNS = [
    "water_fraction",
    "hf_fraction",
    "linker_fraction",
    "formic_acid_fraction",
    "tea_fraction",
]


def load_formulations(system: str) -> pd.DataFrame:
    key = system.strip().lower()
    if key not in {"btc", "ntb", "btb", "bbc"}:
        raise ValueError(f"Unknown system: {system}")
    return pd.read_csv(PROCESSED_DATA / f"{key}_formulations.csv")


def boolean_values(values: pd.Series) -> np.ndarray:
    if values.dtype == bool:
        return values.to_numpy(bool)
    return values.astype(str).str.lower().isin({"true", "1", "yes"}).to_numpy()


def validate_fraction_closure(frame: pd.DataFrame, tolerance: float = 2e-8) -> None:
    missing = [column for column in FRACTION_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"Missing fraction columns: {missing}")
    values = frame[FRACTION_COLUMNS].to_numpy(float)
    if np.any(values < 0):
        raise ValueError("Formulation fractions must be non-negative")
    deviation = np.abs(values.sum(axis=1) - 1.0)
    if deviation.max(initial=0.0) > tolerance:
        raise ValueError(
            f"Formulation closure failed; maximum deviation is {deviation.max():.3g}"
        )


def validate_publication_data() -> dict[str, object]:
    btc = load_formulations("btc")
    ntb = load_formulations("ntb")
    btb = load_formulations("btb")
    bbc = load_formulations("bbc")
    nmr = pd.read_csv(PROCESSED_DATA / "linker_exchange_site_equivalent.csv")
    optimized = pd.read_csv(PROCESSED_DATA / "bbc_optimized_recipe.csv")
    structural_pxrd = pd.read_csv(PROCESSED_DATA / "hf_bbc_pxrd_comparison.csv")
    reflections = pd.read_csv(PROCESSED_DATA / "hf_bbc_reflections.csv")
    target_energies = pd.read_csv(
        PROCESSED_DATA / "aimnet2_target_angle_energies.csv"
    )

    for frame in (ntb, btb, bbc):
        validate_fraction_closure(frame)

    if len(btc) != 201 or len(ntb) != 148 or len(btb) != 148 or len(bbc) != 134:
        raise ValueError("Unexpected publication dataset row count")

    if boolean_values(btc["analysis_positive"]).any():
        raise ValueError("A target Hf-BTC MOL was unexpectedly assigned")

    ntb_positive = int(boolean_values(ntb["analysis_positive"]).sum())
    btb_positive = int(boolean_values(btb["analysis_positive"]).sum())
    if (ntb_positive, btb_positive) != (117, 71):
        raise ValueError("Unexpected NTB/BTB outcome counts")

    bbc_counts = bbc["pxrd_class"].value_counts().to_dict()
    expected_bbc = {
        "no_target_signature": 99,
        "mixed_phase": 18,
        "other_crystalline": 8,
        "target_phase": 9,
    }
    if bbc_counts != expected_bbc:
        raise ValueError(f"Unexpected BBC class counts: {bbc_counts}")
    if int(boolean_values(bbc["analysis_positive"]).sum()) != 27:
        raise ValueError("Unexpected BBC target-lattice count")

    expected_nmr_counts = {"BBC": 6, "BTB": 5, "BTC": 5, "NTB": 5}
    if nmr.groupby("linker").size().to_dict() != expected_nmr_counts:
        raise ValueError("Unexpected linker-exchange sample counts")
    bbc_primary = nmr.loc[
        nmr["linker"].eq("BBC") & boolean_values(nmr["primary_fit"])
    ]
    if len(bbc_primary) != 4 or bbc_primary[
        "solution_linker_to_formic_acid_ratio"
    ].max() > 0.667 + 1.0e-12:
        raise ValueError("Unexpected BBC low-loading fit domain")
    if not np.isclose(
        optimized[FRACTION_COLUMNS].sum(axis=1).iloc[0],
        1.0,
        atol=2e-6,
    ):
        raise ValueError("Optimized BBC recipe does not close to one")
    expected_structural_columns = {
        "two_theta_deg",
        "experimental_processed",
        "finite_monolayer_debye",
    }
    if set(structural_pxrd.columns) != expected_structural_columns:
        raise ValueError("Unexpected Hf-BBC PXRD comparison columns")
    if len(structural_pxrd) != 3401:
        raise ValueError("Unexpected Hf-BBC PXRD comparison grid")
    if not np.allclose(
        structural_pxrd["two_theta_deg"].iloc[[0, -1]],
        [3.0, 20.0],
    ):
        raise ValueError("Unexpected Hf-BBC PXRD comparison range")
    if len(reflections) != 13:
        raise ValueError("Unexpected Hf-BBC reflection table")
    if set(target_energies["system"]) != {"BTC", "NTB", "BTB", "BBC"}:
        raise ValueError("Incomplete AIMNet2 target-angle summary")
    bbc_target = float(
        target_energies.loc[
            target_energies["system"].eq("BBC"),
            "minimum_target_energy_kcal_mol",
        ].iloc[0]
    )
    if not np.isclose(bbc_target, 1.7063464731836933, atol=1e-12):
        raise ValueError("Unexpected AIMNet2 BBC target-angle penalty")

    return {
        "btc_rows": len(btc),
        "btc_target_assigned": 0,
        "ntb_rows": len(ntb),
        "ntb_positive": ntb_positive,
        "ntb_formulation_groups": int(ntb["formulation_group_id"].nunique()),
        "btb_rows": len(btb),
        "btb_positive": btb_positive,
        "btb_formulation_groups": int(btb["formulation_group_id"].nunique()),
        "bbc_rows": len(bbc),
        "bbc_class_counts": bbc_counts,
        "bbc_target_lattice_present": int(bbc["target_lattice_present"].sum()),
        "nmr_rows": len(nmr),
        "nmr_linker_counts": expected_nmr_counts,
        "bbc_primary_exchange_rows": len(bbc_primary),
        "structural_pxrd_rows": len(structural_pxrd),
        "reflection_rows": len(reflections),
        "aimnet2_target_systems": len(target_energies),
        "bbc_target_angle_penalty_kcal_mol": bbc_target,
    }
