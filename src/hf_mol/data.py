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
    if key not in {"ntb", "btb", "bbc"}:
        raise ValueError(f"Unknown system: {system}")
    return pd.read_csv(PROCESSED_DATA / f"{key}_formulations.csv")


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
    ntb = load_formulations("ntb")
    btb = load_formulations("btb")
    bbc = load_formulations("bbc")
    nmr = pd.read_csv(PROCESSED_DATA / "linker_exchange_nmr.csv")
    optimized = pd.read_csv(PROCESSED_DATA / "bbc_optimized_recipe.csv")
    structural_pxrd = pd.read_csv(PROCESSED_DATA / "hf_bbc_pxrd_comparison.csv")
    reflections = pd.read_csv(PROCESSED_DATA / "hf_bbc_reflections.csv")

    for frame in (ntb, btb, bbc):
        validate_fraction_closure(frame)

    if len(ntb) != 148 or len(btb) != 148 or len(bbc) != 134:
        raise ValueError("Unexpected publication dataset row count")

    ntb_positive = int(ntb["pxrd_outcome"].eq("product_diffraction_detected").sum())
    btb_positive = int(btb["pxrd_outcome"].eq("product_diffraction_detected").sum())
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
    if int(bbc["target_lattice_present"].sum()) != 27:
        raise ValueError("Unexpected BBC target-lattice count")

    if nmr.groupby("linker").size().to_dict() != {"BTB": 5, "NTB": 5}:
        raise ValueError("Unexpected linker-exchange sample counts")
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

    return {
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
        "structural_pxrd_rows": len(structural_pxrd),
        "reflection_rows": len(reflections),
    }
