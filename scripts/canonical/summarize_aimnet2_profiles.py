"""Summarize multistart torsion profiles on the common 5-degree grid."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SCANS = ROOT / "data" / "processed" / "aimnet2_profiles"
OUTPUT = ROOT / "outputs" / "aimnet2"
OUTPUT.mkdir(parents=True, exist_ok=True)

PROFILES = [
    ("NTB", "N-aryl"),
    ("BTB", "central-aryl"),
    ("BBC", "central-inner aryl"),
    ("BBC", "inner-terminal aryl"),
    ("BTC", "aryl-carboxyl"),
    ("NTB", "aryl-carboxyl"),
    ("BTB", "aryl-carboxyl"),
    ("BBC", "aryl-carboxyl"),
]


def slug(value: str) -> str:
    return value.lower().replace("-", "_").replace(" ", "_")


def angular_measure(
    angle: np.ndarray, energy: np.ndarray, threshold: float
) -> float:
    order = np.argsort(angle)
    angle = angle[order]
    inside = (energy[order] <= threshold).astype(float)
    return float(np.trapezoid(inside, angle))


def main() -> None:
    records = []
    for system, torsion_class in PROFILES:
        path = SCANS / f"{system.lower()}__{slug(torsion_class)}__multistart_profile.csv"
        frame = pd.read_csv(path).sort_values("angle_target_deg")
        energy = frame["relative_energy_kcal_mol"].to_numpy(dtype=float, copy=True)
        energy -= np.nanmin(energy)
        angle = frame["angle_target_deg"].to_numpy(dtype=float)
        common = np.isclose(np.mod(angle, 5.0), 0.0, atol=1.0e-7)
        angle_5 = angle[common]
        energy_5 = energy[common]
        records.append(
            {
                "system": system,
                "torsion_class": torsion_class,
                "profile_points": int(len(frame)),
                "energy_span_kcal_mol": float(np.nanmax(energy)),
                "measure_within_0p5_kcal_mol_deg": angular_measure(
                    angle_5, energy_5, 0.5
                ),
                "measure_within_1p0_kcal_mol_deg": angular_measure(
                    angle_5, energy_5, 1.0
                ),
                "minimum_angle_deg": float(
                    frame.loc[
                        frame["relative_energy_kcal_mol"].idxmin(),
                        "angle_target_deg",
                    ]
                ),
                "best_reproduced_fraction_within_0p10": float(
                    frame["best_reproduced_within_0p10"]
                    .fillna(0)
                    .astype(float)
                    .mean()
                ),
                "source": path.relative_to(ROOT).as_posix(),
            }
        )
    table = pd.DataFrame(records)
    table.to_csv(OUTPUT / "torsion_profile_summary.csv", index=False)
    (OUTPUT / "torsion_profile_summary.json").write_text(
        json.dumps(records, indent=2) + "\n",
        encoding="utf-8",
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
