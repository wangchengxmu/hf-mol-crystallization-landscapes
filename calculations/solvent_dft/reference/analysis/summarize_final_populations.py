"""Boltzmann weights, angular events and sensitivity summaries for free linkers."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

R_GAS_KCAL = 0.00198720425864083
T_K = 378.15
RT = R_GAS_KCAL * T_K
BAND = (51.4 - 5.0, 51.4 + 5.0)


def stable_weights(energy: np.ndarray, log_density: np.ndarray | None) -> np.ndarray:
    e = np.asarray(energy, dtype=float)
    ld = np.zeros_like(e) if log_density is None else np.asarray(log_density, dtype=float)
    if e.ndim != 1 or not e.size or ld.shape != e.shape or not np.isfinite(e).all() or not np.isfinite(ld).all():
        raise ValueError("Energy/log-density arrays must be finite one-dimensional arrays")
    logw = -e / RT - ld
    if not np.isfinite(logw).all():
        raise ValueError("Non-finite log weight")
    shifted = logw - np.max(logw)
    w = np.exp(shifted)
    z = float(w.sum())
    if not np.isfinite(z) or z <= 0:
        raise ValueError("Invalid normalization")
    return w / z


def event_masks(raw: np.ndarray, lo: float, hi: float) -> dict[str, np.ndarray]:
    r = np.asarray(raw, dtype=float)
    if r.ndim != 2 or r.shape[1] != 3:
        raise ValueError("raw angle array must have shape (n, 3)")
    valid = np.isfinite(r) & (r >= 0.0) & (r <= 1.0)
    # A row is invalid for a one-arm result only when the named arm is invalid.
    arm0_valid = valid[:, 0]
    angle = np.full(len(r), np.nan)
    angle[arm0_valid] = np.degrees(np.arccos(np.sqrt(r[arm0_valid, 0])))
    arm0 = arm0_valid & (angle >= lo) & (angle <= hi)
    all_valid = valid.all(axis=1)
    all_angles = np.full_like(r, np.nan)
    all_angles[valid] = np.degrees(np.arccos(np.sqrt(r[valid])))
    hit = valid & (all_angles >= lo) & (all_angles <= hi)
    all_three = hit.all(axis=1)
    # Invalid predictions cannot rescue a conformation with a known miss.
    unknown = (~all_valid) & (hit | ~valid).all(axis=1)
    return {"valid": valid, "arm0_valid": arm0_valid, "arm0_event": arm0,
            "all_valid": all_valid, "joint_unknown": unknown, "all_three_event": all_three,
            "angle0": angle, "all_angles": all_angles}


def weighted_interval(weights: np.ndarray, masks: dict[str, np.ndarray], key: str) -> dict[str, float]:
    event = float(weights[masks[key]].sum())
    invalid = float(weights[~masks["arm0_valid"]].sum()) if key.startswith("arm0") else float(weights[masks["joint_unknown"]].sum())
    return {"lower_valid_event": event, "upper_with_invalid_mass": event + invalid,
            "invalid_mass": invalid}


def histogram(angle: np.ndarray, weights: np.ndarray, valid: np.ndarray) -> list[dict[str, float]]:
    edges = np.arange(0.0, 90.0 + 2.0, 2.0)
    values = np.zeros(len(edges) - 1)
    # Include an exact 90° value in the final [88°, 90°] bin.  searchsorted
    # places the right endpoint one bin beyond the array, so clamp that one
    # endpoint explicitly rather than dropping it.
    ok = valid & np.isfinite(angle) & (angle >= edges[0]) & (angle <= edges[-1])
    inds = np.searchsorted(edges, angle[ok], side="right") - 1
    inds = np.minimum(inds, len(values) - 1)
    for idx, w in zip(inds, weights[ok]):
        if 0 <= idx < len(values):
            values[int(idx)] += float(w)
    return [{"lo_deg": float(edges[i]), "hi_deg": float(edges[i + 1]),
             "weighted_mass": float(values[i])} for i in range(len(values))]


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by: dict[str, list[dict[str, Any]]] = {}
    for r in rows: by.setdefault(r["linker"], []).append(r)
    out: dict[str, Any] = {}
    for l, rr in by.items():
        out[l] = {"n_seeds": len(rr), "n_values": sorted({r["n"] for r in rr}),
                  "selected_energy_family": rr[0]["selected_energy_family"],
                  "arm0_lower_mean": float(np.mean([r["interval_arm0"]["lower_valid_event"] for r in rr])),
                  "arm0_lower_seed_range": [float(min(r["interval_arm0"]["lower_valid_event"] for r in rr)), float(max(r["interval_arm0"]["lower_valid_event"] for r in rr))],
                  "arm0_upper_with_invalid_mass_range": [float(min(r["interval_arm0"]["upper_with_invalid_mass"] for r in rr)), float(max(r["interval_arm0"]["upper_with_invalid_mass"] for r in rr))],
                  "all_three_lower_mean": float(np.mean([r["interval_all_three"]["lower_valid_event"] for r in rr])),
                  "all_three_lower_seed_range": [float(min(r["interval_all_three"]["lower_valid_event"] for r in rr)), float(max(r["interval_all_three"]["lower_valid_event"] for r in rr))],
                  "all_three_upper_with_invalid_mass_range": [float(min(r["interval_all_three"]["upper_with_invalid_mass"] for r in rr)), float(max(r["interval_all_three"]["upper_with_invalid_mass"] for r in rr))],
                  "sensitivity_envelope": {}}
        for delta in ("1", "2"):
            out[l]["sensitivity_envelope"][delta] = {
                "arm0_eroded_lower_range": [float(min(r["sensitivity"][delta]["eroded_lower"]["lower_valid_event"] for r in rr)), float(max(r["sensitivity"][delta]["eroded_lower"]["lower_valid_event"] for r in rr))],
                "arm0_dilated_upper_range": [float(min(r["sensitivity"][delta]["dilated_upper"]["upper_with_invalid_mass"] for r in rr)), float(max(r["sensitivity"][delta]["dilated_upper"]["upper_with_invalid_mass"] for r in rr))],
                "all_three_eroded_lower_range": [float(min(r["sensitivity"][delta]["eroded_all_three"]["lower_valid_event"] for r in rr)), float(max(r["sensitivity"][delta]["eroded_all_three"]["lower_valid_event"] for r in rr))],
                "all_three_dilated_upper_range": [float(min(r["sensitivity"][delta]["dilated_all_three"]["upper_with_invalid_mass"] for r in rr)), float(max(r["sensitivity"][delta]["dilated_all_three"]["upper_with_invalid_mass"] for r in rr))],
            }
    return out


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from target_band import main
    main()
