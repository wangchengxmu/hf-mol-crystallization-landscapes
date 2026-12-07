"""Auxiliary NTB ring-half-turn representation candidate.

This module is deliberately separate from the sealed primary snapshot.  It
fits the retrospective NTB observations in the representation
``T(phi, psi) = (2 phi, phi + psi)`` (modulo 360 degrees), while preserving the
physical angle baseline on the original torsions.  It is a candidate for
prospective validation only; it does not alter the primary model, gate
counters, or any project files.
"""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

import diagnose_ntb236_ring_symmetry_v1_20261126 as ring_diagnostic
import equivariant_angle_residual_20261120 as angle_residual
import physical_angle_map_20261120 as physical_angles
import summarize_coupled_geometry_20261120 as geometry
import torsion_energy_gp_20261120 as energy_gp


HERE = Path(__file__).resolve().parent
VERSION = "ntb_ring_map_auxiliary_v1_20261126"
TORSION_DIM = 2
N_ARMS = 3
RT = float(energy_gp.RT)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_pins() -> dict[str, str]:
    """Return hashes of the calculation and geometry code used here."""
    names = (
        "ntb_ring_candidate_v1_20261126.py",
        "diagnose_ntb236_ring_symmetry_v1_20261126.py",
        "torsion_energy_gp_20261120.py",
        "coupled_torsion_kernel_20261120.py",
        "physical_angle_map_20261120.py",
        "equivariant_angle_residual_20261120.py",
        "summarize_coupled_geometry_20261120.py",
        "coupled_torsion_design_20261118.py",
        "prepare_target_angles.py",
        "scan_recovery_20261115/evidence/graphs/ntb_indexed_graph.json",
    )
    return {name: _sha(HERE / name) for name in names}


def _finite_array(value: Any, shape: tuple[int | None, ...], name: str) -> np.ndarray:
    try:
        raw = np.asarray(value)
        if np.iscomplexobj(raw) or raw.ndim != len(shape):
            raise ValueError
        for actual, expected in zip(raw.shape, shape):
            if expected is not None and actual != expected:
                raise ValueError
        array = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        expected = "(" + ", ".join("n" if x is None else str(x) for x in shape) + ")"
        raise ValueError(f"{name} must have finite real shape {expected}") from exc
    if array.shape[0] == 0 or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values")
    return array.copy()


def _q(value: Any, name: str = "q") -> np.ndarray:
    return _finite_array(value, (None, N_ARMS, TORSION_DIM), name)


def _xyz(value: Any, name: str = "xyz") -> np.ndarray:
    return _finite_array(value, (None, 3), name)


def ring_map(q: Any) -> np.ndarray:
    """Apply the diagnostic paired-half-turn map to ``(n,3,2)`` torsions."""
    array = _q(q, "q")
    result = np.empty_like(array)
    result[:, :, 0] = 2.0 * array[:, :, 0]
    result[:, :, 1] = array[:, :, 0] + array[:, :, 1]
    # Use the sealed diagnostic's degree convention rather than an ad hoc
    # branch convention; it returns [-180,180), which is periodic-equivalent.
    return np.asarray(ring_diagnostic.wrap360(result), dtype=float)


def _row_round(row: dict[str, Any]) -> str:
    value = row.get("source_round", row.get("round"))
    return str(value)


def _actual_angles(rows: list[dict[str, Any]]) -> np.ndarray:
    values = []
    for row in rows:
        xyz = _xyz(row.get("xyz"), f"xyz[{row.get('id', '?')}]")
        angles = np.asarray(geometry.arm_angles(xyz, "NTB"), dtype=float)
        if angles.shape != (3,) or not np.isfinite(angles).all():
            raise ValueError(f"invalid final NTB angles for {row.get('id', '?')}")
        if np.any((angles < 0.0) | (angles > 90.0)):
            raise ValueError(f"final NTB angles outside 0..90 for {row.get('id', '?')}")
        values.append(angles)
    return np.asarray(values, dtype=float)


def _validate_rows(rows: Any) -> list[dict[str, Any]]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a nonempty list")
    result = []
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("linker") != "NTB":
            raise ValueError("all rows must be NTB JSON objects")
        identifier = row.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError("rows must have unique nonempty IDs")
        ids.add(identifier)
        q = np.asarray(row.get("q"), dtype=float)
        _q(q[None], f"q[{identifier}]")
        _xyz(row.get("xyz"), f"xyz[{identifier}]")
        try:
            energy = float(row.get("energy_kcal_mol"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid energy for {identifier}") from exc
        if not math.isfinite(energy):
            raise ValueError(f"invalid energy for {identifier}")
        result.append(copy.deepcopy(row))
    if not any(_row_round(row) == "reference" for row in result):
        raise ValueError("rows must contain a source_round/round='reference' row")
    return result


def _reference(rows: list[dict[str, Any]]) -> dict[str, Any]:
    references = [row for row in rows if _row_round(row) == "reference"]
    return min(references, key=lambda row: (float(row["energy_kcal_mol"]), row["id"]))


def fit(rows: list[dict[str, Any]], physical_model: dict[str, Any]) -> dict[str, Any]:
    """Fit the unselected ring-map energy and angle-residual candidate.

    ``physical_model`` is supplied by the sealed physical-angle preparation;
    this function never derives a physical baseline from a post-DFT result.
    """
    data = _validate_rows(rows)
    if not isinstance(physical_model, dict):
        raise ValueError("physical_model must be a JSON object")
    q = np.asarray([row["q"] for row in data], dtype=float)
    y = np.asarray([float(row["energy_kcal_mol"]) for row in data], dtype=float)
    reference = _reference(data)
    reference_q = np.asarray(reference["q"], dtype=float)
    mapped_q = ring_map(q)
    mapped_reference = ring_map(reference_q[None])[0]
    energy_model = energy_gp.fit(
        mapped_q, y, ("coupled", 1.25, 360.0), mapped_reference, noise=0.01
    )

    physical_result = physical_angles.predict(physical_model, q, return_raw=True)
    baseline = np.asarray(physical_result["raw_cos2"], dtype=float)
    angles = _actual_angles(data)
    residual_model = angle_residual.fit(
        mapped_q, angles, baseline, scale=0.65, noise=0.01
    )
    return {
        "schema_version": 1,
        "candidate_id": VERSION,
        "linker": "NTB",
        "torsion_dim": TORSION_DIM,
        "representation": "T(phi,psi)=(wrap360(2phi),wrap360(phi+psi)) per arm",
        "energy_settings": {"family": "coupled", "scale": 1.25,
                            "period_deg": 360.0, "noise_kcal_mol": 0.01,
                            "target": "relative solvent energy"},
        "angle_settings": {"scale": 0.65, "noise": 0.01,
                            "baseline": "physical_angle_map on original q",
                            "target": "acute central/O-C-O angles"},
        "reference_id": reference["id"],
        "training_ids": [row["id"] for row in data],
        "training_q": q.tolist(),
        "physical_model": copy.deepcopy(physical_model),
        "energy_model": energy_model,
        "angle_residual_model": residual_model,
        "source_pins": source_pins(),
        "adopted_as_primary": False,
        "gate_credit": False,
        "accepted_probability": None,
        "prospective_validation_required": True,
    }


def _validate_candidate(candidate: dict[str, Any]) -> None:
    if not isinstance(candidate, dict) or candidate.get("candidate_id") != VERSION:
        raise ValueError("unsupported NTB ring candidate")
    if candidate.get("linker") != "NTB" or candidate.get("torsion_dim") != TORSION_DIM:
        raise ValueError("candidate linker/dimension mismatch")
    if candidate.get("adopted_as_primary") is not False or candidate.get("gate_credit") is not False:
        raise ValueError("candidate adoption flags must remain false")
    if candidate.get("accepted_probability") is not None:
        raise ValueError("candidate cannot contain an accepted probability")
    if candidate.get("source_pins") != source_pins():
        raise ValueError("candidate source identity changed")
    ids = candidate.get("training_ids")
    q = _q(candidate.get("training_q"), "candidate.training_q")
    if not isinstance(ids, list) or len(ids) != len(q) or len(set(ids)) != len(ids):
        raise ValueError("candidate training IDs are invalid")
    if candidate.get("reference_id") not in ids:
        raise ValueError("candidate reference ID is not a training row")
    if not isinstance(candidate.get("physical_model"), dict):
        raise ValueError("candidate physical_model is missing")
    if not isinstance(candidate.get("energy_model"), dict) or not isinstance(candidate.get("angle_residual_model"), dict):
        raise ValueError("candidate fitted models are missing")


def predict(candidate: dict[str, Any], q: Any) -> dict[str, list]:
    """Predict candidate energy and final arm angles for raw NTB torsions."""
    _validate_candidate(candidate)
    query = _q(q, "q")
    energy = np.asarray(energy_gp.predict(candidate["energy_model"], ring_map(query)), dtype=float)
    physical = physical_angles.predict(candidate["physical_model"], query, return_raw=True)
    residual = angle_residual.predict(
        candidate["angle_residual_model"], ring_map(query),
        np.asarray(physical["raw_cos2"], dtype=float), return_raw=True
    )
    angles = np.asarray(residual["angles_deg"], dtype=float)
    raw = np.asarray(residual["raw_cos2"], dtype=float)
    if energy.shape != (len(query),) or angles.shape != (len(query), 3) or raw.shape != (len(query), 3):
        raise ValueError("candidate prediction has an invalid shape")
    if not np.isfinite(energy).all() or not np.isfinite(angles).all() or not np.isfinite(raw).all():
        raise ValueError("candidate prediction is nonfinite")
    return {
        "energy_kcal_mol": energy.tolist(),
        "angles_deg": angles.tolist(),
        "raw_cos2": raw.tolist(),
        "raw_cos2_outside_count": int(residual.get("outside_count", 0)),
        "outside_count": int(residual.get("outside_count", 0)),
    }


__all__ = ["VERSION", "ring_map", "source_pins", "fit", "predict"]
