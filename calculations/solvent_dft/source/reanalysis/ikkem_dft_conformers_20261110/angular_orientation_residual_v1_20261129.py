"""Bounded acute-plane-angle residual model (diagnostic candidate only).

The physical target is an unoriented plane angle in ``[0, 90]`` degrees.
Instead of regressing ``cos(angle)**2`` directly, this candidate regresses the
signed residual of the acute baseline angle in degrees.  The predicted
unfolded orientation is then folded with ``atan2(abs(sin), abs(cos))``; this
enforces the plane-angle equivalence ``theta == -theta == 180-theta`` without
clipping an unphysical model output.  Energy models, primary counters, and
gate credit are intentionally untouched.
"""
from __future__ import annotations

from typing import Any

import numpy as np

import equivariant_angle_residual_20261120 as base


SCHEMA_VERSION = 1
MODEL_NAME = "c3_mirror_even_acute_orientation_residual_gp"
PERIOD_DEG = 360.0
MIN_DIM = 1
MAX_DIM = 3


def _real_array(value: Any, shape: tuple[int | None, ...], name: str) -> np.ndarray:
    try:
        raw = np.asarray(value)
        if np.iscomplexobj(raw) or raw.ndim != len(shape):
            raise ValueError
        for actual, expected in zip(raw.shape, shape):
            if expected is not None and actual != expected:
                raise ValueError
        result = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        expected = "(" + ", ".join("n" if x is None else str(x) for x in shape) + ")"
        raise ValueError(f"{name} must be a real numeric array with shape {expected}") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result.copy()


def _validate_q(value: Any, name: str = "Q") -> np.ndarray:
    try:
        raw = np.asarray(value)
        if np.iscomplexobj(raw) or raw.ndim != 3 or raw.shape[1] != 3:
            raise ValueError
        result = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real finite array with shape (n, 3, d)") from exc
    if result.shape[0] == 0 or result.shape[2] not in range(MIN_DIM, MAX_DIM + 1):
        raise ValueError(f"{name} must have shape (n, 3, d) with d in 1..3")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result.copy()


def _validate_angles(value: Any, n: int) -> np.ndarray:
    result = _real_array(value, (n, 3), "angles_deg")
    if np.any((result < 0.0) | (result > 90.0)):
        raise ValueError("angles_deg must be within 0..90 degrees")
    return result


def _validate_baseline(value: Any, n: int, name: str = "baseline_cos2") -> np.ndarray:
    result = _real_array(value, (n, 3), name)
    if np.any((result < 0.0) | (result > 1.0)):
        raise ValueError(f"{name} must be within 0..1")
    return result


def _positive_float(value: Any, name: str) -> float:
    try:
        raw = np.asarray(value)
        if raw.ndim != 0 or np.iscomplexobj(raw):
            raise ValueError
        result = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite real scalar") from exc
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a positive finite real scalar")
    return result


def _acute_from_cos2(cos2: np.ndarray) -> np.ndarray:
    """Return the acute plane angle represented by a bounded cos-squared value."""
    return np.rad2deg(np.arccos(np.sqrt(cos2)))


def _fold_orientation(orientation_deg: np.ndarray) -> np.ndarray:
    """Fold an unoriented plane orientation to the acute interval [0, 90]."""
    radians = np.deg2rad(orientation_deg)
    return np.rad2deg(np.arctan2(np.abs(np.sin(radians)), np.abs(np.cos(radians))))


def _validate_model(model: Any):
    if not isinstance(model, dict):
        raise ValueError("model must be a JSON object")
    if model.get("schema_version") != SCHEMA_VERSION or model.get("model") != MODEL_NAME:
        raise ValueError("unsupported acute-orientation residual model schema")
    d = model.get("torsion_dim")
    if type(d) is not int or d not in range(MIN_DIM, MAX_DIM + 1):
        raise ValueError("model.torsion_dim must be an integer in 1..3")
    scale = _positive_float(model.get("scale"), "model.scale")
    noise = _positive_float(model.get("noise"), "model.noise")
    if model.get("period_deg") != PERIOD_DEG or model.get("mirror_even") is not True:
        raise ValueError("model kernel protocol is not the declared 360-degree mirror-even form")
    if model.get("angle_units") != "degrees" or model.get("target") != "acute_orientation_residual":
        raise ValueError("model angle target/units are not the declared degree residual form")
    train_x = _real_array(model.get("train_X"), (None, 3 * d), "model.train_X")
    train_y = _real_array(model.get("train_y"), (len(train_x),), "model.train_y")
    alpha = _real_array(model.get("alpha"), (len(train_x),), "model.alpha")
    if len(train_x) == 0 or len(train_x) % 3 != 0:
        raise ValueError("model.train_X must contain three canonical blocks")
    if type(model.get("n_samples")) is not int or model["n_samples"] != len(train_x) // 3:
        raise ValueError("model.n_samples does not match the canonical blocks")
    return model, d, scale, noise, train_x, train_y, alpha


def fit(Q: Any, angles_deg: Any, baseline_cos2: Any,
        scale: float = 0.65, noise: float = 0.15) -> dict[str, Any]:
    """Fit a C3/mirror-even residual in acute plane-angle degrees."""
    query = _validate_q(Q)
    n, _, d = query.shape
    angles = _validate_angles(angles_deg, n)
    baseline = _validate_baseline(baseline_cos2, n)
    scale_value = _positive_float(scale, "scale")
    noise_value = _positive_float(noise, "noise")

    train_x = base._canonical_blocks(query)
    baseline_angles = _acute_from_cos2(baseline)
    train_y = np.concatenate([
        (angles[:, arm] - baseline_angles[:, arm]) for arm in range(3)
    ])
    kernel = base._mirror_even_kernel(train_x, train_x, scale_value)
    system = kernel + noise_value ** 2 * np.eye(len(train_x), dtype=float)
    try:
        alpha = np.linalg.solve(system, train_y)
    except np.linalg.LinAlgError as exc:
        raise ValueError("acute-orientation residual ridge system could not be solved") from exc
    if not np.isfinite(train_y).all() or not np.isfinite(alpha).all():
        raise ValueError("acute-orientation residual fit produced nonfinite values")
    return {
        "schema_version": SCHEMA_VERSION,
        "model": MODEL_NAME,
        "candidate_status": "diagnostic_only_unselected_no_gate_credit",
        "energy_models_unchanged": True,
        "target": "acute_orientation_residual",
        "angle_units": "degrees",
        "torsion_dim": d,
        "period_deg": PERIOD_DEG,
        "mirror_even": True,
        "scale": scale_value,
        "noise": noise_value,
        "n_samples": n,
        "train_X": train_x.tolist(),
        "train_y": train_y.tolist(),
        "alpha": alpha.tolist(),
    }


def predict(model: dict[str, Any], Q: Any, baseline_cos2: Any,
            return_raw: bool = False):
    """Predict a physical acute angle; optional raw output exposes orientation."""
    model, d, scale, _noise, train_x, _train_y, alpha = _validate_model(model)
    query = _validate_q(Q)
    if query.shape[2] != d:
        raise ValueError("Q torsion dimension does not match model.torsion_dim")
    baseline = _validate_baseline(baseline_cos2, len(query))

    query_x = base._canonical_blocks(query)
    latent = base._mirror_even_kernel(query_x, train_x, scale) @ alpha
    latent = latent.reshape(3, len(query)).T
    if not np.isfinite(latent).all():
        raise ValueError("acute-orientation residual latent prediction is nonfinite")
    baseline_angles = _acute_from_cos2(baseline)
    unfolded = baseline_angles + latent
    angles = _fold_orientation(unfolded)
    raw_cos2 = np.cos(np.deg2rad(unfolded)) ** 2
    if not np.isfinite(unfolded).all() or not np.isfinite(raw_cos2).all() or not np.isfinite(angles).all():
        raise ValueError("acute-orientation residual prediction produced nonfinite values")
    if np.any((raw_cos2 < 0.0) | (raw_cos2 > 1.0)):
        raise ValueError("acute-orientation residual raw cos² escaped its physical range")
    if not return_raw:
        return angles
    return {
        "angles_deg": angles,
        "raw_cos2": raw_cos2,
        "latent_residual_deg": latent,
        "unfolded_angles_deg": unfolded,
    }


__all__ = ["fit", "predict"]
