"""C3-equivariant, mirror-even Gaussian-process angle residuals.

The helper deliberately treats the supplied physical ``cos(angle)**2``
baseline as an input.  It learns only the residual in that representation and
does not compute or infer a physical baseline itself.
"""
from __future__ import annotations

from typing import Any

import numpy as np


SCHEMA_VERSION = 1
MODEL_NAME = "c3_mirror_even_angle_residual_gp"
PERIOD_DEG = 360.0
MIN_DIM = 1
MAX_DIM = 3


def _real_array(value: Any, shape: tuple[int | None, ...], name: str) -> np.ndarray:
    """Convert a numeric value while rejecting complex, nonfinite, or wrong-shape data."""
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
        raise ValueError(f"{name} must be within 0..1; baseline clipping is not permitted")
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


def _flatten_q(query: np.ndarray) -> np.ndarray:
    return query.reshape(query.shape[0], -1)


def _base_kernel(x: np.ndarray, y: np.ndarray, scale: float) -> np.ndarray:
    """Ordered full-array 360-degree periodic RBF kernel."""
    phase = np.pi * (x[:, None, :] - y[None, :, :]) / PERIOD_DEG
    squared = 2.0 * np.sin(phase) ** 2
    return np.exp(-np.sum(squared, axis=2) / (2.0 * scale ** 2))


def _mirror_even_kernel(x: np.ndarray, y: np.ndarray, scale: float) -> np.ndarray:
    return 0.5 * (_base_kernel(x, y, scale) + _base_kernel(x, -y, scale))


def _canonical_blocks(query: np.ndarray) -> np.ndarray:
    """Roll each arm into the leading slot, preserving full-array features."""
    return np.concatenate([_flatten_q(np.roll(query, -arm, axis=1)) for arm in range(3)], axis=0)


def _validate_model(model: Any) -> tuple[dict[str, Any], int, float, float, np.ndarray, np.ndarray]:
    if not isinstance(model, dict):
        raise ValueError("model must be a JSON object")
    if model.get("schema_version") != SCHEMA_VERSION or model.get("model") != MODEL_NAME:
        raise ValueError("unsupported angle-residual model schema")
    try:
        d = int(model["torsion_dim"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("model.torsion_dim must be an integer in 1..3") from exc
    if d not in range(MIN_DIM, MAX_DIM + 1):
        raise ValueError("model.torsion_dim must be an integer in 1..3")
    scale = _positive_float(model.get("scale"), "model.scale")
    noise = _positive_float(model.get("noise"), "model.noise")
    if model.get("period_deg") != PERIOD_DEG or model.get("mirror_even") is not True:
        raise ValueError("model kernel protocol is not the declared 360-degree mirror-even form")
    train_x = _real_array(model.get("train_X"), (None, 3 * d), "model.train_X")
    train_y = _real_array(model.get("train_y"), (len(train_x),), "model.train_y")
    alpha = _real_array(model.get("alpha"), (len(train_x),), "model.alpha")
    if len(train_x) == 0 or len(train_x) % 3 != 0:
        raise ValueError("model.train_X must contain three canonical blocks")
    return model, d, scale, noise, train_x, alpha


def fit(Q: Any, angles_deg: Any, baseline_cos2: Any,
        scale: float = 1.0, noise: float = 0.01) -> dict[str, Any]:
    """Fit and return a JSON-safe C3/mirror-even residual model.

    The model is trained on three canonical arm blocks.  For block ``a``, the
    full torsion array is rolled by ``-a`` and the target is
    ``cos(angle[:, a])**2 - baseline_cos2[:, a]``.
    """
    query = _validate_q(Q)
    n, _, d = query.shape
    angles = _validate_angles(angles_deg, n)
    baseline = _validate_baseline(baseline_cos2, n)
    scale_value = _positive_float(scale, "scale")
    noise_value = _positive_float(noise, "noise")

    train_x = _canonical_blocks(query)
    train_y = np.concatenate([
        np.cos(np.deg2rad(angles[:, arm])) ** 2 - baseline[:, arm]
        for arm in range(3)
    ])
    kernel = _mirror_even_kernel(train_x, train_x, scale_value)
    system = kernel + noise_value ** 2 * np.eye(len(train_x), dtype=float)
    try:
        alpha = np.linalg.solve(system, train_y)
    except np.linalg.LinAlgError as exc:
        raise ValueError("angle-residual ridge system could not be solved") from exc
    if not np.isfinite(alpha).all():
        raise ValueError("angle-residual fit produced nonfinite coefficients")

    # ``tolist`` converts every ndarray/scalar to JSON-native lists/floats.
    return {
        "schema_version": SCHEMA_VERSION,
        "model": MODEL_NAME,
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
    """Predict acute angles, optionally returning raw cos² residual outputs."""
    model, d, scale, _noise, train_x, alpha = _validate_model(model)
    query = _validate_q(Q)
    if query.shape[2] != d:
        raise ValueError("Q torsion dimension does not match model.torsion_dim")
    baseline = _validate_baseline(baseline_cos2, len(query))

    query_x = _canonical_blocks(query)
    residual = _mirror_even_kernel(query_x, train_x, scale) @ alpha
    residual = residual.reshape(3, len(query)).T
    raw_cos2 = baseline + residual
    outside_count = int(np.count_nonzero((raw_cos2 < 0.0) | (raw_cos2 > 1.0)))
    angles = np.rad2deg(np.arccos(np.sqrt(np.clip(raw_cos2, 0.0, 1.0))))
    if not np.isfinite(angles).all():
        raise ValueError("angle-residual prediction produced nonfinite angles")
    if not return_raw:
        return angles
    return {
        "angles_deg": angles,
        "raw_cos2": raw_cos2,
        "outside_count": outside_count,
    }


__all__ = ["fit", "predict"]
