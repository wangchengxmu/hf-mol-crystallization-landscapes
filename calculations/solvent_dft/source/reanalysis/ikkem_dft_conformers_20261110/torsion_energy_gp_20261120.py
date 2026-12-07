"""Versioned anchored contrast GP for one-, two-, and three-torsion models.

This helper is deliberately pure: it performs no project-data loading, model
selection, or filesystem mutation.  It is the d=1/2/3 successor to
``reference_contrast_gp_20261120`` and keeps its d=2/3 covariance definition
exactly while using the versioned BTC-compatible torsion kernel.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from coupled_torsion_kernel_20261120 import kernel


RT = 0.00198720425864083 * 378.15
_MODES = frozenset(("separable", "within", "coupled"))


def _coords(value: Any, name: str) -> np.ndarray:
    try:
        raw = np.asarray(value)
        if np.iscomplexobj(raw):
            raise ValueError
        array = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real array") from exc
    if (array.ndim != 3 or array.shape[0] < 1 or array.shape[1:] not in ((3, 1), (3, 2), (3, 3))):
        raise ValueError(f"{name} must have nonempty shape (n, 3, d), d in {{1, 2, 3}}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array.copy()


def _reference(value: Any, d: int) -> np.ndarray:
    try:
        raw = np.asarray(value)
        if np.iscomplexobj(raw):
            raise ValueError
        array = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("reference must be a finite real array") from exc
    if array.shape != (3, d) or not np.isfinite(array).all():
        raise ValueError(f"reference must have finite shape (3, {d})")
    return array.copy()


def _form(form: Any) -> tuple[str, float, float]:
    if not isinstance(form, (tuple, list)) or len(form) != 3:
        raise ValueError("form must be (family, scale, period)")
    family, scale, period = form
    if family not in _MODES:
        raise ValueError(f"unknown kernel family: {family}")
    if (isinstance(scale, (bool, np.bool_)) or
            not isinstance(scale, (int, float, np.integer, np.floating))):
        raise ValueError("form scale must be a finite positive scalar")
    if (isinstance(period, (bool, np.bool_)) or
            not isinstance(period, (int, float, np.integer, np.floating))):
        raise ValueError("form period must be a finite positive scalar")
    scale, period = float(scale), float(period)
    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(period) or period <= 0:
        raise ValueError("form scale and period must be finite positive scalars")
    return str(family), scale, period


def _wrap(value: np.ndarray, period: float = 360.0) -> np.ndarray:
    return (np.asarray(value, dtype=float) + period / 2.0) % period - period / 2.0


def cov(X: Any, Y: Any, form: Any) -> np.ndarray:
    """Return the structured periodic covariance used by the anchored GP."""
    X = _coords(X, "X")
    Y = _coords(Y, "Y")
    if X.shape[2] != Y.shape[2]:
        raise ValueError("X and Y must have the same torsion-type dimension")
    family, scale, period = _form(form)
    result = kernel(X, Y, "separable", scale, period)
    if family in ("within", "coupled"):
        result = result + 0.45 * kernel(X, Y, "within", scale, period)
    if family == "coupled":
        result = result + 0.35 * kernel(X, Y, "coupled", scale, period)
    if not np.isfinite(result).all():
        raise ValueError("covariance is nonfinite")
    return np.asarray(result, dtype=float)


def contrast_cov(X: Any, Y: Any, reference: Any, form: Any) -> np.ndarray:
    """Return ``K(X,Y)-K(X,r)-K(r,Y)+K(r,r)`` for anchored contrasts."""
    X = _coords(X, "X")
    Y = _coords(Y, "Y")
    if X.shape[2] != Y.shape[2]:
        raise ValueError("X and Y must have the same torsion-type dimension")
    reference = _reference(reference, X.shape[2])
    anchor = reference[None]
    result = (cov(X, Y, form)
              - cov(X, anchor, form)
              - cov(anchor, Y, form)
              + cov(anchor, anchor, form)[0, 0])
    if not np.isfinite(result).all():
        raise ValueError("contrast covariance is nonfinite")
    return np.asarray(result, dtype=float)


def fit(X: Any, y: Any, form: Any, reference: Any, noise: float = 0.04) -> dict[str, Any]:
    """Fit a zero-prior-mean anchored contrast GP with JSON-safe parameters."""
    X = _coords(X, "X")
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or len(y) != len(X) or not np.isfinite(y).all():
        raise ValueError("y must be a finite vector with one value per X row")
    if (isinstance(noise, (bool, np.bool_)) or
            not isinstance(noise, (int, float, np.integer, np.floating)) or
            not math.isfinite(float(noise)) or float(noise) <= 0):
        raise ValueError("noise must be a finite positive scalar")
    form = _form(form)
    reference = _reference(reference, X.shape[2])
    amplitude = max(float(RT), float(np.std(y)))
    matrix = contrast_cov(X, X, reference, form)
    matrix = matrix + (float(noise) / amplitude) ** 2 * np.eye(len(X))
    factor = cho_factor(matrix, lower=True, check_finite=True)
    alpha = cho_solve(factor, y, check_finite=True)
    return {
        "form": list(form),
        "anchor_q": reference.tolist(),
        "X": X.tolist(),
        "y": y.tolist(),
        "noise_kcal_mol": float(noise),
        "amplitude_kcal_mol": amplitude,
        "alpha": np.asarray(alpha, dtype=float).tolist(),
        "kind": "anchored_zero_prior_mean_contrast_kernel_20261120",
    }


def predict(model: dict[str, Any], Q: Any, reference: Any = None) -> np.ndarray:
    """Predict anchored energy contrasts, exactly zero at the anchor."""
    if not isinstance(model, dict) or model.get("kind") != "anchored_zero_prior_mean_contrast_kernel_20261120":
        raise ValueError("model is not a 20261120 anchored contrast model")
    X = _coords(model.get("X"), "model.X")
    anchor = _reference(model.get("anchor_q"), X.shape[2])
    Q = _coords(Q, "Q")
    if Q.shape[2] != X.shape[2]:
        raise ValueError("Q and model.X must have the same torsion-type dimension")
    if reference is not None:
        supplied = _reference(reference, X.shape[2])
        if not np.allclose(_wrap(supplied - anchor), 0.0, atol=1e-8, rtol=0.0):
            raise ValueError("reference must be physically equivalent to model.anchor_q")
    alpha = np.asarray(model.get("alpha"), dtype=float)
    if alpha.shape != (len(X),) or not np.isfinite(alpha).all():
        raise ValueError("model.alpha has an invalid shape or nonfinite values")
    result = contrast_cov(Q, X, anchor, tuple(model["form"])) @ alpha
    # Enforce the mathematical anchor exactly rather than exposing solver and
    # floating-point roundoff as a spurious nonzero contrast.
    at_anchor = np.all(np.abs(_wrap(Q - anchor[None])) <= 1e-12, axis=(1, 2))
    result = np.asarray(result, dtype=float)
    result[at_anchor] = 0.0
    if not np.isfinite(result).all():
        raise ValueError("prediction is nonfinite")
    return result


__all__ = ["RT", "cov", "contrast_cov", "fit", "predict"]
