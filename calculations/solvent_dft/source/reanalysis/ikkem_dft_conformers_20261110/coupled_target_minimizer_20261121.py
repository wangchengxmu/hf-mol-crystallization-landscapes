"""Small, pure constrained minimizers for coupled torsion model diagnostics.

The routines in this module do not load project data, select models, submit
jobs, or claim a global minimum.  They only provide repeated local SLSQP
searches over the periodic torsion coordinates supplied by the caller.  The
target constraint is the named-arm acute plane-angle observable expressed as
``raw_cos2[arm] == cos(target_deg)**2``.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize


ArrayFn = Callable[[np.ndarray], Any]
_PERIOD = 360.0
_BOUND = (-180.0, 180.0)
_TINY = 1.0e-8


def _wrap(value: np.ndarray) -> np.ndarray:
    """Wrap degree coordinates to the half-open interval [-180, 180)."""
    return (np.asarray(value, dtype=float) + 180.0) % _PERIOD - 180.0


def _starts(value: Any) -> np.ndarray:
    try:
        raw = np.asarray(value)
        if np.iscomplexobj(raw) or raw.ndim != 3 or raw.shape[1] != 3:
            raise ValueError
        result = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("starts must be a finite real array with shape (n, 3, d)") from exc
    if result.shape[0] < 1 or result.shape[2] not in (1, 2, 3):
        raise ValueError("starts must have shape (n, 3, d), with d in {1, 2, 3}")
    if not np.isfinite(result).all():
        raise ValueError("starts must contain only finite values")
    return _wrap(result)


def _target(target_deg: Any) -> float:
    if isinstance(target_deg, (bool, np.bool_)) or not isinstance(
        target_deg, (int, float, np.integer, np.floating)
    ):
        raise ValueError("target_deg must be a finite angle in (0, 90)")
    target = float(target_deg)
    if not math.isfinite(target) or not 0.0 < target < 90.0:
        raise ValueError("target_deg must be a finite angle in (0, 90)")
    return target


def _arm(arm: Any) -> int:
    if isinstance(arm, (bool, np.bool_)) or not isinstance(arm, (int, np.integer)):
        raise ValueError("arm must be one of 0, 1, or 2")
    arm = int(arm)
    if arm not in (0, 1, 2):
        raise ValueError("arm must be one of 0, 1, or 2")
    return arm


def _one_energy(fn: ArrayFn, q: np.ndarray) -> float:
    value = np.asarray(fn(q[None, ...]))
    if np.iscomplexobj(value) or value.size != 1:
        raise ValueError("energy_fn must return one finite scalar per input row")
    result = float(np.asarray(value, dtype=float).reshape(-1)[0])
    if not math.isfinite(result):
        raise ValueError("energy_fn returned a nonfinite value")
    return result


def _one_cos2(fn: ArrayFn, q: np.ndarray) -> np.ndarray:
    value = np.asarray(fn(q[None, ...]))
    if np.iscomplexobj(value) or value.shape != (1, 3):
        raise ValueError("raw_cos2_fn must return an array with shape (n, 3)")
    result = np.asarray(value[0], dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("raw_cos2_fn returned a nonfinite value")
    return result


def _angles(raw_cos2: np.ndarray) -> list[float | None]:
    """Convert valid cos² values to acute degrees; do not hide material errors."""
    result: list[float | None] = []
    for value in np.asarray(raw_cos2, dtype=float):
        if not math.isfinite(float(value)) or value < -_TINY or value > 1.0 + _TINY:
            result.append(None)
        else:
            safe = min(1.0, max(0.0, float(value)))
            result.append(float(math.degrees(math.acos(math.sqrt(safe)))))
    return result


def _json_number(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _result_record(
    *,
    index: int,
    status: str,
    message: str,
    q: np.ndarray | None,
    energy: float | None,
    raw: np.ndarray | None,
    constraint_error: float | None,
    success: bool,
    feasible: bool,
) -> dict[str, Any]:
    qout = None if q is None else np.asarray(_wrap(q), dtype=float).reshape(3, -1).tolist()
    rawout = None if raw is None else [
        _json_number(v) for v in np.asarray(raw, dtype=float).reshape(3)
    ]
    return {
        "index": int(index),
        "status": str(status),
        "message": str(message),
        "success": bool(success),
        "feasible": bool(feasible),
        "q": qout,
        "energy": _json_number(energy),
        "raw_cos2": rawout,
        "angles_deg": None if raw is None else _angles(np.asarray(raw, dtype=float)),
        "constraint_error": _json_number(constraint_error),
        "constraint_error_cos2": _json_number(constraint_error),
    }


def _best(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    feasible = [r for r in records if r.get("feasible") and r.get("energy") is not None]
    if not feasible:
        return None
    return min(feasible, key=lambda r: float(r["energy"]))


def _retry_starts(initial: np.ndarray, index: int) -> list[np.ndarray]:
    """Provide deterministic sub-degree alternatives for stationary starts.

    A cosine-squared observable has a zero numerical derivative at 0 and 90
    degrees.  A failed first SLSQP call at such a point is therefore an
    optimizer diagnosis, not evidence that the constrained problem is
    infeasible.  These alternatives retain the same parent start while
    perturbing every coordinate by at most 0.7 degrees.  They do not encode
    the target angle or a signed branch; branch selection remains an output of
    the constrained search.
    """
    initial = _wrap(initial)
    magnitude = 0.5 + 0.1 * (index % 3)
    offset = np.full_like(initial, magnitude, dtype=float)
    return [initial, _wrap(initial + offset), _wrap(initial - offset)]


def minimize_target(
    energy_fn: ArrayFn,
    raw_cos2_fn: ArrayFn,
    starts: Any,
    *,
    target_deg: float = 51.4,
    arm: int = 0,
    maxiter: int = 250,
    tolerance_cos2: float = 1.0e-6,
) -> dict[str, Any]:
    """Run independent local constrained searches from every supplied start.

    The returned ``best`` is only the lowest feasible local result among these
    starts; it is deliberately not labelled a global minimum.
    """
    starts_array = _starts(starts)
    target = _target(target_deg)
    arm_index = _arm(arm)
    if isinstance(maxiter, (bool, np.bool_)) or not isinstance(maxiter, (int, np.integer)) or int(maxiter) < 1:
        raise ValueError("maxiter must be a positive integer")
    if isinstance(tolerance_cos2, (bool, np.bool_)) or not isinstance(
        tolerance_cos2, (int, float, np.integer, np.floating)
    ):
        raise ValueError("tolerance_cos2 must be a finite nonnegative scalar")
    tolerance = float(tolerance_cos2)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance_cos2 must be a finite nonnegative scalar")
    target_cos2 = math.cos(math.radians(target)) ** 2
    records: list[dict[str, Any]] = []
    d = starts_array.shape[2]
    bounds = [_BOUND] * (3 * d)

    for index, initial in enumerate(starts_array):
        def objective(flat: np.ndarray) -> float:
            q = _wrap(np.asarray(flat, dtype=float).reshape(3, d))
            return _one_energy(energy_fn, q)

        def equality(flat: np.ndarray) -> float:
            q = _wrap(np.asarray(flat, dtype=float).reshape(3, d))
            return float(_one_cos2(raw_cos2_fn, q)[arm_index] - target_cos2)

        candidates: list[dict[str, Any]] = []
        attempts: list[dict[str, Any]] = []
        for trial_index, trial_initial in enumerate(_retry_starts(initial, index)):
            try:
                optimization = minimize(
                    objective,
                    trial_initial.reshape(-1),
                    method="SLSQP",
                    bounds=bounds,
                    constraints={"type": "eq", "fun": equality},
                    options={"maxiter": int(maxiter), "ftol": max(1.0e-12, tolerance * 0.1)},
                )
                q_final = _wrap(np.asarray(optimization.x, dtype=float).reshape(3, d))
                energy = _one_energy(energy_fn, q_final)
                raw = _one_cos2(raw_cos2_fn, q_final)
                error = float(raw[arm_index] - target_cos2)
                valid_range = bool(np.isfinite(raw).all() and np.all(raw >= -_TINY) and np.all(raw <= 1.0 + _TINY))
                feasible = bool(optimization.success and np.isfinite(q_final).all()
                                and math.isfinite(energy) and valid_range and abs(error) <= tolerance)
                candidate = _result_record(
                    index=index, status="feasible" if feasible else ("infeasible" if optimization.success else "failed"),
                    message=str(optimization.message), q=q_final, energy=energy, raw=raw,
                    constraint_error=error, success=bool(optimization.success), feasible=feasible)
                candidates.append(candidate)
                attempts.append({
                    "trial_index": int(trial_index),
                    "initial_q": np.asarray(_wrap(trial_initial), dtype=float).tolist(),
                    "result": candidate,
                    "error": None,
                })
            except Exception as exc:  # Preserve each failed parent start without aborting the batch.
                attempts.append({
                    "trial_index": int(trial_index),
                    "initial_q": np.asarray(_wrap(trial_initial), dtype=float).tolist(),
                    "result": None,
                    "error": f"{type(exc).__name__}: {exc}",
                })
        if candidates:
            # Prefer feasible solutions, then the lowest energy.  The equality
            # tolerance already gates feasibility; comparing tiny floating
            # residuals before energy could select the wrong signed cos² branch.
            chosen = dict(min(candidates, key=lambda row: (
                0 if row["feasible"] else 1,
                float(row["energy"]) if row["energy"] is not None else float("inf"),
                abs(float(row["constraint_error"])) if row["constraint_error"] is not None else float("inf"),
            )))
            if len(candidates) > 1:
                chosen = dict(chosen)
                chosen["message"] = f"{chosen['message']} (deterministic retries={len(attempts)-1})"
            chosen["attempts"] = attempts
            records.append(chosen)
        else:
            failed = _result_record(
                index=index, status="failed", message="all optimizer retries failed",
                q=None, energy=None, raw=None, constraint_error=None,
                success=False, feasible=False)
            failed["attempts"] = attempts
            records.append(failed)

    return {
        "target_deg": float(target),
        "target_cos2": float(target_cos2),
        "arm": int(arm_index),
        "maxiter": int(maxiter),
        "tolerance_cos2": float(tolerance),
        "n_starts": int(len(records)),
        "n_success": int(sum(bool(r["success"]) for r in records)),
        "n_feasible": int(sum(bool(r["feasible"]) for r in records)),
        "n_optimizer_calls": int(sum(len(r.get("attempts", [])) for r in records)),
        "records": records,
        "runs": records,
        "best": _best(records),
        "global_certified": False,
        "global_minimum_claim": False,
        "bounds_deg": [-180.0, 180.0],
        "retry_policy": "three parent-preserving starts: original and deterministic +/- sub-degree perturbations; no target or signed-branch seeding",
    }


def minimize_free(
    energy_fn: ArrayFn,
    raw_cos2_fn: ArrayFn,
    starts: Any,
    *,
    maxiter: int = 250,
) -> dict[str, Any]:
    """Run unconstrained local searches and return the lowest successful one."""
    starts_array = _starts(starts)
    if isinstance(maxiter, (bool, np.bool_)) or not isinstance(maxiter, (int, np.integer)) or int(maxiter) < 1:
        raise ValueError("maxiter must be a positive integer")
    records: list[dict[str, Any]] = []
    d = starts_array.shape[2]
    bounds = [_BOUND] * (3 * d)
    for index, initial in enumerate(starts_array):
        def objective(flat: np.ndarray) -> float:
            q = _wrap(np.asarray(flat, dtype=float).reshape(3, d))
            return _one_energy(energy_fn, q)

        try:
            optimization = minimize(
                objective, initial.reshape(-1), method="SLSQP", bounds=bounds,
                options={"maxiter": int(maxiter), "ftol": 1.0e-12},
            )
            q_final = _wrap(np.asarray(optimization.x, dtype=float).reshape(3, d))
            energy = _one_energy(energy_fn, q_final)
            raw = None
            try:
                raw = _one_cos2(raw_cos2_fn, q_final)
            except Exception:
                # Free minimization does not impose the angle map; retain a
                # successful energy even when an optional diagnostic map fails.
                raw = None
            success = bool(optimization.success and np.isfinite(q_final).all() and math.isfinite(energy))
            record = _result_record(
                index=index, status="success" if success else "failed",
                message=str(optimization.message), q=q_final, energy=energy,
                raw=raw, constraint_error=None, success=success, feasible=success)
            attempt_result = dict(record)
            record["attempts"] = [{
                "trial_index": 0,
                "initial_q": np.asarray(_wrap(initial), dtype=float).tolist(),
                "result": attempt_result,
                "error": None,
            }]
            records.append(record)
        except Exception as exc:
            record = _result_record(
                index=index, status="failed", message=f"{type(exc).__name__}: {exc}",
                q=None, energy=None, raw=None, constraint_error=None,
                success=False, feasible=False)
            attempt_result = dict(record)
            record["attempts"] = [{
                "trial_index": 0,
                "initial_q": np.asarray(_wrap(initial), dtype=float).tolist(),
                "result": None,
                "error": f"{type(exc).__name__}: {exc}",
            }]
            records.append(record)
    return {
        "n_starts": int(len(records)),
        "n_success": int(sum(bool(r["success"]) for r in records)),
        "n_optimizer_calls": int(sum(len(r.get("attempts", [])) for r in records)),
        "records": records,
        "runs": records,
        "best": _best(records),
        "global_certified": False,
        "global_minimum_claim": False,
        "bounds_deg": [-180.0, 180.0],
        "retry_policy": "one bounded SLSQP call per parent start",
    }

