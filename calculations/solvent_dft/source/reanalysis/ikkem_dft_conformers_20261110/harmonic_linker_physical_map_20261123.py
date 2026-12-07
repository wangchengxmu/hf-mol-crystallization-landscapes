"""Finite tensor-product Fourier surrogates for NTB, BTB, and BBC maps."""
from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np

from fast_linker_physical_map_20261123 import FastLinkerPhysicalMap, LINKERS


_CALIBRATION_ANGLES = np.asarray([0.0, 72.0, 144.0, 216.0, 288.0], dtype=float)


def _one_dim_basis(degrees: np.ndarray) -> np.ndarray:
    radians = np.deg2rad(np.asarray(degrees, dtype=float))
    return np.stack((np.ones_like(radians), np.cos(radians), np.sin(radians),
                     np.cos(2.0 * radians), np.sin(2.0 * radians)), axis=-1)


def _tensor_basis(degrees: np.ndarray) -> np.ndarray:
    """Return the tensor basis with 5^d columns for degrees[n,d]."""
    values = _one_dim_basis(degrees)
    d = values.shape[1]
    combos = tuple(product(range(5), repeat=d))
    return np.stack([np.prod(values[:, np.arange(d), combo], axis=1)
                     for combo in combos], axis=-1)


class HarmonicLinkerPhysicalMap:
    """Exact degree-two-per-torsion surrogate with constructor parity guards."""

    def __init__(self, model: dict[str, Any]):
        self.fast = FastLinkerPhysicalMap(model)
        self.model = self.fast.model
        self.linker = self.fast.linker
        self.torsion_dim = self.fast.torsion_dim
        self.reference = self.fast.reference.copy()
        self.axes = self.fast.axes
        self.moving = self.fast.moving
        self.central = self.fast.central
        self.terminals = self.fast.terminals
        self._combos = tuple(product(range(5), repeat=self.torsion_dim))
        self.coefficients = self._calibrate_coefficients()
        self.dependency_max_abs_error = self._verify_own_arm_dependence()
        self.parity_max_abs_error = self._verify_full_map_parity()
        self.parity_report = {
            "linker": self.linker,
            "torsion_dim": self.torsion_dim,
            "basis": "tensor product of 1, cos(q), sin(q), cos(2q), sin(2q)",
            "calibration_angles_deg": _CALIBRATION_ANGLES.tolist(),
            "calibration_points_per_arm": 5 ** self.torsion_dim,
            "verification_points": 32,
            "dependency_max_abs_error": self.dependency_max_abs_error,
            "parity_max_abs_error": self.parity_max_abs_error,
            "finite_fourier_surrogate": True,
            "scientific_model_changed": False,
        }

    def _calibrate_coefficients(self) -> np.ndarray:
        grid = np.asarray(list(product(_CALIBRATION_ANGLES, repeat=self.torsion_dim)), dtype=float)
        design = _tensor_basis(grid)
        if np.linalg.matrix_rank(design) != design.shape[1]:
            raise ValueError(f"{self.linker} Fourier calibration basis is rank deficient")
        coefficients = np.empty((3, design.shape[1]), dtype=float)
        for arm in range(3):
            query = np.zeros((len(grid), 3, self.torsion_dim), dtype=float)
            query[:, arm, :] = grid
            values = self.fast.predict_cos2(query)[:, arm]
            coefficients[arm] = np.linalg.solve(design, values)
        if not np.isfinite(coefficients).all():
            raise ValueError(f"{self.linker} Fourier calibration is nonfinite")
        return coefficients

    def _predict_from_coefficients(self, query: np.ndarray) -> np.ndarray:
        basis = np.stack([_tensor_basis(query[:, arm, :]) for arm in range(3)], axis=1)
        values = np.einsum("naf,af->na", basis, self.coefficients)
        if not np.isfinite(values).all() or np.any(values < 0.0) or np.any(values > 1.0):
            raise ValueError(f"{self.linker} harmonic prediction is outside finite [0,1] bounds")
        return values

    def _verify_own_arm_dependence(self) -> float:
        rng = np.random.default_rng(20261123 + self.torsion_dim)
        query = rng.uniform(-180.0, 180.0, size=(16, 3, self.torsion_dim))
        full = self.fast.predict_cos2(query)
        maximum = 0.0
        for arm in range(3):
            reduced = np.zeros_like(query)
            reduced[:, arm, :] = query[:, arm, :]
            reduced_values = self.fast.predict_cos2(reduced)[:, arm]
            maximum = max(maximum, float(np.max(np.abs(full[:, arm] - reduced_values))))
        if maximum > 1e-10:
            raise ValueError(f"{self.linker} map depends on another arm torsion: {maximum:.3e}")
        return maximum

    def _verify_full_map_parity(self) -> float:
        rng = np.random.default_rng(20261124 + self.torsion_dim)
        query = rng.uniform(-180.0, 180.0, size=(32, 3, self.torsion_dim))
        expected = self.fast.predict_cos2(query)
        observed = self._predict_from_coefficients(query)
        maximum = float(np.max(np.abs(expected - observed)))
        if maximum > 1e-10:
            raise ValueError(f"{self.linker} finite Fourier map failed parity guard: {maximum:.3e}")
        return maximum

    def _query(self, value: Any) -> np.ndarray:
        try:
            raw = np.asarray(value)
            if np.iscomplexobj(raw) or raw.ndim != 3 or raw.shape[1:] != (3, self.torsion_dim):
                raise ValueError
            query = np.asarray(raw, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Q must have real finite shape (n, 3, {self.torsion_dim})") from exc
        if query.shape[0] == 0 or not np.isfinite(query).all():
            raise ValueError("Q must contain at least one finite sample")
        return query.copy()

    def predict_cos2(self, Q: Any) -> np.ndarray:
        return self._predict_from_coefficients(self._query(Q))

    def predict(self, Q: Any, return_raw: bool = False):
        raw = self.predict_cos2(Q)
        angles = np.rad2deg(np.arccos(np.sqrt(raw)))
        if not np.isfinite(angles).all() or np.any((angles < 0.0) | (angles > 90.0)):
            raise ValueError(f"{self.linker} harmonic prediction produced invalid angles")
        if not return_raw:
            return angles
        return {"angles_deg": angles, "raw_cos2": raw,
                "raw_cos2_outside_count": 0}


def build(model: dict[str, Any]) -> HarmonicLinkerPhysicalMap:
    return HarmonicLinkerPhysicalMap(model)


__all__ = ["HarmonicLinkerPhysicalMap", "build", "LINKERS"]
