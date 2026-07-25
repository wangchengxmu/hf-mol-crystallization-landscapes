from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class ExchangeFit:
    accessible_fraction: float
    molecular_exchange_coefficient: float
    site_exchange_coefficient: float
    r_squared: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def dai_exchange_response(
    solution_linker_to_formic_acid_ratio: np.ndarray,
    accessible_fraction: float,
    molecular_exchange_coefficient: float,
) -> np.ndarray:
    """Evaluate the two-parameter Dai competitive-exchange equation."""
    ratio = np.asarray(solution_linker_to_formic_acid_ratio, dtype=float)
    numerator = accessible_fraction * molecular_exchange_coefficient * ratio
    denominator = (
        1.0
        + (1.0 - accessible_fraction)
        * molecular_exchange_coefficient
        * ratio
    )
    return numerator / denominator


def fit_dai_exchange(
    solution_ratio: np.ndarray,
    recovered_solid_ratio: np.ndarray,
) -> ExchangeFit:
    """Fit the physical Dai model with 0 < accessible fraction < 1 and K > 0."""
    x = np.asarray(solution_ratio, dtype=float)
    y = np.asarray(recovered_solid_ratio, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 3:
        raise ValueError("Exchange inputs must be matched one-dimensional arrays")
    if np.any(x <= 0) or np.any(y < 0):
        raise ValueError("Exchange ratios must be non-negative and x must be positive")

    def unpack(parameters: np.ndarray) -> tuple[float, float]:
        accessible = 1.0 / (1.0 + np.exp(-parameters[0]))
        coefficient = np.exp(parameters[1])
        return float(accessible), float(coefficient)

    def residuals(parameters: np.ndarray) -> np.ndarray:
        accessible, coefficient = unpack(parameters)
        return y - dai_exchange_response(x, accessible, coefficient)

    initial = np.asarray(
        [
            np.log(0.23 / (1.0 - 0.23)),
            np.log(18.0),
        ],
        dtype=float,
    )
    result = least_squares(
        residuals,
        initial,
        method="trf",
        xtol=1e-13,
        ftol=1e-13,
        gtol=1e-13,
        max_nfev=20_000,
    )
    if not result.success:
        raise RuntimeError(f"Dai exchange fit failed: {result.message}")

    accessible, coefficient = unpack(result.x)
    predicted = dai_exchange_response(x, accessible, coefficient)
    residual_sum = float(np.sum((y - predicted) ** 2))
    total_sum = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - residual_sum / total_sum
    return ExchangeFit(
        accessible_fraction=accessible,
        molecular_exchange_coefficient=coefficient,
        site_exchange_coefficient=coefficient / 3.0,
        r_squared=r_squared,
    )


def calculated_site_occupancy(
    hf_mM: np.ndarray,
    linker_mM: np.ndarray,
    formic_acid_M: np.ndarray,
    molecular_exchange_coefficient: float,
) -> np.ndarray:
    """Calculate linker occupancy of the 12 exchangeable sites on each Hf6 cluster.

    The Hf6-cluster concentration is [Hf]/6, so the concentration of twelve
    exchangeable sites is 2[Hf]. The bound-linker concentration is obtained from
    mass balance for linker-for-formate exchange without fitting PXRD labels.
    """
    hf = np.asarray(hf_mM, dtype=float)
    linker = np.asarray(linker_mM, dtype=float)
    acid = 1_000.0 * np.asarray(formic_acid_M, dtype=float)
    hf, linker, acid = np.broadcast_arrays(hf, linker, acid)
    if np.any(hf < 0) or np.any(linker < 0) or np.any(acid < 0):
        raise ValueError("Nominal reagent concentrations must be non-negative")
    if molecular_exchange_coefficient <= 0:
        raise ValueError("The exchange coefficient must be positive")

    total_sites = 2.0 * hf
    q = float(molecular_exchange_coefficient)
    quadratic_a = 1.0 - q
    quadratic_b = acid + q * (total_sites + linker)
    quadratic_c = q * total_sites * linker
    discriminant = np.maximum(
        quadratic_b**2 + 4.0 * quadratic_a * quadratic_c,
        0.0,
    )
    denominator = quadratic_b + np.sqrt(discriminant)
    bound = np.divide(
        2.0 * quadratic_c,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    bound = np.clip(bound, 0.0, np.minimum(total_sites, linker))
    return np.divide(
        bound,
        total_sites,
        out=np.zeros_like(bound),
        where=total_sites > 0,
    )
