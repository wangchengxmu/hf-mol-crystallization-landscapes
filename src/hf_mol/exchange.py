from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import curve_fit


@dataclass(frozen=True)
class ExchangeFit:
    accessible_fraction: float
    accessible_fraction_standard_error: float
    site_exchange_coefficient: float
    site_exchange_coefficient_standard_error: float
    residual_sum_squares: float
    r_squared: float
    root_mean_square_error: float
    parameter_correlation: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def dai_site_response(
    site_equivalent_ratio: np.ndarray,
    accessible_fraction: float,
    site_exchange_coefficient: float,
) -> np.ndarray:
    """Evaluate the site-equivalent Dai uptake equation.

    The independent variable is ``x = 3 C_linker / C_HCOOH`` and the response
    is the recovered benzoate/formate site ratio. For NTB and BTB this ratio
    reduces to ``I_linker / (2 I_HCOO)`` for the resolved six-proton linker
    signal. The corresponding resolved regions and proton counts are used for
    BTC and BBC. Consequently, the fitted coefficient is already defined per
    benzoate/formate site and must not be divided by three after fitting.
    """
    x = np.asarray(site_equivalent_ratio, dtype=float)
    f = float(accessible_fraction)
    k = float(site_exchange_coefficient)
    return f * k * x / (1.0 + (1.0 - f) * k * x)


def fit_dai_site_exchange(
    site_equivalent_ratio: np.ndarray,
    recovered_site_ratio: np.ndarray,
) -> ExchangeFit:
    """Fit the two-parameter Dai equation with ``0 < f < 1`` and ``K > 0``."""
    x = np.asarray(site_equivalent_ratio, dtype=float)
    y = np.asarray(recovered_site_ratio, dtype=float)
    if x.ndim != 1 or y.shape != x.shape or len(x) < 3:
        raise ValueError("Exchange inputs must be matched one-dimensional arrays")
    if np.any(x <= 0) or np.any(y < 0):
        raise ValueError("Exchange ratios must be non-negative and x must be positive")

    parameters, covariance = curve_fit(
        dai_site_response,
        x,
        y,
        p0=(0.47, 9.0),
        bounds=((1.0e-10, 1.0e-10), (1.0 - 1.0e-10, 1.0e4)),
        maxfev=100_000,
    )
    predicted = dai_site_response(x, *parameters)
    residual_sum_squares = float(np.sum((y - predicted) ** 2))
    total_sum_squares = float(np.sum((y - np.mean(y)) ** 2))
    standard_errors = np.sqrt(np.diag(covariance))
    denominator = float(np.sqrt(covariance[0, 0] * covariance[1, 1]))
    correlation = float(covariance[0, 1] / denominator) if denominator else np.nan
    return ExchangeFit(
        accessible_fraction=float(parameters[0]),
        accessible_fraction_standard_error=float(standard_errors[0]),
        site_exchange_coefficient=float(parameters[1]),
        site_exchange_coefficient_standard_error=float(standard_errors[1]),
        residual_sum_squares=residual_sum_squares,
        r_squared=1.0 - residual_sum_squares / total_sum_squares,
        root_mean_square_error=float(np.sqrt(residual_sum_squares / y.size)),
        parameter_correlation=correlation,
    )
