from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hf_mol.exchange import dai_site_response, fit_dai_site_exchange


def boolean_values(values: pd.Series) -> np.ndarray:
    return values.astype(str).str.lower().isin({"true", "1", "yes"}).to_numpy()


def leave_one_out_metrics(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    predictions = np.empty_like(y, dtype=float)
    for index in range(len(y)):
        keep = np.arange(len(y)) != index
        fit = fit_dai_site_exchange(x[keep], y[keep])
        predictions[index] = dai_site_response(
            np.asarray([x[index]]),
            fit.accessible_fraction,
            fit.site_exchange_coefficient,
        )[0]
    press = float(np.sum((y - predictions) ** 2))
    total = float(np.sum((y - np.mean(y)) ** 2))
    q_squared = 1.0 - press / total
    molecular_rmse = float(np.sqrt(press / len(y)) / 3.0)
    return q_squared, molecular_rmse


def fit_report(subset: pd.DataFrame, data_source: str) -> tuple[dict[str, object], pd.DataFrame]:
    x = subset["x_carboxylate_over_formic_acid"].to_numpy(float)
    y = subset["R_carboxylate_over_formate"].to_numpy(float)
    fit = fit_dai_site_exchange(x, y)
    q_squared, loo_molecular_rmse = leave_one_out_metrics(x, y)
    critical = float(t.ppf(0.975, df=len(subset) - 2))
    f_low = max(0.0, fit.accessible_fraction - critical * fit.accessible_fraction_standard_error)
    f_high = min(1.0, fit.accessible_fraction + critical * fit.accessible_fraction_standard_error)
    k_low = max(0.0, fit.site_exchange_coefficient - critical * fit.site_exchange_coefficient_standard_error)
    k_high = fit.site_exchange_coefficient + critical * fit.site_exchange_coefficient_standard_error
    report = {
        "linker": str(subset["linker"].iloc[0]),
        "data_source": data_source,
        "n": int(len(subset)),
        "accessible_fraction": fit.accessible_fraction,
        "accessible_fraction_standard_error": fit.accessible_fraction_standard_error,
        "accessible_fraction_ci95_low": f_low,
        "accessible_fraction_ci95_high": f_high,
        "site_exchange_coefficient": fit.site_exchange_coefficient,
        "site_exchange_coefficient_standard_error": fit.site_exchange_coefficient_standard_error,
        "site_exchange_coefficient_ci95_low": k_low,
        "site_exchange_coefficient_ci95_high": k_high,
        "parameter_correlation": fit.parameter_correlation,
        "residual_sum_squares": fit.residual_sum_squares,
        "r_squared": fit.r_squared,
        "site_ratio_rmse": fit.root_mean_square_error,
        "molecular_ratio_rmse": fit.root_mean_square_error / 3.0,
        "loo_q_squared": q_squared,
        "loo_molecular_ratio_rmse": loo_molecular_rmse,
    }
    predicted = subset.copy()
    predicted["data_source"] = data_source
    predicted["predicted_R_carboxylate_over_formate"] = dai_site_response(
        x, fit.accessible_fraction, fit.site_exchange_coefficient
    )
    predicted["residual_R_carboxylate_over_formate"] = (
        y - predicted["predicted_R_carboxylate_over_formate"]
    )
    return report, predicted


def main() -> None:
    data = pd.read_csv(ROOT / "data" / "processed" / "linker_exchange_site_equivalent.csv")
    fit_specs = [
        ("NTB", "reported_all", data["linker"].eq("NTB")),
        ("BTB", "reported_all", data["linker"].eq("BTB")),
        ("BTC", "reported_all", data["linker"].eq("BTC")),
        (
            "BBC_low",
            "reported_low_loading",
            data["linker"].eq("BBC") & boolean_values(data["primary_fit"]),
        ),
        ("BBC_all", "reported_all", data["linker"].eq("BBC")),
    ]
    fits: dict[str, object] = {}
    predictions: list[pd.DataFrame] = []
    for fit_key, source, selector in fit_specs:
        fit, predicted = fit_report(data.loc[selector].copy(), source)
        fits[fit_key] = fit
        predicted.insert(0, "fit_key", fit_key)
        predictions.append(predicted)

    report = {
        "model": "R = f K_site,app x / [1 + (1-f) K_site,app x]",
        "x_definition": "x = 3 C_linker / C_HCOOH",
        "R_definition": "recovered benzoate/formate site-equivalent ratio",
        "K_convention": "single benzoate/formate site; no division by three",
        "primary_BBC_definition": (
            "monotonic low-loading domain, molecular linker/FA <= 0.667"
        ),
        "fits": fits,
    }
    output = ROOT / "outputs" / "exchange"
    output.mkdir(parents=True, exist_ok=True)
    (output / "exchange_fit_parameters.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    pd.concat(predictions, ignore_index=True).to_csv(
        output / "exchange_fit_source_and_predictions.csv", index=False
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
