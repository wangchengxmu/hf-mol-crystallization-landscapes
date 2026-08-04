from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hf_mol.exchange import dai_site_response, fit_dai_site_exchange


def main() -> None:
    data = pd.read_csv(
        ROOT / "data" / "processed" / "linker_exchange_site_equivalent.csv"
    )
    report: dict[str, object] = {
        "x_definition": "x=3*C_linker/C_HCOOH",
        "R_definition": "R=I_linker/(2*I_HCOO)",
        "fit_equation": "R=f*K*x/[1+(1-f)*K*x]",
        "K_convention": "single benzoate/formate site; no division by three",
    }
    predictions: list[pd.DataFrame] = []
    for linker, subset in data.groupby("linker", sort=True):
        fit = fit_dai_site_exchange(
            subset["x_carboxylate_over_formic_acid"].to_numpy(float),
            subset["R_carboxylate_over_formate"].to_numpy(float),
        )
        report[str(linker)] = {
            "f": fit.accessible_fraction,
            "f_standard_error": fit.accessible_fraction_standard_error,
            "K": fit.site_exchange_coefficient,
            "K_standard_error": fit.site_exchange_coefficient_standard_error,
            "residual_sum_squares": fit.residual_sum_squares,
            "R_squared": fit.r_squared,
            "root_mean_square_error": fit.root_mean_square_error,
        }
        fitted = subset.copy()
        fitted["predicted_R"] = dai_site_response(
            fitted["x_carboxylate_over_formic_acid"].to_numpy(float),
            fit.accessible_fraction,
            fit.site_exchange_coefficient,
        )
        fitted["residual_R"] = (
            fitted["R_carboxylate_over_formate"] - fitted["predicted_R"]
        )
        predictions.append(fitted)

    output = ROOT / "outputs" / "exchange" / "exchange_fit_parameters.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pd.concat(predictions, ignore_index=True).to_csv(
        output.parent / "exchange_fit_source_and_predictions.csv", index=False
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
