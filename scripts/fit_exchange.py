from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hf_mol.preassociation import fit_dai_exchange


def main() -> None:
    data = pd.read_csv(ROOT / "data" / "processed" / "linker_exchange_nmr.csv")
    report: dict[str, dict[str, float]] = {}
    for linker, subset in data.groupby("linker", sort=True):
        fit = fit_dai_exchange(
            subset["solution_linker_to_formic_acid_ratio"].to_numpy(float),
            subset["recovered_solid_linker_to_formic_acid_ratio"].to_numpy(float),
        )
        report[str(linker)] = fit.as_dict()

    output = ROOT / "outputs" / "exchange_fit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
