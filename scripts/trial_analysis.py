"""Linkage coordinates per recorded reaction, without assigning pooled outcomes."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from canonical.calculate_linkage_coordinates import (
    REFERENCE_PKA, SCENARIOS, SYSTEMS, solve_free_solution,
)
from hf_mol.data import PROCESSED_DATA, load_formulations, validate_fraction_closure
from hf_mol.exchange import fit_dai_site_exchange


def primary_constants() -> dict[str, float]:
    data = pd.read_csv(PROCESSED_DATA / "linker_exchange_site_equivalent.csv")
    return {
        linker: fit_dai_site_exchange(
            rows.x_carboxylate_over_formic_acid, rows.R_carboxylate_over_formate
        ).site_exchange_coefficient
        for linker, rows in data.loc[data.primary_fit].groupby("linker")
    }


def trials() -> pd.DataFrame:
    records = []
    for system in (*SYSTEMS, "BTC"):
        frame = load_formulations(system)
        if system != "BTC":
            validate_fraction_closure(frame)
        frame["system"] = system
        if frame.analysis_positive.dtype != bool:
            raise ValueError(f"Missing or invalid outcome in {system}")
        records.append(frame)
    frame = pd.concat(records, ignore_index=True)
    if frame.sample_id.isna().any() or not frame.sample_id.is_unique:
        raise ValueError("Each reaction record must have a unique sample ID")
    inputs = frame[["hf_mM", "linker_mM", "tea_mM", "formic_acid_M"]].to_numpy()
    if not np.isfinite(inputs).all() or (inputs < 0).any():
        raise ValueError("Check reaction-level concentrations")
    if (frame[["hf_mM", "linker_mM"]] == 0).any().any():
        raise ValueError("Hf and linker concentrations must be positive")
    return frame


def coordinates(frame: pd.DataFrame, constants: dict[str, float],
                scenario: dict) -> pd.DataFrame:
    """Return the original rows plus composition proxies (all concentrations in M)."""
    result = frame.copy().reset_index(drop=True)
    result["scenario"] = scenario["name"]
    result["sbu_fraction"] = scenario["sbu_fraction"]
    result["dmf_formate_M"] = scenario["dmf_formate_M"]
    result["site_Kex"] = result.system.map(constants)
    if not (result.site_Kex > 0).all():
        raise ValueError("No valid exchange coefficient for one or more linkers")
    result["nominal_hf6_supply_M"] = result.hf_mM / 6000
    result["requested_sbu_bound_formate_M"] = 2 * result.sbu_fraction * result.hf_mM / 1000
    net = (result.formic_acid_M + result.dmf_formate_M
           - result.requested_sbu_bound_formate_M)
    result["formate_deficit_M"] = (-net).clip(lower=0)
    result["formate_supply_limited"] = net <= 0
    result["formic_pool_after_sbu_M"] = net.clip(lower=0)
    free = pd.DataFrame([
        solve_free_solution(
            formic_pool_M=row.formic_pool_after_sbu_M,
            linker_total_M=row.linker_mM / 1000, tea_total_M=row.tea_mM / 1000,
            pka_formic=REFERENCE_PKA["formic_acid"],
            pka_linker_site=REFERENCE_PKA["linker_site"],
            pka_teah=REFERENCE_PKA["triethylammonium"],
        )
        for row in result.itertuples(index=False)
    ])
    # A shortfall gives no solution under the assumed capped-node demand.
    # Leave derived quantities blank, never assign a finite log(0) by flooring it.
    free.loc[result.formate_supply_limited, :] = np.nan
    result = pd.concat([result, free], axis=1)
    result["chi_loop"] = np.log10(result.free_hcooh_M / result.site_Kex)
    result["chi_L"] = result.chi_loop - np.log10(result.free_LCOOH_site_M)
    result["chi_SBU"] = result.chi_loop - np.log10(result.nominal_hf6_supply_M)
    result["coordinate_scope"] = np.where(
        result.system.eq("BTC"), "exploratory_BTC_record", "three_linker_comparison"
    )
    return result


def summaries(reference: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    comparative = reference.loc[reference.system.isin(SYSTEMS)]
    placed = comparative.loc[~comparative.formate_supply_limited]
    medians = placed.groupby(["system", "analysis_positive"], sort=False).agg(
        n=("sample_id", "size"), chi_L=("chi_L", "median"),
        chi_SBU=("chi_SBU", "median"), chi_loop=("chi_loop", "median"),
    ).reset_index()
    # Total added acid is defined even for trials with an empty calculated free pool.
    positive = comparative.loc[comparative.analysis_positive]
    windows = positive.groupby("system", sort=False).formic_acid_M.agg(
        n="size", min_M="min", q05_M=lambda v: v.quantile(0.05),
        q95_M=lambda v: v.quantile(0.95), max_M="max",
    ).reset_index()
    return medians, windows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "trials")
    parser.add_argument("--skip-dmf", action="store_true",
                        help="Skip the separate percentage-conversion and validation sweep")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data, constants = trials(), primary_constants()
    scenarios = pd.concat([coordinates(data, constants, sc) for sc in SCENARIOS],
                          ignore_index=True)
    reference = scenarios.loc[scenarios.scenario.eq("full_sbu_sink")]
    medians, windows = summaries(reference)
    tables = {"activity_scenarios": scenarios, "activity_coordinates": reference,
              "activity_medians": medians, "positive_formic_acid_windows": windows}
    if not args.skip_dmf:
        from trial_analysis_dmf import conversion_sweep
        tables.update(conversion_sweep(data))
    for name, frame in tables.items():
        frame.to_csv(args.output / f"{name}.csv", index=False, lineterminator="\n")
    if not args.no_plots:
        from trial_analysis_plots import plot_results
        plot_results(args.output, tables)
    print(medians.to_string(index=False))
    print(windows.to_string(index=False))
    print(f"Saved {len(tables)} trial-level tables to {args.output}")


if __name__ == "__main__":
    main()
