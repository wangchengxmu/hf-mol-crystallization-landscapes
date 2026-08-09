"""Mass-balance-aware recipe coordinates for the Hf-MOL campaigns.

This is an ideal-solution sensitivity model, not a measurement of activities.
It improves on total-concentration ratios in three specific ways:

1. TEA protonation is solved together with formic acid and the three linker
   carboxylic-acid sites.
2. The concentration of fully protonated free linker, H3L, is calculated from
   the molecular protonation-state distribution rather than approximated by
   the total linker concentration.
3. Formation of formate-capped Hf6 SBUs is represented as a stoichiometric
   formate sink.  Each Hf6 node contains 12 formates, so full conversion
   consumes 12[Hf6] = 2[Hf]total.  Because the actual SBU conversion and
   DMF-derived formate are unknown, results are reported for a bounded
   sensitivity family rather than as unique thermodynamic activities.
4. The forward single-site exchange coordinates are corrected by the
   ligand-specific site-level exchange constant: chi = log10(Q) - log10(Kex).
   The uptake fit already uses carboxylate/formate site equivalents, so its K
   value is used directly without a subsequent factor-of-three correction.

The aqueous 25 C pKa values are only a reference sensitivity calculation.
The experiments are composition-dependent DMF/water/formic-acid mixtures at
105 C, so activity coefficients and solvent/temperature pKa shifts remain
unmeasured model discrepancy.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
OUTPUT = ROOT / "outputs" / "linkage"
OUTPUT.mkdir(parents=True, exist_ok=True)

SYSTEMS = ("NTB", "BTB", "BBC")
EPS = 1.0e-15

REFERENCE_PKA = {
    "formic_acid": 3.75,
    "linker_site": 4.20,
    "triethylammonium": 10.75,
}

# Site-level constants for Hf6-F + LCOOH <=> Hf6-L + HCOOH.  The uptake fit
# uses site-equivalent x and R coordinates, so K is already on the
# one-benzoate/one-formate convention. The BBC value is the apparent
# coefficient from its monotonic low-loading uptake regime; the full six-point
# fit is retained separately as a sensitivity analysis.
EXCHANGE_CONSTANTS = {
    "NTB": {
        "site_Kex": 7.159215674712173,
        "status": "measured",
    },
    "BTB": {
        "site_Kex": 11.642870390584372,
        "status": "measured",
    },
    "BBC": {
        "site_Kex": 1.4627598547,
        "status": (
            "measured apparent coefficient from the monotonic low-loading "
            "BBC uptake regime"
        ),
    },
}

# The reference panel uses complete conversion of Hf to capped Hf6 SBUs and
# no assumed DMF-derived formate.  The full table also contains the bounding
# cases needed to show that the ultra-low-acid NTB point is censored by the
# unknown DMF source/SBU conversion rather than precisely located.
SCENARIOS = (
    {"name": "no_sbu_sink", "sbu_fraction": 0.0, "dmf_formate_M": 0.0},
    {"name": "half_sbu_sink", "sbu_fraction": 0.5, "dmf_formate_M": 0.0},
    {"name": "full_sbu_sink", "sbu_fraction": 1.0, "dmf_formate_M": 0.0},
    {"name": "full_sbu_plus_5mM_DMF", "sbu_fraction": 1.0, "dmf_formate_M": 0.005},
    {"name": "full_sbu_plus_10mM_DMF", "sbu_fraction": 1.0, "dmf_formate_M": 0.010},
    {"name": "full_sbu_plus_25mM_DMF", "sbu_fraction": 1.0, "dmf_formate_M": 0.025},
)


def load_unique_formulations(system: str) -> pd.DataFrame:
    frame = pd.read_csv(DATA / f"{system.lower()}_formulations.csv")
    frame["desired_row"] = frame["analysis_positive"].astype(int)
    grouped = (
        frame.groupby("formulation_group_id", as_index=False)
        .agg(
            water_mM=("water_mM", "first"),
            hf_mM=("hf_mM", "first"),
            linker_mM=("linker_mM", "first"),
            formic_acid_M=("formic_acid_M", "first"),
            tea_mM=("tea_mM", "first"),
            desired_fraction=("desired_row", "mean"),
            replicate_rows=("sample_id", "size"),
        )
        .reset_index(drop=True)
    )
    grouped["desired"] = (grouped["desired_fraction"] >= 0.5).astype(int)
    grouped["system"] = system
    return grouped


def solve_free_solution(
    *,
    formic_pool_M: float,
    linker_total_M: float,
    tea_total_M: float,
    pka_formic: float,
    pka_linker_site: float,
    pka_teah: float,
) -> dict[str, float]:
    """Solve the ideal charge balance for one formic acid and three L sites."""

    formic_total = max(float(formic_pool_M), 0.0)
    linker_total = max(float(linker_total_M), 0.0)
    tea_total = max(float(tea_total_M), 0.0)
    ka_formic = 10.0 ** (-pka_formic)
    ka_linker = 10.0 ** (-pka_linker_site)
    ka_teah = 10.0 ** (-pka_teah)
    kw = 1.0e-14

    def charge_balance(log10_h: float) -> float:
        h = 10.0**log10_h
        hydroxide = kw / h
        formate = formic_total * ka_formic / (ka_formic + h)
        linker_site_deprotonated = (
            3.0 * linker_total * ka_linker / (ka_linker + h)
        )
        teah = tea_total * h / (h + ka_teah)
        return (
            h
            + teah
            - hydroxide
            - formate
            - linker_site_deprotonated
        )

    log10_h = brentq(charge_balance, -20.0, 2.0)
    h = 10.0**log10_h
    alpha_formate = ka_formic / (ka_formic + h)
    alpha_linker_site = ka_linker / (ka_linker + h)
    alpha_teah = h / (h + ka_teah)

    hcooh = formic_total * (1.0 - alpha_formate)
    formate = formic_total * alpha_formate
    h3l = linker_total * (1.0 - alpha_linker_site) ** 3
    h2l = (
        linker_total
        * 3.0
        * alpha_linker_site
        * (1.0 - alpha_linker_site) ** 2
    )
    hl2 = (
        linker_total
        * 3.0
        * alpha_linker_site**2
        * (1.0 - alpha_linker_site)
    )
    l3 = linker_total * alpha_linker_site**3
    lcooh_sites = 3.0 * linker_total * (1.0 - alpha_linker_site)
    lcoo_sites = 3.0 * linker_total * alpha_linker_site

    return {
        "apparent_pH_aqueous_reference": -log10_h,
        "free_hcooh_M": hcooh,
        "free_formate_M": formate,
        "free_H3L_M": h3l,
        "free_H2L_M": h2l,
        "free_HL2_M": hl2,
        "free_L3_M": l3,
        "free_LCOOH_site_M": lcooh_sites,
        "free_LCOO_site_M": lcoo_sites,
        "free_TEA_M": tea_total * (1.0 - alpha_teah),
        "TEAH_M": tea_total * alpha_teah,
        "fraction_formate": alpha_formate,
        "fraction_linker_site_deprotonated": alpha_linker_site,
    }


def calculate_scenario(
    frame: pd.DataFrame,
    *,
    scenario_name: str,
    sbu_fraction: float,
    dmf_formate_M: float,
) -> pd.DataFrame:
    records: list[dict[str, float | str | bool]] = []
    for row in frame.itertuples(index=False):
        hf_total = float(row.hf_mM) / 1000.0
        linker_total = float(row.linker_mM) / 1000.0
        tea_total = float(row.tea_mM) / 1000.0
        formic_input = float(row.formic_acid_M) + float(dmf_formate_M)

        # Twelve formates per Hf6 equal two formate equivalents per total Hf.
        requested_bound_formate = 2.0 * float(sbu_fraction) * hf_total
        bound_formate = min(formic_input, requested_bound_formate)
        formic_pool = max(formic_input - bound_formate, 0.0)
        formate_limited = requested_bound_formate > formic_input + 1.0e-12

        # The nominal Hf6 supply is a recipe-scale precursor availability,
        # not a measured concentration of freely diffusing intact clusters.
        hf6_supply = max(hf_total / 6.0, EPS)
        speciation = solve_free_solution(
            formic_pool_M=formic_pool,
            linker_total_M=linker_total,
            tea_total_M=tea_total,
            pka_formic=REFERENCE_PKA["formic_acid"],
            pka_linker_site=REFERENCE_PKA["linker_site"],
            pka_teah=REFERENCE_PKA["triethylammonium"],
        )

        log_hcooh = np.log10(max(speciation["free_hcooh_M"], EPS))
        log_h3l = np.log10(max(speciation["free_H3L_M"], EPS))
        log_lcooh_site = np.log10(
            max(speciation["free_LCOOH_site_M"], EPS)
        )
        log_hf6 = np.log10(hf6_supply)
        exchange = EXCHANGE_CONSTANTS[str(row.system)]
        log_kex_site = np.log10(float(exchange["site_Kex"]))
        log_q_linker = log_hcooh - log_lcooh_site
        log_q_sbu = log_hcooh - log_hf6
        records.append(
            {
                **row._asdict(),
                "scenario": scenario_name,
                "sbu_fraction": float(sbu_fraction),
                "dmf_formate_M": float(dmf_formate_M),
                "requested_sbu_bound_formate_M": requested_bound_formate,
                "sbu_bound_formate_M": bound_formate,
                "formic_pool_after_sbu_M": formic_pool,
                "formate_supply_limited": bool(formate_limited),
                "nominal_hf6_supply_M": hf6_supply,
                **speciation,
                "log_a_hcooh": log_hcooh,
                "log_a_H3L": log_h3l,
                "log_a_LCOOH_site": log_lcooh_site,
                "log_a_hf6_supply": log_hf6,
                "site_Kex": float(exchange["site_Kex"]),
                "log10_site_Kex": log_kex_site,
                "site_Kex_status": str(exchange["status"]),
                # Orthogonal plotting coordinates used in Figure 4b.
                # Exchange competition is a single-site acid ratio.  The
                # anionic form differs only by log10(Ka_formic/Ka_linker)
                # under the same ideal speciation model.
                "exchange_log_hcooh_over_lcooh": (
                    log_hcooh - log_lcooh_site
                ),
                # Twelve formate sites per Hf6 equal two sites per total Hf;
                # three sites are supplied by each tritopic linker.
                "log_total_linker_sites_over_hf_sites": np.log10(
                    max(3.0 * linker_total / max(2.0 * hf_total, EPS), EPS)
                ),
                # K-corrected solution coordinates.  Larger chi means that Q
                # lies farther toward the HCOOH-containing side relative to
                # equilibrium and therefore that forward linker displacement
                # is less strongly driven under the concentration model.
                "chi_L": log_q_linker - log_kex_site,
                "chi_SBU": log_q_sbu - log_kex_site,
                "chi_loop": log_hcooh - log_kex_site,
                # Molecular H3L form retained as a sensitivity output.  It is
                # not the preferred single-linkage coordinate because one
                # connection consumes one carboxylic-acid site, not an entire
                # fully protonated tritopic molecule.
                "psi_first_molecule_activity": (
                    log_hcooh - log_h3l - log_hf6
                ),
                # Preferred single-linkage site coordinate for
                # Hf6-F + LCOOH <=> Hf6-L + HCOOH.
                "psi_first_activity": (
                    log_hcooh - log_lcooh_site - log_hf6
                ),
                # Stoichiometrically diluted per-network-edge coordinate,
                # using the protonated linker-carboxylate site activity.
                "psi_edge_activity": (
                    log_hcooh
                    - (1.0 / 3.0) * log_lcooh_site
                    - (1.0 / 6.0) * log_hf6
                ),
                "psi_site_activity": (
                    log_hcooh - log_lcooh_site - log_hf6
                ),
            }
        )
    return pd.DataFrame.from_records(records)


def summarize_domains(all_scenarios: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (system, scenario), subset in all_scenarios.groupby(
        ["system", "scenario"]
    ):
        for desired in (0, 1):
            selected = subset.loc[subset["desired"].eq(desired)]
            if selected.empty:
                continue
            rows.append(
                {
                    "system": system,
                    "scenario": scenario,
                    "desired": desired,
                    "n": len(selected),
                    "psi_first_min": selected["psi_first_activity"].min(),
                    "psi_first_q10": selected["psi_first_activity"].quantile(0.1),
                    "psi_first_median": selected[
                        "psi_first_activity"
                    ].median(),
                    "psi_first_q90": selected["psi_first_activity"].quantile(0.9),
                    "psi_first_max": selected["psi_first_activity"].max(),
                    "total_formic_min_M": selected["formic_acid_M"].min(),
                    "total_formic_max_M": selected["formic_acid_M"].max(),
                    "formate_limited_fraction": selected[
                        "formate_supply_limited"
                    ].mean(),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    base = pd.concat(
        [load_unique_formulations(system) for system in SYSTEMS],
        ignore_index=True,
    )
    tables = [
        calculate_scenario(
            base,
            scenario_name=scenario["name"],
            sbu_fraction=scenario["sbu_fraction"],
            dmf_formate_M=scenario["dmf_formate_M"],
        )
        for scenario in SCENARIOS
    ]
    all_scenarios = pd.concat(tables, ignore_index=True)
    reference = all_scenarios.loc[
        all_scenarios["scenario"].eq("full_sbu_sink")
    ].copy()
    all_scenarios.to_csv(
        OUTPUT / "activity_coordinate_sensitivity_scenarios.csv",
        index=False,
        lineterminator="\n",
    )
    reference.to_csv(
        OUTPUT / "activity_coordinate_reference_formulations.csv",
        index=False,
        lineterminator="\n",
    )
    summary = summarize_domains(all_scenarios)
    summary.to_csv(
        OUTPUT / "activity_coordinate_domain_summary.csv",
        index=False,
        lineterminator="\n",
    )
    metadata = {
        "reference_pKa": REFERENCE_PKA,
        "scenarios": list(SCENARIOS),
        "activity_standard_state": "c / 1 M; ideal-solution concentration proxy",
        "formate_sink": (
            "12 formates per Hf6 SBU, equivalent to two formates per total Hf"
        ),
        "exchange_constants": EXCHANGE_CONSTANTS,
        "coordinate_sign": (
            "chi = log10(Q) - log10(Kex) for the forward displacement "
            "Hf6-F + LCOOH <=> Hf6-L + HCOOH; larger chi means weaker "
            "forward linkage driving force and greater exchange reversibility"
        ),
        "limitations": [
            "Actual Hf6 conversion and free intact-cluster activity are unmeasured.",
            "DMF-derived formate is unknown and dominates the uncertainty at the ultra-low-acid NTB point.",
            "Aqueous 25 C pKa values do not describe the 105 C mixed-solvent activities quantitatively.",
            "Hf hydrolysis, chloride, ion pairing, sequential linker pKa values, and activity coefficients are omitted.",
            "The coordinates omit condensed- or tethered-state activity ratios and are therefore concentration-based solution coordinates rather than complete reaction free energies.",
            "The BBC reference coordinate uses K_site,app=1.4628 from the monotonic low-loading regime. The all-six-point fit gives 3.2873 but is degraded by nonmonotonic higher-loading measurements.",
        ],
        "bbc_all_six_point_sensitivity_K_site_app": 3.2873,
    }
    (OUTPUT / "activity_coordinate_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print(OUTPUT.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
