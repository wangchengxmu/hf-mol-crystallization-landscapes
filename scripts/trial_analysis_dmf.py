"""Sensitivity to a fractional conversion of DMF, separate from capped-node chi."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from canonical.calculate_linkage_coordinates import SYSTEMS, solve_free_solution
from hf_mol.data import FRACTION_COLUMNS

CONVERSIONS = (0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2e-2)
NEAT_DMF_M = 944.0 / 73.095  # g/L divided by g/mol


def inputs(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.loc[frame.system.isin(SYSTEMS)].copy().reset_index(drop=True)
    data["formulation_key"] = data[FRACTION_COLUMNS].round(9).astype(str).agg("|".join, axis=1)
    groups = data.groupby(["system", "formulation_key"])
    data["formulation_weight"] = 1.0 / groups.sample_id.transform("size")
    data["initial_dmf_M"] = NEAT_DMF_M * (data.hf_fraction + data.linker_fraction
                                           + data.tea_fraction)
    data["sbu_site_capacity_M"] = 2.0 * data.hf_mM / 1000
    data["conversion_percent_to_supply_sites"] = (
        100 * (data.sbu_site_capacity_M - data.formic_acid_M).clip(lower=0)
        / data.initial_dmf_M
    )
    return data


def proxy_models(ntb: pd.DataFrame) -> dict[str, np.ndarray]:
    baseline = np.log10(np.column_stack([ntb.linker_mM,
                                        ntb.formic_acid_M / ntb.sbu_site_capacity_M]))
    dmf = np.log10(ntb.initial_dmf_M)
    hydrolysis = np.log10(ntb.initial_dmf_M * ntb.formic_acid_M * ntb.water_fraction)
    return {
        "baseline_linker_plus_added_acid_per_hf": baseline,
        "baseline_plus_initial_dmf": np.column_stack([baseline, dmf]),
        "baseline_plus_water": np.column_stack([baseline, ntb.water_fraction]),
        "baseline_plus_dmf_and_water": np.column_stack([baseline, dmf, ntb.water_fraction]),
        "baseline_plus_acid_water_dmf_proxy": np.column_stack([baseline, hydrolysis]),
        "all_absolute_inputs": np.log10(ntb[[
            "water_mM", "hf_mM", "linker_mM", "formic_acid_M", "tea_mM",
        ]].to_numpy()),
    }


def split_table(ntb: pd.DataFrame, seeds: range) -> pd.DataFrame:
    """Each row gives a sample's held-out fold, with the same splits for every model."""
    table = ntb[["sample_id", "formulation_key", "formulation_weight"]].copy()
    for seed in seeds:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        fold = np.full(len(ntb), -1)
        for index, (_, test) in enumerate(splitter.split(
            ntb, ntb.analysis_positive.astype(int), groups=ntb.formulation_key
        )):
            fold[test] = index
        if (fold < 0).any():
            raise ValueError("Missing validation prediction")
        table[f"seed_{seed}"] = fold
    return table


def repeated_auc(ntb: pd.DataFrame, features: np.ndarray,
                 splits: pd.DataFrame, seeds: range) -> list[float]:
    y = ntb.analysis_positive.to_numpy(int)
    weight = ntb.formulation_weight.to_numpy()
    scores = []
    for seed in seeds:
        fold = splits[f"seed_{seed}"].to_numpy()
        prediction = np.full(len(y), np.nan)
        for k in range(5):
            train = fold != k
            scale = StandardScaler().fit(features[train], sample_weight=weight[train])
            model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=20_000)
            model.fit(scale.transform(features[train]), y[train], sample_weight=weight[train])
            prediction[~train] = model.decision_function(scale.transform(features[~train]))
        scores.append(roc_auc_score(y, prediction, sample_weight=weight))
    return scores


def converted(data: pd.DataFrame, conversion: float) -> pd.DataFrame:
    """Assume retained DMA and formate in equal amounts; no node sink in this test."""
    derived = data.initial_dmf_M * conversion
    out = data[["system", "sample_id", "formic_acid_M", "initial_dmf_M",
                "sbu_site_capacity_M", "conversion_percent_to_supply_sites",
                "formulation_key", "formulation_weight", "analysis_positive"]].copy()
    out["assumed_dmf_conversion_fraction"] = conversion
    out["dmf_derived_formate_M"] = derived
    out["effective_base_total_M"] = data.tea_mM / 1000 + derived
    out["effective_total_formate_M"] = data.formic_acid_M + derived
    out["dmf_fraction_of_effective_formate"] = derived / out.effective_total_formate_M
    out["demand_over_formate"] = data.sbu_site_capacity_M / out.effective_total_formate_M
    free = pd.DataFrame([
        solve_free_solution(formic_pool_M=f, linker_total_M=l / 1000,
                            tea_total_M=b, pka_formic=3.739, pka_linker_site=4.201,
                            pka_teah=10.75)
        for f, l, b in zip(out.effective_total_formate_M, data.linker_mM,
                           out.effective_base_total_M)
    ], index=out.index)
    return out.join(free[["free_formate_M", "free_LCOO_site_M"]])


def conversion_sweep(frame: pd.DataFrame, seeds: range = range(30)) -> dict[str, pd.DataFrame]:
    data = inputs(frame)
    ntb = data.loc[data.system.eq("NTB")]
    splits = split_table(ntb, seeds)
    sweeps, trials, proxy, repeats = [], [], [], []

    def record(name: str, features: np.ndarray, conversion: float | None = None):
        scores = repeated_auc(ntb, features, splits, seeds)
        repeats.extend({"feature_set": name, "assumed_dmf_conversion_fraction": conversion,
                        "repeat_seed": seed, "weighted_oof_roc_auc": score}
                       for seed, score in zip(seeds, scores))
        return scores

    with threadpool_limits(limits=1):
        for name, features in proxy_models(ntb).items():
            values = record(name, features)
            proxy.append({"feature_set": name, "n_repeats": len(values),
                          "weighted_oof_auc_median": np.median(values),
                          "weighted_oof_auc_q025": np.quantile(values, 0.025),
                          "weighted_oof_auc_q975": np.quantile(values, 0.975)})
        for conversion in CONVERSIONS:
            table = converted(data, conversion)
            trials.append(table)
            for system, sub in table.groupby("system", sort=False):
                unique = sub.drop_duplicates("formulation_key")
                acid_score = -np.log10(sub.effective_total_formate_M / sub.sbu_site_capacity_M)
                row = {
                    "system": system, "assumed_dmf_conversion_fraction": conversion,
                    "assumed_dmf_conversion_percent": 100 * conversion,
                    "median_dmf_derived_formate_mM": 1000 * unique.dmf_derived_formate_M.median(),
                    "acid_per_hf_descriptive_auc": roc_auc_score(
                        sub.analysis_positive, acid_score, sample_weight=sub.formulation_weight),
                    "maximum_sbu_capacity_over_effective_formate": unique.demand_over_formate.max(),
                    "median_sbu_capacity_over_effective_formate": unique.demand_over_formate.median(),
                }
                if system == "NTB":
                    ratio = np.log10(sub.free_LCOO_site_M / sub.free_formate_M).to_numpy()
                    concentration = np.log10(sub.free_LCOO_site_M)
                    for name, x in (
                        ("free_anion_ratio", ratio[:, None]),
                        ("free_anion_ratio_plus_free_linker", np.column_stack([ratio, concentration])),
                    ):
                        row[f"{name}_oof_auc_median"] = np.median(record(name, x, conversion))
                sweeps.append(row)
    return {
        "dmf_formate_background_sensitivity": pd.DataFrame(sweeps),
        "dmf_scenarios": pd.concat(trials, ignore_index=True),
        "dmf_ntb_proxy_grouped_cv_summary": pd.DataFrame(proxy),
        "dmf_ntb_cv_repeats": pd.DataFrame(repeats),
        "dmf_ntb_folds": splits,
    }
