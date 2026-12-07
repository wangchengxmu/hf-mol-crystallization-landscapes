"""Tune the bounded NTB acute-orientation residual diagnostic.

This is a retrospective, read-only model comparison.  It rebuilds the same
kernel system for a small scale/noise grid from cached training ``X/Y`` values,
selects using only R44/R45 low-energy arm-0 holdouts, and evaluates the chosen
parameters on R44--R47.  No DFT, cluster, canonical state, or successful
calculation is touched.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

import angular_orientation_residual_v1_20261129 as candidate
import equivariant_angle_residual_20261120 as base
from ntb_ring_candidate_v1_20261126 import ring_map


HERE = Path(__file__).resolve().parent
DIAGNOSTIC = "ntb_orientation_fix_20261129_v1"
DIAGNOSTIC_SHA = "a9d075193930fede3d5a4f453b863df92d9c5df708e776f43de2905ea72ab57d"
CURRENT = "refit_r47_complete_recheck_20261129_user01"
CURRENT_SHA = "a748b184f2c650a095c7f9f75b3c500a42aa802c1b0e01fe9570147e7b2ff247"
RT = 0.00198720425864083 * 378.15
SCALES = (0.35, 0.5, 0.65, 0.85, 1.1)
NOISES = (0.003, 0.01, 0.03, 0.1, 0.3)
CASES = ("R44", "R45", "R46", "R47")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_bytes())


def metrics(error):
    x = np.asarray(error, float).ravel()
    if len(x) == 0:
        return None
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite test errors")
    return {"n": int(len(x)), "rmse_deg": float(np.sqrt(np.mean(x * x))),
            "p95_abs_deg": float(np.percentile(np.abs(x), 95)),
            "max_abs_deg": float(np.max(np.abs(x))), "bias_deg": float(np.mean(x))}


def in_band(theta):
    theta = np.asarray(theta, float)
    return (theta >= 46.4) & (theta <= 56.4)


def rebuild_parameters(model: dict, scale: float, noise: float) -> dict:
    """Re-solve the cached GP system without changing training ``X/Y``."""
    if scale <= 0 or not np.isfinite(scale) or noise <= 0 or not np.isfinite(noise):
        raise ValueError("scale and noise must be finite and positive")
    out = copy.deepcopy(model)
    X = np.asarray(model.get("train_X"), float)
    y = np.asarray(model.get("train_y"), float)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(X) == 0 or len(X) % 3:
        raise ValueError("cached candidate model has malformed training arrays")
    kernel = base._mirror_even_kernel(X, X, float(scale))
    system = kernel + float(noise) ** 2 * np.eye(len(X), dtype=float)
    try:
        alpha = np.linalg.solve(system, y)
    except np.linalg.LinAlgError as exc:
        raise ValueError("cached kernel system could not be solved") from exc
    if not np.isfinite(alpha).all():
        raise ValueError("cached kernel solve produced nonfinite coefficients")
    out.update({"scale": float(scale), "noise": float(noise), "alpha": alpha.tolist(),
                "tuning_status": "retrospective_grid_rebuild",
                "training_arrays_unchanged": True})
    # Validate the public prediction path before returning the rebuilt model.
    candidate._validate_model(out)
    return out


def _load_csv_rows():
    rows = []
    with (HERE / DIAGNOSTIC / "pointwise.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append({"round": row["round"], "job": row["job"], "role": row["role"],
                         "arm": int(row["arm"]), "energy_kcal_mol": float(row["energy_kcal_mol"]),
                         "low_energy": row["low_energy"].lower() == "true",
                         "actual_deg": float(row["actual_deg"]),
                         "physical_deg": float(row["physical_deg"])})
    if len(rows) != 4 * 14 * 3 or {r["round"] for r in rows} != set(CASES):
        raise ValueError("Diagnostic pointwise table is incomplete")
    return rows


def _load_case_data(current_rows, csv_rows, label):
    by_id = {r["id"]: r for r in current_rows}
    grouped = {}
    for row in csv_rows:
        if row["round"] == label:
            grouped.setdefault(row["job"], {})[row["arm"]] = row
    if len(grouped) != 14 or any(set(v) != {0, 1, 2} for v in grouped.values()):
        raise ValueError(f"{label} pointwise jobs/arms are incomplete")
    jobs = sorted(grouped)
    if any(j not in by_id for j in jobs):
        raise ValueError(f"{label} holdout ID is absent from current460 training_data")
    q = np.asarray([by_id[j]["q"] for j in jobs], float)
    actual = np.asarray([[grouped[j][a]["actual_deg"] for a in range(3)] for j in jobs], float)
    physical = np.asarray([[grouped[j][a]["physical_deg"] for a in range(3)] for j in jobs], float)
    energy = np.asarray([grouped[j][0]["energy_kcal_mol"] for j in jobs], float)
    low = np.asarray([grouped[j][0]["low_energy"] for j in jobs], bool)
    roles = [grouped[j][0]["role"] for j in jobs]
    return {"jobs": jobs, "q": q, "actual": actual, "physical": physical,
            "base_cos2": np.cos(np.deg2rad(physical)) ** 2,
            "energy": energy, "low": low, "roles": roles}


def _case_result(model, case):
    result = candidate.predict(model, ring_map(case["q"]), case["base_cos2"], return_raw=True)
    pred = np.asarray(result["angles_deg"], float)
    raw = np.asarray(result["raw_cos2"], float)
    if not np.isfinite(pred).all() or not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1)):
        raise ValueError("Rebuilt model produced a nonphysical result")
    out = {"test_count": int(len(pred)), "candidate_invalid_conformations": int(np.any((raw < 0) | (raw > 1), axis=1).sum()),
           "metrics": {}}
    for name, mask in (("all", np.ones(len(pred), dtype=bool)), ("observed_le_4RT", case["low"])):
        out["metrics"][name] = {
            "arm0": metrics((pred - case["actual"])[mask, 0]),
            "allarms": metrics((pred - case["actual"])[mask]),
            "band_mismatches_arm0": int(np.sum(in_band(pred[mask, 0]) != in_band(case["actual"][mask, 0])))
        }
    return out, pred, raw, np.asarray(result["unfolded_angles_deg"], float)


def run(out: str):
    dest = HERE / out
    if dest.parent != HERE or dest.exists():
        raise ValueError("Use a new direct-child output directory")
    diagnostic_manifest_path = HERE / DIAGNOSTIC / "manifest.json"
    if sha(diagnostic_manifest_path) != DIAGNOSTIC_SHA:
        raise ValueError("Original orientation-fix diagnostic manifest changed")
    diagnostic_manifest = read_json(diagnostic_manifest_path)
    current_manifest_path = HERE / CURRENT / "snapshot_manifest.json"
    if sha(current_manifest_path) != CURRENT_SHA:
        raise ValueError("Current460 snapshot manifest changed")
    current_rows = read_json(HERE / CURRENT / "training_data.json")
    if len(current_rows) != 650 or sum(r.get("linker") == "NTB" for r in current_rows) != 460:
        raise ValueError("Current full refit is not the expected NTB460 snapshot")
    csv_rows = _load_csv_rows()
    cases = {label: _load_case_data(current_rows, csv_rows, label) for label in CASES}
    dest.mkdir()

    source_names = [Path(__file__).name, "angular_orientation_residual_v1_20261129.py",
                    "equivariant_angle_residual_20261120.py", "ntb_ring_candidate_v1_20261126.py"]
    source_pins = {name: sha(HERE / name) for name in source_names}
    input_pins = {
        f"{DIAGNOSTIC}/manifest.json": DIAGNOSTIC_SHA,
        f"{DIAGNOSTIC}/NTB460_candidate.json": diagnostic_manifest["payloads"]["NTB460_candidate.json"],
        f"{DIAGNOSTIC}/pointwise.csv": diagnostic_manifest["payloads"]["pointwise.csv"],
        f"{CURRENT}/snapshot_manifest.json": CURRENT_SHA,
        f"{CURRENT}/training_data.json": sha(HERE / CURRENT / "training_data.json"),
    }
    for path, digest in input_pins.items():
        if sha(HERE / path) != digest:
            raise ValueError("Input changed: " + path)

    def save(name, value):
        (dest / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Candidate models and cached training arrays for the four historical fits.
    models = {label: read_json(HERE / DIAGNOSTIC / f"{label}_candidate.json") for label in CASES}
    for label, model in models.items():
        if model.get("candidate_status") != "diagnostic_only_unselected_no_gate_credit":
            raise ValueError(f"{label} candidate status changed")

    save("run_intent.json", {"started_utc": datetime.now(timezone.utc).isoformat(),
                              "source_pins": source_pins, "input_pins": input_pins,
                              "diagnostic_manifest_sha256": DIAGNOSTIC_SHA,
                              "current_snapshot": CURRENT, "current_snapshot_manifest_sha256": CURRENT_SHA,
                              "scales": list(SCALES), "noise_degrees": list(NOISES),
                              "selection_rule": "minimum pooled R44/R45 low-energy arm0 MSE; deterministic scale/noise order tie-break",
                              "retrospective_diagnostic": True, "scientific_acceptance": False,
                              "model_adoption": False, "prospective_gate_credit": False})

    grid = []
    for scale_index, scale in enumerate(SCALES):
        for noise_index, noise in enumerate(NOISES):
            case_reports = {}
            pooled_sq = []
            for label in CASES:
                rebuilt = rebuild_parameters(models[label], scale, noise)
                report, pred, raw, unfolded = _case_result(rebuilt, cases[label])
                report["scale"] = float(scale); report["noise_degrees"] = float(noise)
                case_reports[label] = report
                if label in {"R44", "R45"}:
                    mask = cases[label]["low"]
                    pooled_sq.extend(((pred[mask, 0] - cases[label]["actual"][mask, 0]) ** 2).tolist())
            pooled_mse = float(np.mean(pooled_sq))
            grid.append({"scale": float(scale), "noise_degrees": float(noise),
                         "scale_index": scale_index, "noise_index": noise_index,
                         "selection_pooled_R44_R45_low_energy_arm0_mse_deg2": pooled_mse,
                         "cases": case_reports})
    chosen = min(grid, key=lambda x: (x["selection_pooled_R44_R45_low_energy_arm0_mse_deg2"],
                                      x["scale_index"], x["noise_index"]))
    chosen_scale, chosen_noise = chosen["scale"], chosen["noise_degrees"]

    pointwise = []
    chosen_cases = {}
    for label in CASES:
        rebuilt = rebuild_parameters(models[label], chosen_scale, chosen_noise)
        report, pred, raw, unfolded = _case_result(rebuilt, cases[label])
        chosen_cases[label] = report
        for i, job in enumerate(cases[label]["jobs"]):
            for arm in range(3):
                pointwise.append({"round": label, "job": job, "role": cases[label]["roles"][i], "arm": arm,
                                  "energy_kcal_mol": float(cases[label]["energy"][i]),
                                  "low_energy": bool(cases[label]["low"][i]),
                                  "actual_deg": float(cases[label]["actual"][i, arm]),
                                  "physical_deg": float(cases[label]["physical"][i, arm]),
                                  "tuned_orientation_deg": float(pred[i, arm]),
                                  "tuned_raw_cos2": float(raw[i, arm]),
                                  "tuned_unfolded_deg": float(unfolded[i, arm])})
    with (dest / "pointwise.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pointwise[0])); writer.writeheader(); writer.writerows(pointwise)

    full = rebuild_parameters(read_json(HERE / DIAGNOSTIC / "NTB460_candidate.json"), chosen_scale, chosen_noise)
    full.update({"tuning_source_diagnostic_manifest": DIAGNOSTIC_SHA,
                 "tuning_source_current_snapshot": CURRENT,
                 "tuning_source_current_snapshot_manifest_sha256": CURRENT_SHA,
                 "chosen_by": "R44_R45_pooled_low_energy_arm0_MSE",
                 "chosen_scale": chosen_scale, "chosen_noise_degrees": chosen_noise,
                 "scientific_acceptance": False, "diagnostic_only": True,
                 "model_adoption": False, "prospective_gate_credit": False,
                 "accepted_probability": None})
    save("NTB460_candidate.json", full)

    r47_invalid = []
    score = read_json(HERE / "frozen_r47_complete_recheck_20261129_user01" / "evaluation.json")
    for row in score["pointwise"]:
        if row.get("predicted_final_angles_raw_valid") is False:
            raw_values = row.get("predicted_final_angles_raw_cos2")
            r47_invalid.extend({"job": row["job"], "arm": arm, "raw_cos2": float(raw_values[arm]),
                                "primary_predicted_deg": float(row["predicted_final_angles_deg"][arm]),
                                "actual_deg": float(row["actual_final_angles_deg"][arm])}
                               for arm, value in enumerate(raw_values) if value < 0 or value > 1)

    performance = {"grid": grid, "chosen_scale": chosen_scale, "chosen_noise_degrees": chosen_noise,
                   "selection_pooled_R44_R45_low_energy_arm0_mse_deg2": chosen["selection_pooled_R44_R45_low_energy_arm0_mse_deg2"],
                   "chosen_case_results": chosen_cases, "r47_primary_invalid_jobs_arms": r47_invalid,
                   "current_snapshot": CURRENT, "training_count": 460,
                   "scientific_acceptance": False, "model_adoption": False,
                   "prospective_gate_credit": False, "accepted_probability": None,
                   "scope": "Retrospective parameter grid; R44/R45 select, R46/R47 report only; no fresh prospective validation."}
    save("performance.json", performance)
    payloads = {p.name: sha(p) for p in dest.iterdir() if p.is_file()}
    manifest = {"payloads": payloads, "source_pins": source_pins, "input_pins": input_pins,
                "diagnostic_manifest_sha256": DIAGNOSTIC_SHA,
                "current_snapshot_manifest_sha256": CURRENT_SHA,
                "selection_rule": "R44/R45 pooled low-energy arm0 MSE only",
                "scientific_acceptance": False, "model_adoption": False,
                "prospective_gate_credit": False, "accepted_probability": None}
    save("manifest.json", manifest)
    print(json.dumps({"out": dest.name, "chosen_scale": chosen_scale,
                      "chosen_noise_degrees": chosen_noise,
                      "selection_mse_deg2": chosen["selection_pooled_R44_R45_low_energy_arm0_mse_deg2"],
                      "r47_invalid_jobs_arms": r47_invalid,
                      "manifest_sha256": sha(dest / "manifest.json")}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="ntb_orientation_fix_tuned_20261129")
    args = parser.parse_args()
    run(args.out)
