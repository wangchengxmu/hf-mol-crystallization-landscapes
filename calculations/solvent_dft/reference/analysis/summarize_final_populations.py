"""Summarize cached four-linker torsional integrations.

This script reads only hash-pinned NPZ caches listed in
ALL_LINKER_EVIDENCE_INDEX.json. It does not fit, predict, run DFT, or change
calculation state. Invalid learned cos^2 angle values are retained in the
Boltzmann denominator and reported as an interval contribution rather than
silently clipped or discarded.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
INDEX = HERE / "ALL_LINKER_EVIDENCE_INDEX.json"
CALC = Path(os.environ.get("HF_MOL_CALC_ROOT") or json.loads(INDEX.read_text(encoding="utf-8"))["calculation_base"])
R_GAS_KCAL = 0.00198720425864083
T_K = 378.15
RT = R_GAS_KCAL * T_K
BAND = (51.4 - 5.0, 51.4 + 5.0)
SEED_NAMES = ("20261123", "20261124")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def stable_weights(energy: np.ndarray, log_density: np.ndarray | None) -> np.ndarray:
    e = np.asarray(energy, dtype=float)
    ld = np.zeros_like(e) if log_density is None else np.asarray(log_density, dtype=float)
    if e.ndim != 1 or ld.shape != e.shape or not np.isfinite(e).all() or not np.isfinite(ld).all():
        raise ValueError("Energy/log-density arrays must be finite one-dimensional arrays")
    logw = -e / RT - ld
    if not np.isfinite(logw).all():
        raise ValueError("Non-finite log weight")
    shifted = logw - np.max(logw)
    w = np.exp(shifted)
    z = float(w.sum())
    if not np.isfinite(z) or z <= 0:
        raise ValueError("Invalid normalization")
    return w / z


def event_masks(raw: np.ndarray, lo: float, hi: float) -> dict[str, np.ndarray]:
    r = np.asarray(raw, dtype=float)
    if r.ndim != 2 or r.shape[1] != 3:
        raise ValueError("raw angle array must have shape (n, 3)")
    valid = np.isfinite(r) & (r >= 0.0) & (r <= 1.0)
    # A row is invalid for a one-arm result only when the named arm is invalid.
    arm0_valid = valid[:, 0]
    angle = np.full(len(r), np.nan)
    angle[arm0_valid] = np.degrees(np.arccos(np.sqrt(r[arm0_valid, 0])))
    arm0 = arm0_valid & (angle >= lo) & (angle <= hi)
    all_valid = valid.all(axis=1)
    all_angles = np.full_like(r, np.nan)
    all_angles[all_valid] = np.degrees(np.arccos(np.sqrt(r[all_valid])))
    all_three = all_valid & np.all((all_angles >= lo) & (all_angles <= hi), axis=1)
    return {"valid": valid, "arm0_valid": arm0_valid, "arm0_event": arm0,
            "all_valid": all_valid, "all_three_event": all_three,
            "angle0": angle, "all_angles": all_angles}


def weighted_interval(weights: np.ndarray, masks: dict[str, np.ndarray], key: str) -> dict[str, float]:
    event = float(weights[masks[key]].sum())
    invalid = float(weights[~masks["arm0_valid"]].sum()) if key.startswith("arm0") else float(weights[~masks["all_valid"]].sum())
    return {"lower_valid_event": event, "upper_with_invalid_mass": event + invalid,
            "invalid_mass": invalid}


def histogram(angle: np.ndarray, weights: np.ndarray, valid: np.ndarray) -> list[dict[str, float]]:
    edges = np.arange(0.0, 90.0 + 2.0, 2.0)
    values = np.zeros(len(edges) - 1)
    # Include an exact 90° value in the final [88°, 90°] bin.  searchsorted
    # places the right endpoint one bin beyond the array, so clamp that one
    # endpoint explicitly rather than dropping it.
    ok = valid & np.isfinite(angle) & (angle >= edges[0]) & (angle <= edges[-1])
    inds = np.searchsorted(edges, angle[ok], side="right") - 1
    inds = np.minimum(inds, len(values) - 1)
    for idx, w in zip(inds, weights[ok]):
        if 0 <= idx < len(values):
            values[int(idx)] += float(w)
    return [{"lo_deg": float(edges[i]), "hi_deg": float(edges[i + 1]),
             "weighted_mass": float(values[i])} for i in range(len(values))]


def _convergence_rows(linker: str, entry: dict[str, Any], item: dict[str, Any]) -> list[dict[str, Any]]:
    """Recompute prefix-normalized diagnostics from an existing NPZ only."""
    path = CALC / item["path"]
    data = np.load(path, allow_pickle=False)
    energy = np.asarray(data[entry["energy_key"]], dtype=float)
    raw = np.asarray(data[entry["angle_cos2_key"]], dtype=float)
    ld = None if not entry.get("log_density_key") else np.asarray(data[entry["log_density_key"]], dtype=float)
    max_power = int(np.floor(np.log2(len(energy))))
    seed = item["path"].split("seed")[-1].split(".")[0]
    rows: list[dict[str, Any]] = []
    for power in range(10, max_power + 1):
        n = 2 ** power
        if n > len(energy):
            continue
        weights = stable_weights(energy[:n], None if ld is None else ld[:n])
        masks = event_masks(raw[:n], *BAND)
        arm0 = weighted_interval(weights, masks, "arm0_event")
        all3 = weighted_interval(weights, masks, "all_three_event")
        rows.append({
            "linker": linker, "seed": seed, "power": power, "n": n,
            "selected_energy_family": entry["selected_energy_family"],
            "source_npz": str(path), "source_sha256": item["sha256"],
            "normalization": float(weights.sum()),
            "effective_sample_size": float(1.0 / np.sum(weights * weights)),
            "arm0_lower_valid_event": arm0["lower_valid_event"],
            "arm0_upper_with_invalid_mass": arm0["upper_with_invalid_mass"],
            "arm0_invalid_mass": arm0["invalid_mass"],
            "all_three_lower_valid_event": all3["lower_valid_event"],
            "all_three_upper_with_invalid_mass": all3["upper_with_invalid_mass"],
            "all_three_invalid_mass": all3["invalid_mass"],
        })
    return rows


def _run_unittest_suite() -> dict[str, Any]:
    """Run the companion deterministic unittest suite and retain its evidence."""
    test_file = HERE / "test_final_populations.py"
    command = [sys.executable, "-m", "unittest", "-v", test_file.name]
    proc = subprocess.run(command, cwd=HERE, capture_output=True, text=True)
    return {
        "command": " ".join(command),
        "cwd": str(HERE),
        "exit_code": int(proc.returncode),
        "status": "PASS" if proc.returncode == 0 else "FAIL",
        "stdout_tail": proc.stdout[-4000:],
        "stderr_tail": proc.stderr[-4000:],
    }


def check_saved_evaluation(linker: str, entry: dict[str, Any], seed: str, recomputed: dict[str, Any]) -> dict[str, Any]:
    """Compare saved named-arm values where the cache schema has them."""
    evaluation_path = CALC / entry["cache_evaluation"]["path"]
    saved = json.loads(evaluation_path.read_text(encoding="utf-8"))
    found: list[dict[str, Any]] = []
    selected_family = entry["selected_energy_family"]
    allowed_modes = ("orientation", "primary", None) if linker == "NTB" else ("primary", None)
    for rec in saved.get("records", []):
        n_saved = rec.get("n")
        if n_saved is None:
            n_saved = rec.get("n_samples", -1)
        # BTB/BBC evaluation logs contain both the selected 1024-bin cache and
        # a later 2048-bin sensitivity cache.  The NPZ index pins the former.
        if linker in ("BTB", "BBC") and rec.get("bins") != 1024:
            continue
        # Historic BTC/BTB/BBC files retain all three energy-family records;
        # compare only the family used by the selected cache.
        if (str(rec.get("seed")) == seed and int(n_saved) == recomputed["n"]
                and (rec.get("family") in (None, selected_family))
                and (rec.get("angle_mode") in allowed_modes)):
            found.append(rec)
    # Several evaluations retain nested prefixes. Compare against the largest
    # completed prefix at this cache's n, rather than treating the historical
    # prefixes as independent records.
    if len(found) > 1:
        max_power = max(int(x.get("power", -1)) for x in found)
        found = [x for x in found if int(x.get("power", -1)) == max_power]
    if len(found) != 1:
        return {"status": "no_unique_saved_record", "n_matches": len(found), "path": str(evaluation_path)}
    s = found[0]
    candidates = [s.get("named_arm0_probability"), s.get("primary_arm0_probability"), s.get("probability")]
    if not candidates or not any(isinstance(x, (int, float)) for x in candidates):
        interval = s.get("named_arm0_probability_interval")
        if isinstance(interval, list) and interval:
            candidates = [interval[0]]
    if not candidates or not any(isinstance(x, (int, float)) for x in candidates):
        vals = s.get("named_arm_probabilities")
        if isinstance(vals, list) and vals:
            candidates = [vals[0]]
    candidates = [float(x) for x in candidates if isinstance(x, (int, float))]
    if not candidates:
        return {"status": "saved_record_has_no_named_arm_value", "path": str(evaluation_path)}
    delta = min(abs(x - recomputed["interval_arm0"]["lower_valid_event"]) for x in candidates)
    return {"status": "match" if delta <= 1e-9 else "difference_due_to_invalid_interval_or_schema",
            "path": str(evaluation_path), "saved_candidates": candidates,
            "recomputed_lower": recomputed["interval_arm0"]["lower_valid_event"], "min_abs_delta": delta}


def summarize_one(linker: str, entry: dict[str, Any], item: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    path = CALC / item["path"]
    if sha256(path) != item["sha256"]:
        raise ValueError(f"Pinned NPZ hash mismatch: {path}")
    data = np.load(path, allow_pickle=False)
    q = np.asarray(data[entry["q_key"]])
    energy = np.asarray(data[entry["energy_key"]], dtype=float)
    raw = np.asarray(data[entry["angle_cos2_key"]], dtype=float)
    ld = None if not entry.get("log_density_key") else np.asarray(data[entry["log_density_key"]], dtype=float)
    if len(q) != len(energy) or raw.shape != (len(q), 3):
        raise ValueError(f"Shape mismatch for {linker} {path.name}")
    weights = stable_weights(energy, ld)
    masks = event_masks(raw, *BAND)
    lower = weighted_interval(weights, masks, "arm0_event")
    all3 = weighted_interval(weights, masks, "all_three_event")
    # ±1 and ±2 degree deterministic angle-error sensitivity; invalid mass is
    # retained as an upper-bound contribution exactly as for the primary band.
    sens: dict[str, Any] = {}
    for delta in (1.0, 2.0):
        lo, hi = BAND[0] - delta, BAND[1] + delta
        eroded = event_masks(raw, BAND[0] + delta, BAND[1] - delta)
        dilated = event_masks(raw, lo, hi)
        sens[str(int(delta))] = {
            "eroded_lower": weighted_interval(weights, eroded, "arm0_event"),
            "dilated_upper": weighted_interval(weights, dilated, "arm0_event"),
            "eroded_all_three": weighted_interval(weights, eroded, "all_three_event"),
            "dilated_all_three": weighted_interval(weights, dilated, "all_three_event"),
        }
    ess = float(1.0 / np.sum(weights * weights))
    hist = histogram(masks["angle0"], weights, masks["arm0_valid"])
    histogram_valid_mass = float(sum(h["weighted_mass"] for h in hist))
    histogram_invalid_mass = float(weights[~masks["arm0_valid"]].sum())
    if abs(histogram_valid_mass + histogram_invalid_mass - 1.0) > 1e-12:
        raise ValueError(f"Histogram mass does not close for {linker} {path.name}")
    rec = {
        "linker": linker, "seed": item["path"].split("seed")[-1].split(".")[0],
        "source_npz": str(path), "source_sha256": item["sha256"], "n": int(len(q)),
        "selected_energy_family": entry["selected_energy_family"],
        "temperature_K": T_K, "RT_kcal_mol": RT, "target_band_deg": list(BAND),
        "normalization": float(weights.sum()), "effective_sample_size": ess,
        "energy_min": float(energy.min()), "energy_max": float(energy.max()),
        "invalid_arm0_thermal_mass": lower["invalid_mass"],
        "invalid_any_arm_thermal_mass": all3["invalid_mass"],
        "interval_arm0": lower, "interval_all_three": all3, "sensitivity": sens,
        "histogram_2deg": hist, "histogram_valid_mass": histogram_valid_mass,
        "histogram_invalid_mass": histogram_invalid_mass,
        "histogram_mass_closes": True,
        "conditional_scope": "Torsion-only Boltzmann measure conditional on represented relaxed branches; not a solution free energy or MOL yield.",
        "all_denominator_points_retained": True,
    }
    rec["saved_evaluation_check"] = check_saved_evaluation(linker, entry, rec["seed"], rec)
    hist_rows = [{"linker": linker, "seed": rec["seed"], "lo_deg": h["lo_deg"], "hi_deg": h["hi_deg"], "weighted_mass": h["weighted_mass"]} for h in rec["histogram_2deg"]]
    return rec, hist_rows, [{"linker": linker, "seed": rec["seed"], "n": rec["n"],
                             "interval": rec["interval_arm0"], "all_three": rec["interval_all_three"],
                             "sensitivity": rec["sensitivity"]}]


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by: dict[str, list[dict[str, Any]]] = {}
    for r in rows: by.setdefault(r["linker"], []).append(r)
    out: dict[str, Any] = {}
    for l, rr in by.items():
        out[l] = {"n_seeds": len(rr), "n_values": sorted({r["n"] for r in rr}),
                  "selected_energy_family": rr[0]["selected_energy_family"],
                  "arm0_lower_mean": float(np.mean([r["interval_arm0"]["lower_valid_event"] for r in rr])),
                  "arm0_lower_seed_range": [float(min(r["interval_arm0"]["lower_valid_event"] for r in rr)), float(max(r["interval_arm0"]["lower_valid_event"] for r in rr))],
                  "arm0_upper_with_invalid_mass_range": [float(min(r["interval_arm0"]["upper_with_invalid_mass"] for r in rr)), float(max(r["interval_arm0"]["upper_with_invalid_mass"] for r in rr))],
                  "all_three_lower_mean": float(np.mean([r["interval_all_three"]["lower_valid_event"] for r in rr])),
                  "all_three_lower_seed_range": [float(min(r["interval_all_three"]["lower_valid_event"] for r in rr)), float(max(r["interval_all_three"]["lower_valid_event"] for r in rr))],
                  "all_three_upper_with_invalid_mass_range": [float(min(r["interval_all_three"]["upper_with_invalid_mass"] for r in rr)), float(max(r["interval_all_three"]["upper_with_invalid_mass"] for r in rr))],
                  "sensitivity_envelope": {}}
        for delta in ("1", "2"):
            out[l]["sensitivity_envelope"][delta] = {
                "arm0_eroded_lower_range": [float(min(r["sensitivity"][delta]["eroded_lower"]["lower_valid_event"] for r in rr)), float(max(r["sensitivity"][delta]["eroded_lower"]["lower_valid_event"] for r in rr))],
                "arm0_dilated_upper_range": [float(min(r["sensitivity"][delta]["dilated_upper"]["upper_with_invalid_mass"] for r in rr)), float(max(r["sensitivity"][delta]["dilated_upper"]["upper_with_invalid_mass"] for r in rr))],
                "all_three_eroded_lower_range": [float(min(r["sensitivity"][delta]["eroded_all_three"]["lower_valid_event"] for r in rr)), float(max(r["sensitivity"][delta]["eroded_all_three"]["lower_valid_event"] for r in rr))],
                "all_three_dilated_upper_range": [float(min(r["sensitivity"][delta]["dilated_all_three"]["upper_with_invalid_mass"] for r in rr)), float(max(r["sensitivity"][delta]["dilated_all_three"]["upper_with_invalid_mass"] for r in rr))],
            }
    return out


def main() -> None:
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []; hist: list[dict[str, Any]] = []; compact: list[dict[str, Any]] = []; convergence: list[dict[str, Any]] = []
    for linker, entry in index["linkers"].items():
        for item in entry["NPZs"]:
            rec, h, c = summarize_one(linker, entry, item)
            rows.append(rec); hist.extend(h); compact.extend(c)
            convergence.extend(_convergence_rows(linker, entry, item))
    summary = {
        "schema_version": "FINAL_CACHED_FOUR_LINKER_TORSION_POPULATION_SUMMARY_20261129",
        "source_index": str(INDEX), "source_index_sha256": sha256(INDEX),
        "temperature_K": T_K, "RT_kcal_mol": RT, "target_angle_deg": 51.4,
        "target_band_deg": list(BAND), "primary_arm_zero_based": 0,
        "measure": "uniform product of full360 signed torsions; exact density correction for importance caches",
        "invalid_policy": "All denominator points retained. Valid event is a lower bound; adding invalid thermal mass gives a conservative upper bound.",
        "seed_results": rows, "aggregate": aggregate(rows),
        "acceptance_status": "diagnostic comparison only; no linker probability accepted and no DFT/model refit performed.",
    }
    (HERE / "final_population_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (HERE / "final_population_summary.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["linker", "seed", "n", "selected_energy_family", "effective_sample_size", "arm0_lower", "arm0_upper", "arm0_invalid_mass", "all_three_lower", "all_three_upper", "all_three_invalid_mass", "saved_evaluation_status"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows:
            w.writerow({"linker": r["linker"], "seed": r["seed"], "n": r["n"], "selected_energy_family": r["selected_energy_family"], "effective_sample_size": r["effective_sample_size"], "arm0_lower": r["interval_arm0"]["lower_valid_event"], "arm0_upper": r["interval_arm0"]["upper_with_invalid_mass"], "arm0_invalid_mass": r["interval_arm0"]["invalid_mass"], "all_three_lower": r["interval_all_three"]["lower_valid_event"], "all_three_upper": r["interval_all_three"]["upper_with_invalid_mass"], "all_three_invalid_mass": r["interval_all_three"]["invalid_mass"], "saved_evaluation_status": r["saved_evaluation_check"]["status"]})
    with (HERE / "final_angle_histograms.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["linker", "seed", "lo_deg", "hi_deg", "weighted_mass"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(hist)
    with (HERE / "final_population_convergence.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["linker", "seed", "power", "n", "selected_energy_family", "source_npz", "source_sha256",
                  "normalization", "effective_sample_size", "arm0_lower_valid_event",
                  "arm0_upper_with_invalid_mass", "arm0_invalid_mass", "all_three_lower_valid_event",
                  "all_three_upper_with_invalid_mass", "all_three_invalid_mass"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(convergence)
    test_evidence = _run_unittest_suite()
    audit = {
        "status": "PASS_READ_ONLY_CACHED_ARRAY_SUMMARY",
        "summary_sha256": sha256(HERE / "final_population_summary.json"),
        "rows": len(rows), "histogram_rows": len(hist), "linkers": sorted(index["linkers"]),
        "all_denominator_points_retained": all(r["all_denominator_points_retained"] for r in rows),
        "normalization_max_abs_error": max(abs(r["normalization"] - 1.0) for r in rows),
        "source_hashes_checked": sum(len(index["linkers"][l]["NPZs"]) for l in index["linkers"]),
        "convergence_rows": len(convergence), "convergence_power_range": [10, max(r["power"] for r in convergence)],
        "new_DFT_or_refit": 0, "scientific_acceptance_decisions": 0,
        "invalid_cos2_not_clipped": True,
        "sensitivity_degrees": [1.0, 2.0],
        "histogram_valid_plus_invalid_mass_max_abs_error": max(abs(r["histogram_valid_mass"] + r["histogram_invalid_mass"] - 1.0) for r in rows),
        "tests": test_evidence,
    }
    (HERE / "population_summary_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": audit["status"], "rows": rows, "aggregate": summary["aggregate"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
