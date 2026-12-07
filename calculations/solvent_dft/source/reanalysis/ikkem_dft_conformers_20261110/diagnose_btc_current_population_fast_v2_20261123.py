"""Fast exact BTC full-period diagnostic; schema-compatible with the current BTC run."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from scipy.stats import qmc

import closed_loop_models_v3_20261123 as models
import score_closed_loop_v3_20261123 as scorer
from endpoint_blended_angle_residual_20261123 import predict as endpoint_predict, _validate_entry
from harmonic_btc_physical_map_20261123 import HarmonicBTCPhysicalMap
from torsion_band_integral_20261120 import torsion_band_population
from diagnose_torsion_population_20261120 import normalized_boltzmann_weights
from coupled_torsion_design_20261118 import distance
from torsion_energy_gp_20261120 import predict as predict_energy

HERE = Path(__file__).resolve().parent
POWERS = (12, 13, 14)
SEEDS = (20261123, 20261124)
T = 378.15


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def summarize(energies, angles, raw, nearest):
    energies = np.asarray(energies, float); angles = np.asarray(angles, float)
    raw = np.asarray(raw, float); nearest = np.asarray(nearest, float)
    if (energies.ndim != 1 or angles.shape != (len(energies), 3) or raw.shape != angles.shape
            or nearest.shape != energies.shape
            or not all(np.isfinite(x).all() for x in (energies, angles, raw, nearest))
            or np.any((raw < 0) | (raw > 1)) or np.any(nearest < 0)):
        raise ValueError("Invalid predictions/support: do not discard and renormalize")
    if not np.allclose(angles, np.rad2deg(np.arccos(np.sqrt(raw))), atol=1e-9, rtol=0):
        raise ValueError("Angle/raw mismatch")
    result = torsion_band_population(energies, angles, temperature_K=T)
    weights = normalized_boltzmann_weights(energies, T)
    result["support_diagnostics"] = {
        str(bound): {"geometric_fraction_within": float(np.mean(nearest <= bound)),
                     "predicted_thermal_mass_outside": float(weights[nearest > bound].sum())}
        for bound in (10., 20., 30.)}
    result["predicted_mass_below_reference_minus_0_2"] = float(weights[energies < -.2].sum())
    result["unsupported_negative_well_count"] = int(np.sum((energies < -.2) & (nearest > 20)))
    result["primary_named_arm0_probability"] = result["named_arm_probabilities"][0]
    return result


def convergence(records):
    output = {}
    for mode in ("primary", "physical_only_sensitivity"):
        for family in ("separable", "within", "coupled"):
            rows = [r for r in records if r["angle_mode"] == mode and r["family"] == family]
            pairs = []
            for seed in SEEDS:
                ordered = sorted((r for r in rows if r["seed"] == seed), key=lambda r: r["power"])
                for left, right in zip(ordered, ordered[1:]):
                    a = left["primary_named_arm0_probability"]; b = right["primary_named_arm0_probability"]
                    tol = max(.0005, .05 * b)
                    pairs.append({"seed": seed, "from_power": left["power"], "to_power": right["power"],
                                  "absolute_change": abs(a - b), "tolerance": tol, "passes": abs(a - b) <= tol})
            final = [r["primary_named_arm0_probability"] for r in rows if r["power"] == max(POWERS)]
            width = max(final) - min(final); tol = max(.0005, .05 * max(final))
            output[mode + "/" + family] = {"successive_doublings": pairs, "two_scramble_range": width,
                "scramble_tolerance": tol, "numerical_checks_pass": all(p["passes"] for p in pairs) and width <= tol}
    return output


def _parity_check(ctx, entry, mapper):
    rng = np.random.default_rng(20261123)
    # Avoid exact endpoint values when checking the arccos derivative.
    query = rng.uniform(-179.37, 179.37, size=(32, 3, 1))
    expected = models.forecast(ctx, "BTC", query)
    baseline = mapper.predict_cos2(query)
    transformed = endpoint_predict(entry["residual"], query, baseline, return_raw=True)
    if not np.allclose(transformed["raw_cos2"], expected["raw_cos2"], atol=1e-10, rtol=0):
        raise ValueError("endpoint raw parity against models.forecast failed")
    if not np.allclose(transformed["angles_deg"], expected["angles"], atol=1e-10, rtol=0):
        raise ValueError("endpoint angle parity against models.forecast failed")
    energy_report = {}
    for family, model in ctx["energy"]["BTC"]["models"].items():
        observed = np.asarray(predict_energy(model, query), float)
        if not np.allclose(observed, expected["energy"][family], atol=1e-10, rtol=0):
            raise ValueError(f"energy parity failed for {family}")
        energy_report[family] = float(np.max(np.abs(observed - expected["energy"][family])))
    return {"n_random_queries": 32, "angle_raw_max_abs_error": float(np.max(np.abs(transformed["raw_cos2"] - expected["raw_cos2"]))),
            "angle_deg_max_abs_error": float(np.max(np.abs(transformed["angles_deg"] - expected["angles"]))),
            "energy_max_abs_error_by_family": energy_report, "passed": True}


def run(snapshot, digest, out):
    ctx = models.load_snapshot(snapshot, digest)
    if set(ctx["energy"]) != {"BTC"}:
        raise ValueError("This bounded diagnostic supports BTC only")
    entry = ctx["angles"]["BTC"]
    _validate_entry(entry)
    if entry.get("primary") != "physical_plus_endpoint_blended_signed_residual":
        raise ValueError("BTC snapshot does not use endpoint-blended primary")
    mapper = HarmonicBTCPhysicalMap(entry["physical"])
    parity = _parity_check(ctx, entry, mapper)
    dest = scorer.direct_child(out, "Diagnostic output", exists=False); dest.mkdir()
    config = {"created_utc": datetime.now(timezone.utc).isoformat(), "snapshot": ctx["root"].name,
        "snapshot_manifest_sha256": digest, "powers": list(POWERS), "seeds": list(SEEDS), "temperature_K": T,
        "measure": "uniform product over all three signed BTC torsions, full360 degrees",
        "primary_event": "namedarm0 acute central-plane/O-C-O-plane angle51.4+/-5degrees",
        "branch_conditioning": "Not certified; pooled accepted optimization branches are not statistical weights.",
        "physical_only_mode": "Sensitivity only, not an independently validated alternative",
        "scientific_acceptance": False, "population_established": False, "accepted_probability": None,
        "harmonic_physical_parity": mapper.parity_report, "models_forecast_parity": parity}
    write(dest / "config.json", config)
    X = np.asarray([r["q"] for r in ctx["rows"]], float)
    records = []; payloads = {"config.json": models.sha(dest / "config.json")}
    for seed in SEEDS:
        Q = (qmc.Sobol(3, scramble=True, seed=seed).random_base2(max(POWERS)) * 360 - 180).reshape(-1, 3, 1)
        energy = {f: [] for f in ctx["energy"]["BTC"]["models"]}; angles=[]; raw=[]; pa=[]; pr=[]
        for start in range(0, len(Q), 128):
            q = Q[start:start + 128]
            baseline_raw = mapper.predict_cos2(q)
            endpoint = endpoint_predict(entry["residual"], q, baseline_raw, return_raw=True)
            for family, model in ctx["energy"]["BTC"]["models"].items():
                energy[family].extend(np.asarray(predict_energy(model, q)).tolist())
            angles.extend(endpoint["angles_deg"].tolist()); raw.extend(endpoint["raw_cos2"].tolist())
            pa.extend(np.rad2deg(np.arccos(np.sqrt(baseline_raw))).tolist()); pr.extend(baseline_raw.tolist())
        nearest = np.asarray([float(distance(q[None], X).min()) for q in Q])
        arrays = {"q": Q, "nearest_training_rms_deg": nearest, "angles_primary": np.asarray(angles),
                  "raw_primary": np.asarray(raw), "angles_physical": np.asarray(pa), "raw_physical": np.asarray(pr),
                  **{"energy_" + f: np.asarray(v) for f, v in energy.items()}}
        cache = dest / f"predictions_seed{seed}.npz"; np.savez_compressed(cache, **arrays); payloads[cache.name] = models.sha(cache)
        for power in POWERS:
            n = 2 ** power
            for family in energy:
                for mode, akey, rkey in (("primary", "angles_primary", "raw_primary"), ("physical_only_sensitivity", "angles_physical", "raw_physical")):
                    records.append({"seed": seed, "power": power, "family": family, "angle_mode": mode,
                                    **summarize(arrays["energy_" + family][:n], arrays[akey][:n], arrays[rkey][:n], nearest[:n])})
        write(dest / "progress.json", {"finished_seeds": [r for r in SEEDS if r <= seed], "next_seed": None if seed == SEEDS[-1] else SEEDS[1], "scientific_acceptance": False})
    result = {**config, "completed_utc": datetime.now(timezone.utc).isoformat(), "records": records,
              "numerical_convergence": convergence(records), "primary_family": ctx["energy"]["BTC"]["selected_family"],
              "interpretation": "Diagnostic finite-band quadrature; numerical convergence alone does not satisfy support, branch, angle or independent target-DFT gates."}
    write(dest / "evaluation.json", result); payloads["evaluation.json"] = models.sha(dest / "evaluation.json"); payloads["progress.json"] = models.sha(dest / "progress.json")
    source_names = (Path(__file__).name, "harmonic_btc_physical_map_20261123.py", "fast_btc_physical_map_20261123.py",
                    "test_diagnose_btc_current_population_fast_v2_20261123.py", "test_harmonic_btc_physical_map_20261123.py",
                    "test_fast_btc_physical_map_20261123.py",
                    "endpoint_blended_angle_residual_20261123.py", "closed_loop_models_v3_20261123.py",
                    "torsion_band_integral_20261120.py", "diagnose_torsion_population_20261120.py")
    sources = scorer.merge_pins(ctx["source_pins"], scorer.base._current_import_closure(),
        {n: models.sha(HERE / n) for n in source_names if (HERE / n).is_file()})
    write(dest / "manifest.json", {"payloads": payloads, "source_pins": sources, "input_pins": ctx["input_pins"],
                                    "accepted_probability": None, "scientific_acceptance": False})
    return {"out": dest.name, "manifest_sha256": models.sha(dest / "manifest.json"), "numerical_convergence": result["numerical_convergence"], "accepted_probability": None, "parity": parity}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--snapshot", required=True); parser.add_argument("--snapshot-sha256", required=True); parser.add_argument("--out", required=True)
    args = parser.parse_args(); print(json.dumps(run(args.snapshot, args.snapshot_sha256, args.out), indent=2))

