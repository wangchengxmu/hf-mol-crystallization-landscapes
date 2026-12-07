"""Read-only BTC target-angle minimum diagnostic for frozen b09.

This module searches the three anchored energy-family models at the named BTC
arm-0 target angle of 51.4 degrees.  It uses the exact harmonic surrogate of
the frozen physical map and the retrospective endpoint-blended angle adapter.
The result is deliberately diagnostic only: repeated local starts do not
establish a global minimum, prospective acceptance, or a branch identity.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.stats import qmc

from btc_torsion_geometry_20261120 import btc_torsions, checked_btc_axes
from closed_loop_models_v3_20261123 import load_snapshot
import endpoint_blended_angle_residual_20261123 as endpoint
from coupled_target_minimizer_20261121 import minimize_target
from fit_solvent_periodic_20261118 import PINS as EXTRACT_PINS, extract
from harmonic_btc_physical_map_20261123 import HarmonicBTCPhysicalMap
from torsion_energy_gp_20261120 import predict as predict_energy
import score_solvent_successor_round_20261122 as scorer_base


HERE = Path(__file__).resolve().parent
SNAPSHOT_NAME = "btc_refit_b09_20261123_2046"
SNAPSHOT_DIR = HERE / SNAPSHOT_NAME
SNAPSHOT_MANIFEST_SHA256 = "7c776cf8e1d50fad41b9e7b67a6ea48e4c71487d0fac64bbca967d0d2b694b3a"
TARGET_DEG = 51.4
TARGET_ARM = 0
MAXITER = 150
TOLERANCE_COS2 = 1.0e-6
SCRAMBLE_SEEDS = (20261123, 20261124)
ENERGY_FAMILIES = ("within", "separable", "coupled")
OUTPUT_DIR = HERE / "btc_target_minimum_diagnostic_20261123_2200"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _merge_pins(*maps: dict[str, str]) -> dict[str, str]:
    merged: dict[str, str] = {}
    for mapping in maps:
        for rel, digest in mapping.items():
            if rel in merged and merged[rel] != digest:
                raise ValueError(f"Pin collision for {rel}")
            merged[rel] = digest
    return merged


def _wrap(value: Any) -> np.ndarray:
    return (np.asarray(value, dtype=float) + 180.0) % 360.0 - 180.0


def _validate_q(value: Any, *, name: str = "q") -> np.ndarray:
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or raw.ndim != 3 or raw.shape[1:] != (3, 1):
        raise ValueError(f"{name} must have shape (n, 3, 1)")
    q = np.asarray(raw, dtype=float)
    if q.shape[0] == 0 or not np.isfinite(q).all():
        raise ValueError(f"{name} must be finite and nonempty")
    return _wrap(q)


def _sobol_points(seed: int, count: int = 8) -> np.ndarray:
    """Return deterministic full-period BTC starts in [-180,180)."""
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or int(count) < 1:
        raise ValueError("count must be a positive integer")
    unit = qmc.Sobol(d=3, scramble=True, seed=int(seed)).random(n=int(count))
    return _wrap(360.0 * unit - 180.0).reshape(int(count), 3, 1)


def _archived_target_starts() -> tuple[list[np.ndarray], list[str], dict[str, str]]:
    """Load exact-angle Cartesian target torsions as starts only."""
    rows, _ = extract()
    _axes, _graph, graph_path, _atom_map = checked_btc_axes()
    targets = [r for r in rows if r.get("linker") == "BTC" and r.get("kind") == "target_holdout"]
    if len(targets) != 8:
        raise ValueError(f"Expected eight archived BTC target rows, found {len(targets)}")
    starts = []
    labels = []
    for row in targets[:4]:
        # Recompute q from Cartesian target geometry using the pinned outward
        # BTC axes.  The archived angles_deg field is intentionally not used;
        # historical axis conventions differed between extractors.
        q = _validate_q(btc_torsions(np.asarray(row["xyz"], dtype=float))[None], name=row["job"])[0]
        starts.append(q)
        labels.append(f"archived_exact_target:{row['job']}")
    pins = {str(graph_path.relative_to(HERE)).replace("\\", "/"): sha(graph_path)}
    pins.update({str(k): str(v) for k, v in EXTRACT_PINS.items()})
    return starts, labels, pins


def _lowest_training_starts(rows: list[dict[str, Any]], count: int = 4) -> tuple[list[np.ndarray], list[str]]:
    if len(rows) < count:
        raise ValueError("Not enough frozen BTC training rows for lowest-energy starts")
    ordered = sorted(rows, key=lambda row: float(row["energy_kcal_mol"]))[:count]
    starts, labels = [], []
    for row in ordered:
        q = np.asarray(row["q"], dtype=float)
        if q.shape != (3, 1) or not np.isfinite(q).all():
            raise ValueError(f"Invalid training q for {row.get('id')}")
        starts.append(_wrap(q))
        labels.append(f"lowest_training_energy:{row['id']}")
    return starts, labels


def _start_sets(rows: list[dict[str, Any]], seed: int) -> dict[int, dict[str, Any]]:
    lowest, lowest_labels = _lowest_training_starts(rows)
    archived, archived_labels, _pins = _archived_target_starts()
    sobol = _sobol_points(seed, count=8)
    first = lowest + [sobol[i] for i in range(4)]
    first_labels = lowest_labels + [f"sobol_full360:{seed}:first:{i}" for i in range(4)]
    second = first + archived + [sobol[i] for i in range(4, 8)]
    second_labels = first_labels + archived_labels + [f"sobol_full360:{seed}:additional:{i}" for i in range(4, 8)]
    return {
        8: {"starts": np.asarray(first, dtype=float), "labels": first_labels},
        16: {"starts": np.asarray(second, dtype=float), "labels": second_labels},
    }


def _model_functions(snapshot: dict[str, Any]) -> tuple[dict[str, Callable], dict[str, Any]]:
    entry = snapshot["angles"]["BTC"]
    if entry.get("primary") != endpoint.PRIMARY:
        raise ValueError("Frozen BTC snapshot is not the endpoint-blended primary")
    physical = HarmonicBTCPhysicalMap(entry["physical"])
    raw_cache: dict[str, Any] = {}

    def raw_cos2(query: Any) -> np.ndarray:
        q = _validate_q(query, name="Q")
        baseline = physical.predict_cos2(q)
        result = endpoint.predict(entry["residual"], q, baseline, return_raw=True)
        raw = np.asarray(result["raw_cos2"], dtype=float)
        if raw.shape != (len(q), 3) or not np.isfinite(raw).all() or np.any((raw < 0.0) | (raw > 1.0)):
            raise ValueError("endpoint raw cos2 is invalid; no clipping or point dropping is allowed")
        raw_cache["last"] = result
        return raw

    def angle_fn(query: Any) -> np.ndarray:
        raw = raw_cos2(query)
        angles = np.rad2deg(np.arccos(np.sqrt(raw)))
        if not np.isfinite(angles).all() or np.any((angles < 0.0) | (angles > 90.0)):
            raise ValueError("endpoint angles are invalid")
        return angles

    energy_fns: dict[str, Callable] = {}
    energy_entry = snapshot["energy"]["BTC"]
    models = energy_entry["models"]
    public_reference = energy_entry.get("reference_q")
    if public_reference is not None:
        public_reference = np.asarray(public_reference, dtype=float)
        if public_reference.shape != (3, 1) or not np.isfinite(public_reference).all():
            raise ValueError("BTC energy reference_q is invalid")
    for family in ENERGY_FAMILIES:
        model = models[family]
        model_reference = np.asarray(model["anchor_q"], dtype=float)
        if public_reference is not None and not np.allclose(_wrap(public_reference - model_reference), 0.0, atol=1.0e-8, rtol=0.0):
            raise ValueError(f"BTC public reference_q differs from {family} model anchor_q")

        def make_fn(model=model):
            def energy_fn(query: Any) -> np.ndarray:
                q = _validate_q(query, name="Q")
                # Omitting reference makes the GP use and verify the model's
                # own pinned anchor, even when the snapshot has no public
                # reference_q field.
                values = np.asarray(predict_energy(model, q), dtype=float)
                if values.shape != (len(q),) or not np.isfinite(values).all():
                    raise ValueError("energy prediction is invalid")
                return values

            return energy_fn

        energy_fns[family] = make_fn()
    return {"raw_cos2": raw_cos2, "angles": angle_fn, **{f"energy:{f}": energy_fns[f] for f in ENERGY_FAMILIES}}, {
        "physical_parity_report": physical.parity_report,
        "entry_primary": entry["primary"],
        "endpoint_transform": entry["bounded_transform"],
        "energy_reference_verified_against_model_anchors": True,
    }


def _support_rms(q: np.ndarray, rows: list[dict[str, Any]]) -> float:
    training_q = np.asarray([r["q"] for r in rows], dtype=float)
    return float(np.min(distance_for_support(q, training_q)))


def distance_for_support(query: np.ndarray, training_q: np.ndarray) -> np.ndarray:
    """Cyclic/mirror RMS support distance without changing any coordinates."""
    query = np.asarray(query, dtype=float)
    training_q = np.asarray(training_q, dtype=float)
    if query.shape != (3, 1) or training_q.ndim != 3 or training_q.shape[1:] != (3, 1):
        raise ValueError("support coordinates must be (3,1) and (n,3,1)")
    terms = []
    for shift in range(3):
        rolled = np.roll(training_q, shift, axis=1)
        for sign in (-1.0, 1.0):
            delta = _wrap(query[None] - sign * rolled)
            terms.append(np.sqrt(np.mean(delta**2, axis=(1, 2))))
    return np.min(np.asarray(terms), axis=0)


def _evaluate_best_at_all_families(best_q: np.ndarray, energy_fns: dict[str, Callable]) -> dict[str, float]:
    return {family: float(energy_fns[family](best_q[None])[0]) for family in ENERGY_FAMILIES}


def _run_level(snapshot: dict[str, Any], rows: list[dict[str, Any]], level: int, seed: int,
               starts: np.ndarray, labels: list[str], energy_fns: dict[str, Callable],
               raw_cos2_fn: Callable, angle_fn: Callable, out_dir: Path) -> dict[str, Any]:
    results = {"level": int(level), "seed": int(seed), "n_starts": int(len(starts)), "start_labels": labels,
               "families": {}, "accepted": False, "accepted_probability": None,
               "global_certified": False, "open_independent_smd_branch_followup": True}
    for family in ENERGY_FAMILIES:
        search = minimize_target(
            energy_fns[family],
            raw_cos2_fn,
            starts,
            target_deg=TARGET_DEG,
            arm=TARGET_ARM,
            maxiter=MAXITER,
            tolerance_cos2=TOLERANCE_COS2,
        )
        best = search.get("best")
        family_out = {
            "search": search,
            "best_q_support_rms_deg": None,
            "all_family_energies_at_best_q": None,
            "angle_fn_available": True,
        }
        if best is not None and best.get("q") is not None:
            best_q = np.asarray(best["q"], dtype=float)
            family_out["best_q_support_rms_deg"] = _support_rms(best_q, rows)
            family_out["all_family_energies_at_best_q"] = _evaluate_best_at_all_families(best_q, energy_fns)
        results["families"][family] = family_out
        # Persist each family before moving on so a long diagnostic can resume
        # from auditable partial results without rerunning completed families.
        (out_dir / f"level{level}_seed{seed}_{family}.json").write_text(
            json.dumps(family_out, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (out_dir / "progress.json").write_text(json.dumps({
            "schema_version": 1,
            "scientific_acceptance": False,
            "accepted_probability": None,
            "current_seed": int(seed),
            "current_level": int(level),
            "current_family": family,
            "completed": [
                {"seed": int(seed), "level": int(level), "family": name}
                for name in results["families"]
            ],
            "global_certified": False,
            "open_independent_smd_branch_followup": True,
        }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return results


def _summarize(all_results: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"by_family_seed": {}, "doubling_energy_change": {}, "scramble_spread": {}}
    for family in ENERGY_FAMILIES:
        per_seed = {}
        for seed in SCRAMBLE_SEEDS:
            levels = {r["level"]: r["families"][family] for r in all_results if r["seed"] == seed}
            best8 = levels[8]["search"].get("best")
            best16 = levels[16]["search"].get("best")
            e8 = None if best8 is None else best8.get("energy")
            e16 = None if best16 is None else best16.get("energy")
            per_seed[str(seed)] = {"level8_energy": e8, "level16_energy": e16,
                                   "energy_change_16_minus_8": None if e8 is None or e16 is None else float(e16 - e8),
                                   "level8_support_rms_deg": levels[8]["best_q_support_rms_deg"],
                                   "level16_support_rms_deg": levels[16]["best_q_support_rms_deg"]}
        summary["by_family_seed"][family] = per_seed
        changes = [x["energy_change_16_minus_8"] for x in per_seed.values() if x["energy_change_16_minus_8"] is not None]
        summary["doubling_energy_change"][family] = changes
        for level in (8, 16):
            energies = [x[f"level{level}_energy"] for x in per_seed.values() if x[f"level{level}_energy"] is not None]
            summary["scramble_spread"][f"{family}:level{level}"] = None if not energies else float(max(energies) - min(energies))
    return summary


def run_diagnostic(out_dir: Path = OUTPUT_DIR) -> Path:
    """Run the bounded diagnostic and write auditable progress/final payloads."""
    if out_dir.exists():
        raise FileExistsError(out_dir)
    out_dir.mkdir(parents=False)
    snapshot = load_snapshot(SNAPSHOT_NAME, SNAPSHOT_MANIFEST_SHA256)
    rows = snapshot["rows"]
    functions, adapter_meta = _model_functions(snapshot)
    angle_fn = functions["angles"]
    energy_fns = {family: functions[f"energy:{family}"] for family in ENERGY_FAMILIES}
    archived_pins = _archived_target_starts()[2]
    config = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": list(sys.argv),
        "snapshot_name": SNAPSHOT_NAME,
        "snapshot_manifest_sha256": SNAPSHOT_MANIFEST_SHA256,
        "angle_primary": snapshot["angles"]["BTC"]["primary"],
        "energy_families_order": list(ENERGY_FAMILIES),
        "target_deg": TARGET_DEG,
        "target_arm": TARGET_ARM,
        "levels": [8, 16],
        "scramble_seeds": list(SCRAMBLE_SEEDS),
        "maxiter": MAXITER,
        "tolerance_cos2": TOLERANCE_COS2,
        "scientific_acceptance": False,
        "accepted_probability": None,
        "global_certified": False,
        "free_minimization_performed": False,
        "open_independent_smd_branch_followup": True,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    all_results = []
    for seed in SCRAMBLE_SEEDS:
        sets = _start_sets(rows, seed)
        for level in (8, 16):
            result = _run_level(snapshot, rows, level, seed, sets[level]["starts"], sets[level]["labels"], energy_fns, functions["raw_cos2"], angle_fn, out_dir)
            all_results.append(result)
            (out_dir / f"progress_level{level}_seed{seed}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    payload = {
        "schema_version": 1,
        "kind": "BTC_TARGET_MINIMUM_READ_ONLY_DIAGNOSTIC",
        "snapshot_name": SNAPSHOT_NAME,
        "snapshot_manifest_sha256": SNAPSHOT_MANIFEST_SHA256,
        "target_deg": TARGET_DEG,
        "target_arm": TARGET_ARM,
        "energy_families_order": list(ENERGY_FAMILIES),
        "scramble_seeds": list(SCRAMBLE_SEEDS),
        "levels": [8, 16],
        "maxiter": MAXITER,
        "tolerance_cos2": TOLERANCE_COS2,
        "adapter": adapter_meta,
        "runs": all_results,
        "summary": _summarize(all_results),
        "scientific_acceptance": False,
        "accepted": False,
        "accepted_probability": None,
        "global_certified": False,
        "global_minimum_claim": False,
        "free_minimization_performed": False,
        "open_independent_smd_branch_followup": True,
        "interpretation": "Lowest feasible local result among the supplied starts only; doubling starts and changing Sobol scramble do not certify a global minimum or a unique relaxation branch.",
    }
    diagnostic = out_dir / "diagnostic.json"
    diagnostic.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    source_files = [
        Path(__file__),
        HERE / "harmonic_btc_physical_map_20261123.py",
        HERE / "fast_btc_physical_map_20261123.py",
        HERE / "endpoint_blended_angle_residual_20261123.py",
        HERE / "coupled_target_minimizer_20261121.py",
        HERE / "torsion_energy_gp_20261120.py",
        HERE / "fit_solvent_periodic_20261118.py",
        SNAPSHOT_DIR / "snapshot_manifest.json",
        SNAPSHOT_DIR / "training_data.json",
        SNAPSHOT_DIR / "energy_models.json",
        SNAPSHOT_DIR / "angle_models.json",
        HERE / "test_diagnose_btc_target_minimum_20261123.py",
    ]
    source_pins = _merge_pins(snapshot["source_pins"], scorer_base._current_import_closure())
    for path in source_files:
        source_pins = _merge_pins(source_pins, {str(path.relative_to(HERE)).replace("\\", "/"): sha(path)})
    input_pins = dict(snapshot["input_pins"])
    for rel, digest in archived_pins.items():
        input_pins.setdefault(rel, digest)
    manifest = {
        "schema_version": 1,
        "artifact": "btc_target_minimum_diagnostic_20261123",
        "payloads": {str(p.relative_to(out_dir)).replace("\\", "/"): sha(p)
                     for p in out_dir.glob("*.json") if p.name != "manifest.json"},
        "source_pins": source_pins,
        "input_pins": input_pins,
        "snapshot_manifest_sha256": SNAPSHOT_MANIFEST_SHA256,
        "accepted": False,
        "global_certified": False,
        "free_minimization_performed": False,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out_dir


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    print(run_diagnostic(args.out))
