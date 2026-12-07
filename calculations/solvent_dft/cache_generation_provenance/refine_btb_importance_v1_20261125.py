"""Extend the frozen BTB factorized-importance diagnostic to powers 14--16.

The first 16,384 proposal samples are verified against the immutable BTB
factorized diagnostic and reused unchanged.  Only the appended power-15/16
queries are evaluated.  This module performs no model fitting, DFT, or
scientific acceptance.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np

import closed_loop_models_v3_20261123 as models
import diagnose_factorized_importance_v1_20261124 as factorized
import diagnose_joint_importance_population_v1_20261124 as diagnostics
import score_closed_loop_v3_20261123 as score
from harmonic_linker_physical_map_20261123 import HarmonicLinkerPhysicalMap
import separable_boltzmann_proposal_v1_20261124 as proposal


HERE = Path(__file__).resolve().parent
LINKER = "BTB"
BINS = (1024, 2048)
SEEDS = (20261123, 20261124)
POWERS = (14, 15, 16)
OLD_PREFIX_POWER = 14
OLD_PREFIX_N = 2 ** OLD_PREFIX_POWER
NEW_MAX_POWER = 16
SNAPSHOT_LINKERS = {"NTB", "BTB", "BBC"}
PREFIX_ATOL = 1.0e-12
LOCAL_SOURCES = (
    "refine_btb_importance_v1_20261125.py",
    "test_refine_btb_importance_v1_20261125.py",
    "refine_bbc_importance_v1_20261125.py",
    "test_refine_bbc_importance_v1_20261125.py",
    "diagnose_factorized_importance_v1_20261124.py",
    "test_diagnose_factorized_importance_v1_20261124.py",
    "diagnose_joint_importance_population_v1_20261124.py",
    "test_diagnose_joint_importance_population_v1_20261124.py",
    "separable_boltzmann_proposal_v1_20261124.py",
    "test_separable_boltzmann_proposal_v1_20261124.py",
    "harmonic_linker_physical_map_20261123.py",
    "test_harmonic_linker_physical_map_20261123.py",
    "closed_loop_models_v3_20261123.py",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _read(path: Path) -> Any:
    require(path.is_file() and not path.is_symlink(), "Missing file: " + path.name)
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_payloads(root: Path, manifest: dict[str, Any]) -> None:
    payloads = manifest.get("payloads")
    require(isinstance(payloads, dict) and payloads, "Prior payload manifest is missing")
    for name, digest in payloads.items():
        path = root / name
        require(Path(name).name == name and path.is_file() and not path.is_symlink(),
                "Unsafe or missing prior payload: " + str(name))
        require(models.sha(path) == digest, "Prior payload hash mismatch: " + str(name))


def validate_previous(previous: Path | str, previous_sha256: str,
                      snapshot_root: Path, snapshot_sha256: str) -> dict[str, Any]:
    """Verify the exact earlier BTB diagnostic and bind it to the snapshot."""
    root = score.direct_child(previous, "Previous diagnostic", exists=True)
    manifest_path = root / "manifest.json"
    require(models.sha(manifest_path) == previous_sha256, "Previous manifest hash mismatch")
    manifest = _read(manifest_path)
    _verify_payloads(root, manifest)
    models.verify_pins(manifest.get("source_pins"))
    models.verify_pins(manifest.get("input_pins"))
    config = _read(root / "config.json")
    require(config.get("snapshot") == snapshot_root.name and
            config.get("snapshot_manifest_sha256") == snapshot_sha256,
            "Prior diagnostic and snapshot are not bound to the same snapshot")
    require(config.get("bins") == list(BINS) and config.get("seeds") == list(SEEDS) and
            config.get("powers") == [12, 13, 14] and config.get("temperature_K") == 378.15 and
            config.get("no_new_DFT") is True and config.get("model_adoption") is False and
            config.get("scientific_acceptance") is False and config.get("accepted_probability") is None,
            "Prior diagnostic is not the expected factorized baseline")
    for bins in BINS:
        proposal_path = root / f"btb_proposal{bins}.json"
        proposal_spec = _read(proposal_path)
        require(proposal_spec.get("bins") == bins and proposal_spec.get("dimension_per_arm") == 2 and
                proposal_spec.get("temperature_K") == 378.15 and proposal_spec.get("period_deg") == 360. and
                proposal_spec.get("full_support") is True,
                "Prior BTB proposal semantics changed: " + str(bins))
        for seed in SEEDS:
            name = f"btb_bins{bins}_seed{seed}.npz"
            path = root / name
            require(path.is_file() and models.sha(path) == manifest["payloads"].get(name),
                    "Required prior BTB array is missing or unpinned: " + name)
            arrays = np.load(path, allow_pickle=False)
            require(set(arrays.files) == {"q", "log_density", "raw_primary", "raw_physical",
                                          "nearest_training_rms_deg", "energy_separable",
                                          "energy_within", "energy_coupled"},
                    "Prior BTB array schema changed: " + name)
            require(arrays["q"].shape == (OLD_PREFIX_N, 3, 2),
                    "Prior BTB arrays must contain shape (16384,3,2): " + name)
    return {"root": root, "manifest": manifest, "config": config}


def _assert_prefix(actual: np.ndarray, expected: np.ndarray, label: str) -> None:
    a, e = np.asarray(actual), np.asarray(expected)
    require(a.shape == e.shape and np.allclose(a, e, atol=PREFIX_ATOL, rtol=0),
            "Frozen proposal prefix changed: " + label)


def refine_arrays(ctx: dict[str, Any], spec: dict[str, Any], prior: dict[str, np.ndarray],
                  seed: int, mapper: HarmonicLinkerPhysicalMap) -> dict[str, np.ndarray]:
    """Draw power 16, verify the old prefix, and evaluate only the appended tail."""
    require(spec.get("bins") in BINS and seed in SEEDS, "Unexpected BTB proposal binding")
    q, log_density = proposal.draw(spec, NEW_MAX_POWER, seed)
    q = np.asarray(q, dtype=float)
    log_density = np.asarray(log_density, dtype=float)
    require(q.shape == (2 ** NEW_MAX_POWER, 3, 2) and log_density.shape == (len(q),),
            "Power-16 BTB proposal shape mismatch")
    _assert_prefix(q[:OLD_PREFIX_N], prior["q"], "q")
    _assert_prefix(log_density[:OLD_PREFIX_N], prior["log_density"], "log_density")
    tail = diagnostics.evaluate_queries(ctx, LINKER, mapper, q[OLD_PREFIX_N:],
                                        log_density[OLD_PREFIX_N:])
    require(len(tail["q"]) == len(q) - OLD_PREFIX_N, "Tail evaluation count mismatch")
    arrays: dict[str, np.ndarray] = {}
    for name in ("q", "log_density", "raw_primary", "raw_physical",
                 "nearest_training_rms_deg", "energy_separable", "energy_within",
                 "energy_coupled"):
        arrays[name] = np.concatenate((np.asarray(prior[name]), np.asarray(tail[name])), axis=0)
        require(len(arrays[name]) == 2 ** NEW_MAX_POWER, "Refined array length mismatch: " + name)
    require(arrays["q"].shape == (2 ** NEW_MAX_POWER, 3, 2), "Refined BTB q shape mismatch")
    return arrays


def checks(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Local copy of convergence checks with fixed powers 14, 15, and 16."""
    result: dict[str, Any] = {}
    for bins in BINS:
        for family in diagnostics.FAMILIES:
            rows = [r for r in records if r["bins"] == bins and r["family"] == family]
            require({(r["seed"], r["power"]) for r in rows} ==
                    {(seed, power) for seed in SEEDS for power in POWERS},
                    "Refined checks require exact seeds and nested powers")
            tests = []
            for bound in (0, 1):
                for seed in SEEDS:
                    group = sorted((r for r in rows if r["seed"] == seed),
                                   key=lambda r: r["power"])
                    for a, b in zip(group, group[1:]):
                        x = a["named_arm0_probability_interval"][bound]
                        y = b["named_arm0_probability_interval"][bound]
                        tolerance = max(.0005, .05 * y)
                        tests.append({"bound": bound, "seed": seed,
                                      "powers": [a["power"], b["power"]],
                                      "absolute_change": abs(x - y),
                                      "tolerance": tolerance, "passes": abs(x - y) <= tolerance})
                values = [r["named_arm0_probability_interval"][bound] for r in rows
                          if r["power"] == max(POWERS)]
                tolerance = max(.0005, .05 * max(values))
                tests.append({"bound": bound, "seed": None, "powers": [max(POWERS)],
                              "absolute_change": max(values) - min(values),
                              "tolerance": tolerance,
                              "passes": max(values) - min(values) <= tolerance})
            result[f"{bins}/{family}"] = {
                "checks": tests, "numerical_integration_of_bounds_pass": all(x["passes"] for x in tests),
                "scientific_acceptance": False, "accepted_probability": None,
            }
    return result


def _source_pins(ctx: dict[str, Any]) -> dict[str, str]:
    sources = score.merge_pins(diagnostics.source_pins(ctx),
                               factorized.EXECUTED_SOURCES if hasattr(factorized, "EXECUTED_SOURCES") else {})
    for name in LOCAL_SOURCES:
        path = HERE / name
        require(path.is_file() and not path.is_symlink(), "Missing refinement source: " + name)
        digest = models.sha(path)
        require(name not in sources or sources[name] == digest, "Source pin collision: " + name)
        sources[name] = digest
    return sources


def run(snapshot: Path | str, snapshot_sha256: str, previous: Path | str,
        previous_sha256: str, out: Path | str) -> dict[str, Any]:
    snapshot_root = Path(snapshot)
    if not snapshot_root.is_absolute():
        snapshot_root = HERE / snapshot_root
    snapshot_root = snapshot_root.resolve()
    require(snapshot_root.parent == HERE and snapshot_root.is_dir() and not snapshot_root.is_symlink(),
            "Snapshot must be a direct calculation-root child")
    ctx = models.load_snapshot(snapshot_root, snapshot_sha256)
    require(set(ctx["energy"]) == SNAPSHOT_LINKERS and set(ctx["angles"]) == SNAPSHOT_LINKERS,
            "Full joint snapshot required")
    prior = validate_previous(previous, previous_sha256, ctx["root"], snapshot_sha256)
    dest = score.direct_child(out, "BTB refinement output", exists=False)
    dest.mkdir()
    created = datetime.now(timezone.utc).isoformat()
    config = {"schema_version": 1, "created_utc": created, "linker": LINKER,
              "snapshot": ctx["root"].name, "snapshot_manifest_sha256": snapshot_sha256,
              "previous": prior["root"].name, "previous_manifest_sha256": previous_sha256,
              "bins": list(BINS), "seeds": list(SEEDS), "powers": list(POWERS),
              "old_prefix_power": OLD_PREFIX_POWER, "old_prefix_n": OLD_PREFIX_N,
              "proposal_max_power": NEW_MAX_POWER,
              "proposal_correction": "positive proposal density correction applied once in summarize",
              "invalid_angle_denominator_preserved": True, "no_model_refit": True,
              "no_new_DFT": True, "scientific_acceptance": False,
              "accepted_probability": None, "model_adoption": False}
    write(dest / "config.json", config)
    write(dest / "progress.json", {"created_utc": created, "stage": "initializing",
                                    "completed": [], "scientific_acceptance": False})
    mapper = HarmonicLinkerPhysicalMap(ctx["angles"][LINKER]["physical"])
    records: list[dict[str, Any]] = []
    for bins in BINS:
        spec = _read(prior["root"] / f"btb_proposal{bins}.json")
        write(dest / f"btb_proposal{bins}.json", spec)
        for seed in SEEDS:
            old_path = prior["root"] / f"btb_bins{bins}_seed{seed}.npz"
            old = np.load(old_path, allow_pickle=False)
            prior_arrays = {name: np.asarray(old[name]) for name in old.files}
            arrays = refine_arrays(ctx, spec, prior_arrays, seed, mapper)
            np.savez_compressed(dest / f"btb_bins{bins}_seed{seed}.npz", **arrays)
            for power in POWERS:
                n = 2 ** power
                for family in diagnostics.FAMILIES:
                    records.append({"bins": bins, "seed": seed, "power": power,
                                    "family": family,
                                    **diagnostics.summarize(arrays[f"energy_{family}"][:n],
                                      arrays["raw_primary"][:n],
                                      arrays["nearest_training_rms_deg"][:n],
                                      arrays["log_density"][:n])})
            write(dest / "progress.json", {"created_utc": created, "stage": "completed_seed",
                                            "completed": [{"bins": b, "seed": s}
                                                          for b in BINS for s in SEEDS
                                                          if (b < bins or (b == bins and s <= seed))],
                                            "scientific_acceptance": False})
    evaluation = {**config, "completed_utc": datetime.now(timezone.utc).isoformat(),
                  "records": records, "numerical_checks": checks(records),
                  "forecast_parity": diagnostics.forecast_parity(ctx, LINKER, mapper),
                  "scientific_acceptance": False, "accepted_probability": None,
                  "interpretation": "BTB integration refinement only; no refit, DFT, or acceptance claim."}
    write(dest / "btb_evaluation.json", evaluation)
    write(dest / "evaluation.json", evaluation)
    sources = _source_pins(ctx)
    input_pins = dict(ctx["input_pins"])
    for path in (prior["root"] / "manifest.json", *(prior["root"] / name for name in prior["manifest"]["payloads"])):
        input_pins[f"{prior['root'].name}/{path.name}"] = models.sha(path)
    payloads = {path.name: models.sha(path) for path in sorted(dest.iterdir())
                if path.is_file() and path.name != "manifest.json"}
    manifest = {"schema_version": 1, "payloads": payloads, "source_pins": sources,
                "input_pins": input_pins, "snapshot": ctx["root"].name,
                "snapshot_manifest_sha256": snapshot_sha256,
                "previous": prior["root"].name, "previous_manifest_sha256": previous_sha256,
                "linker": LINKER, "bins": list(BINS), "seeds": list(SEEDS),
                "powers": list(POWERS), "scientific_acceptance": False,
                "accepted_probability": None, "model_adoption": False}
    write(dest / "manifest.json", manifest)
    return {"out": dest.name, "manifest_sha256": models.sha(dest / "manifest.json"),
            "linker": LINKER, "scientific_acceptance": False, "payloads": payloads}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--snapshot-sha256", required=True)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--previous-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.snapshot, args.snapshot_sha256, args.previous,
                         args.previous_sha256, args.out), indent=2))
