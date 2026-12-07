"""Finalize an already-computed BBC importance refinement.

The executed refinement produced all arrays and evaluation records, but its
manifest step was blocked by one stale, nonexistent test name in the
refiner's source list.  This recovery checks the immutable computation and
recreates only the finalization record and manifest.  It never evaluates a
query, refits a model, runs DFT, or overwrites an existing file.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import types
from typing import Any

import numpy as np

import closed_loop_models_v3_20261123 as models
import diagnose_joint_importance_population_v1_20261124 as diagnostics
import refine_bbc_importance_v1_20261125 as original
import score_closed_loop_v3_20261123 as score
import separable_boltzmann_proposal_v1_20261124 as proposal


HERE = Path(__file__).resolve().parent
LINKER = "BBC"
BINS = (1024, 2048)
SEEDS = (20261123, 20261124)
POWERS = (14, 15, 16)
OLD_PREFIX_N = 2 ** 14
NEW_N = 2 ** 16
EXPECTED_REFINER_SHA256 = (
    "cd8abb56be87fc8959bb42e4c29b3c6d7b94b75f3d00106715f44b2258b4e29f"
)
STALE_MISSING_SOURCE = "test_diagnose_factorized_importance_v1_20261124.py"
ARRAY_FIELDS = (
    "q", "log_density", "raw_primary", "raw_physical",
    "nearest_training_rms_deg", "energy_separable", "energy_within",
    "energy_coupled",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read(path: Path) -> Any:
    require(path.is_file() and not path.is_symlink(), "Missing file: " + str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def _write_new(path: Path, value: Any) -> None:
    require(not path.exists() and not path.is_symlink(),
            "Refuse overwriting existing file: " + str(path))
    payload = json.dumps(value, indent=2, allow_nan=False) + "\n"
    try:
        with path.open("x", encoding="utf-8", newline="") as stream:
            stream.write(payload)
    except FileExistsError as exc:
        raise ValueError("Refuse overwriting existing file: " + str(path)) from exc


def validate_refiner_source_contract() -> None:
    """Require the reviewed refiner and exactly one intentionally absent name."""
    refiner_path = HERE / "refine_bbc_importance_v1_20261125.py"
    require(models.sha(refiner_path) == EXPECTED_REFINER_SHA256,
            "Executed refiner source digest is not the reviewed digest")
    missing = [name for name in original.LOCAL_SOURCES
               if not (HERE / name).is_file()]
    require(missing == [STALE_MISSING_SOURCE],
            "Unexpected missing refiner source set: " + repr(missing))
    require(not (HERE / STALE_MISSING_SOURCE).exists(),
            "The stale source unexpectedly exists")


def _filtered_source_pins(ctx: dict[str, Any]) -> dict[str, str]:
    """Call the original pin routine in an isolated global namespace.

    The original module and its ``LOCAL_SOURCES`` tuple remain untouched.  We
    remove only the one stale name, then add this recovery module and its test
    as finalization sources.
    """
    namespace = dict(original._source_pins.__globals__)
    namespace["LOCAL_SOURCES"] = tuple(
        name for name in original.LOCAL_SOURCES
        if name != STALE_MISSING_SOURCE
    )
    isolated = types.FunctionType(
        original._source_pins.__code__, namespace,
        original._source_pins.__name__, original._source_pins.__defaults__,
        original._source_pins.__closure__,
    )
    sources = dict(isolated(ctx))
    for name in (
        "finalize_bbc_importance_recovery_v1_20261125.py",
        "test_finalize_bbc_importance_recovery_v1_20261125.py",
    ):
        path = HERE / name
        require(path.is_file() and not path.is_symlink(),
                "Missing finalization source: " + name)
        digest = models.sha(path)
        require(name not in sources or sources[name] == digest,
                "Finalization source pin collision: " + name)
        sources[name] = digest
    models.verify_pins(sources)
    return sources


def _validate_config(config: dict[str, Any], snapshot_name: str,
                     snapshot_sha256: str, previous_name: str,
                     previous_sha256: str) -> None:
    expected = {
        "schema_version": 1, "linker": LINKER,
        "snapshot": snapshot_name,
        "snapshot_manifest_sha256": snapshot_sha256,
        "previous": previous_name,
        "previous_manifest_sha256": previous_sha256,
        "bins": list(BINS), "seeds": list(SEEDS),
        "powers": list(POWERS), "old_prefix_power": 14,
        "old_prefix_n": OLD_PREFIX_N, "proposal_max_power": 16,
        "proposal_correction":
            "positive proposal density correction applied once in summarize",
        "invalid_angle_denominator_preserved": True,
        "no_model_refit": True, "no_new_dft": True,
        "scientific_acceptance": False, "accepted_probability": None,
        "model_adoption": False,
    }
    for key, value in expected.items():
        require(config.get(key) == value,
                "Completed refinement config mismatch: " + key)


def _validate_flags(value: dict[str, Any], label: str) -> None:
    require(value.get("scientific_acceptance") is False,
            label + " has scientific acceptance enabled")
    require(value.get("accepted_probability") is None,
            label + " contains an accepted probability")
    require(value.get("model_adoption") is False,
            label + " enables model adoption")
    require(value.get("no_model_refit") is True and value.get("no_new_dft") is True,
            label + " does not preserve no-refit/no-DFT flags")


def _assert_exact_prefix(actual: np.ndarray, expected: np.ndarray,
                         label: str) -> None:
    a, e = np.asarray(actual), np.asarray(expected)
    require(a.shape == e.shape and np.array_equal(a, e),
            "Frozen prefix changed: " + label)


def _load_new_arrays(path: Path, label: str) -> dict[str, np.ndarray]:
    require(path.is_file() and not path.is_symlink(), "Missing computed array: " + label)
    with np.load(path, allow_pickle=False) as loaded:
        require(set(loaded.files) == set(ARRAY_FIELDS),
                "Unexpected computed array schema: " + label)
        arrays = {name: np.asarray(loaded[name]) for name in ARRAY_FIELDS}
    require(arrays["q"].shape == (NEW_N, 3, 3),
            "Invalid q shape: " + label)
    for name in ("log_density", "raw_primary", "raw_physical",
                 "nearest_training_rms_deg", "energy_separable",
                 "energy_within", "energy_coupled"):
        expected_shape = (NEW_N, 3) if name in ("raw_primary", "raw_physical") else (NEW_N,)
        require(arrays[name].shape == expected_shape,
                "Invalid array shape: " + label + "/" + name)
    for name, array in arrays.items():
        require(np.isfinite(array).all(), "Nonfinite computed array: " + label + "/" + name)
    return arrays


def _validate_arrays_and_proposals(run_root: Path, prior: dict[str, Any]) -> None:
    for bins in BINS:
        proposal_name = f"bbc_proposal{bins}.json"
        new_spec = _read(run_root / proposal_name)
        old_spec = _read(prior["root"] / proposal_name)
        require(new_spec == old_spec, "Proposal specification changed: " + proposal_name)
        for seed in SEEDS:
            label = f"bins{bins}/seed{seed}"
            old_path = prior["root"] / f"bbc_bins{bins}_seed{seed}.npz"
            new_path = run_root / f"bbc_bins{bins}_seed{seed}.npz"
            with np.load(old_path, allow_pickle=False) as old_loaded:
                old = {name: np.asarray(old_loaded[name]) for name in ARRAY_FIELDS}
            new = _load_new_arrays(new_path, label)
            for name in ARRAY_FIELDS:
                _assert_exact_prefix(new[name][:OLD_PREFIX_N], old[name], label + "/" + name)
            expected_q, expected_log = proposal.draw(new_spec, 16, seed)
            _assert_exact_prefix(new["q"], np.asarray(expected_q), label + "/q full proposal")
            _assert_exact_prefix(new["log_density"], np.asarray(expected_log),
                                 label + "/log_density full proposal")


def recompute_records(run_root: Path) -> list[dict[str, Any]]:
    """Recompute all 36 summary records from the immutable new arrays."""
    records: list[dict[str, Any]] = []
    for bins in BINS:
        for seed in SEEDS:
            path = run_root / f"bbc_bins{bins}_seed{seed}.npz"
            arrays = _load_new_arrays(path, f"bins{bins}/seed{seed}")
            for power in POWERS:
                n = 2 ** power
                for family in diagnostics.FAMILIES:
                    records.append({
                        "bins": bins, "seed": seed, "power": power,
                        "family": family,
                        **diagnostics.summarize(
                            arrays["energy_" + family][:n],
                            arrays["raw_primary"][:n],
                            arrays["nearest_training_rms_deg"][:n],
                            arrays["log_density"][:n],
                        ),
                    })
    return records


def _validate_evaluation(run_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    evaluation_path = run_root / "evaluation.json"
    bbc_evaluation_path = run_root / "bbc_evaluation.json"
    evaluation = _read(evaluation_path)
    bbc_evaluation = _read(bbc_evaluation_path)
    require(evaluation == bbc_evaluation,
            "evaluation.json and bbc_evaluation.json differ")
    for key, value in config.items():
        require(evaluation.get(key) == value,
                "Evaluation/config mismatch: " + key)
    _validate_flags(evaluation, "Evaluation")
    records = evaluation.get("records")
    require(isinstance(records, list) and len(records) == 36,
            "Evaluation does not contain all 36 records")
    recomputed = recompute_records(run_root)
    require(records == recomputed,
            "Evaluation records do not reproduce from computed arrays")
    expected_checks = original.checks(recomputed)
    require(evaluation.get("numerical_checks") == expected_checks,
            "Evaluation numerical checks do not reproduce")
    for key, check in expected_checks.items():
        require(check.get("scientific_acceptance") is False and
                check.get("accepted_probability") is None,
                "Numerical check contains a claim: " + key)
    require(evaluation.get("forecast_parity", {}).get("scientific_model_changed") is False,
            "Forecast parity records a model change")
    return evaluation


def _validated_input_pins(ctx: dict[str, Any], prior: dict[str, Any]) -> dict[str, str]:
    """Use exactly the input-pin construction from the executed refiner."""
    pins = dict(ctx["input_pins"])
    prior_root = prior["root"]
    manifest_path = prior_root / "manifest.json"
    pins[f"{prior_root.name}/{manifest_path.name}"] = models.sha(manifest_path)
    for name in prior["manifest"]["payloads"]:
        path = prior_root / name
        pins[f"{prior_root.name}/{path.name}"] = models.sha(path)
    return pins


def _validate_run(run_root: Path, snapshot: Path | str, snapshot_sha256: str,
                  previous: Path | str, previous_sha256: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    require(not (run_root / "manifest.json").exists(),
            "Completed run already has a manifest")
    require(not (run_root / "FINALIZATION_RECOVERY.json").exists(),
            "Completed run already has a recovery record")
    config = _read(run_root / "config.json")
    snapshot_root = Path(snapshot)
    if not snapshot_root.is_absolute():
        snapshot_root = HERE / snapshot_root
    snapshot_root = snapshot_root.resolve()
    previous_root = score.direct_child(previous, "Previous diagnostic", exists=True)
    _validate_config(config, snapshot_root.name, snapshot_sha256,
                     previous_root.name, previous_sha256)
    ctx = models.load_snapshot(snapshot_root, snapshot_sha256)
    require(set(ctx["energy"]) == {"NTB", "BTB", "BBC"} and
            set(ctx["angles"]) == {"NTB", "BTB", "BBC"},
            "Full joint snapshot required")
    prior = original.validate_previous(previous_root, previous_sha256,
                                       ctx["root"], snapshot_sha256)
    _validate_arrays_and_proposals(run_root, prior)
    evaluation = _validate_evaluation(run_root, config)
    _validate_flags(config, "Config")
    return ctx, prior, {"evaluation": evaluation}


def _payload_hashes(run_root: Path) -> dict[str, str]:
    payloads: dict[str, str] = {}
    for path in sorted(run_root.iterdir()):
        require(path.is_file() and not path.is_symlink(),
                "Unexpected non-file in completed run: " + path.name)
        require(path.name not in {"manifest.json"},
                "Manifest appeared before finalization")
        payloads[path.name] = models.sha(path)
    return payloads


def run(run: Path | str, snapshot: Path | str, snapshot_sha256: str,
        previous: Path | str, previous_sha256: str) -> dict[str, Any]:
    """Finalize ``run`` in place, creating only its recovery and manifest."""
    validate_refiner_source_contract()
    run_root = score.direct_child(run, "Completed BBC refinement", exists=True)
    ctx, prior, result = _validate_run(run_root, snapshot, snapshot_sha256,
                                       previous, previous_sha256)
    config = _read(run_root / "config.json")
    sources = _filtered_source_pins(ctx)
    input_pins = _validated_input_pins(ctx, prior)
    created = datetime.now(timezone.utc).isoformat()
    recovery = {
        "schema_version": 1,
        "kind": "FINALIZATION_RECOVERY",
        "created_utc": created,
        "original_refiner": "refine_bbc_importance_v1_20261125.py",
        "original_refiner_sha256": EXPECTED_REFINER_SHA256,
        "missing_unexecuted_source": STALE_MISSING_SOURCE,
        "source_absence_confirmed": True,
        "reason": "The executed refiner declared a nonexistent test file in LOCAL_SOURCES; all other declared sources were present and verified.",
        "arrays_unchanged": True,
        "evaluation_unchanged": True,
        "no_computational_rerun": True,
        "no_evaluate_queries": True,
        "no_new_dft": True,
        "no_model_refit": True,
        "scientific_acceptance": False,
        "accepted_probability": None,
    }
    recovery_path = run_root / "FINALIZATION_RECOVERY.json"
    _write_new(recovery_path, recovery)
    payloads = _payload_hashes(run_root)
    manifest = {
        "schema_version": 1,
        "payloads": payloads,
        "source_pins": sources,
        "input_pins": input_pins,
        "snapshot": ctx["root"].name,
        "snapshot_manifest_sha256": snapshot_sha256,
        "previous": prior["root"].name,
        "previous_manifest_sha256": previous_sha256,
        "linker": LINKER,
        "bins": list(BINS),
        "seeds": list(SEEDS),
        "powers": list(POWERS),
        "scientific_acceptance": False,
        "accepted_probability": None,
        "model_adoption": False,
    }
    manifest_path = run_root / "manifest.json"
    _write_new(manifest_path, manifest)
    return {
        "out": run_root.name,
        "manifest_sha256": models.sha(manifest_path),
        "recovery_sha256": models.sha(recovery_path),
        "payloads": payloads,
        "scientific_acceptance": False,
        "accepted_probability": None,
        "no_computational_rerun": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--snapshot-sha256", required=True)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--previous-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.run, args.snapshot, args.snapshot_sha256,
                         args.previous, args.previous_sha256), indent=2))
