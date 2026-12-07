"""Resume a completed NTB v2 importance diagnostic without re-evaluating it.

This version extends an immutable power-15 run to a larger Sobol prefix.  It
verifies the regenerated query and density prefixes byte-for-byte, copies all
old prediction arrays, and evaluates only the suffix.  The final report keeps
the v2 schema and remains a diagnostic: no DFT, model adoption, probability
acceptance, or canonical-state update is performed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

import angular_orientation_residual_v1_20261129 as orientation
import closed_loop_models_v4_20261127 as models
import diagnose_ntb460_importance_anglefix_v2_20261129 as v2
import ring_separable_proposal_v1_20261129 as proposal
import separable_boltzmann_proposal_v1_20261124 as raw_proposal
from equivariant_angle_residual_20261120 import predict as old_predict
from harmonic_linker_physical_map_20261123 import HarmonicLinkerPhysicalMap
from ntb_ring_candidate_v1_20261126 import ring_map
from ntb_full_symmetry_support_v1_20261129 import nearest
from diagnose_joint_importance_population_v1_20261124 import summarize
from periodic_mixture_importance_v1_20261124 import normalized_weights


HERE = Path(__file__).resolve().parent
SNAPSHOT = "refit_r47_complete_recheck_20261129_user01"
SNAPSHOT_SHA = "a748b184f2c650a095c7f9f75b3c500a42aa802c1b0e01fe9570147e7b2ff247"
SEEDS = (20261123, 20261124)
REQUIRED_ARRAYS = ("q", "log_density", "energy_coupled", "raw_orientation",
                   "raw_primary", "raw_physical", "nearest_full_symmetry_rms_deg")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def _rel(path):
    return str(Path(path).relative_to(HERE)).replace("\\", "/")


def _path(raw):
    p = Path(raw)
    return (p if p.is_absolute() else HERE / p).resolve()


def _verify_pins(pins):
    if not isinstance(pins, dict) or not pins:
        raise ValueError("artifact pins are missing")
    for raw, digest in pins.items():
        p = _path(raw)
        if not p.is_file() or p.is_symlink() or sha(p) != digest:
            raise ValueError("changed pinned artifact: " + str(raw))


def _norm(raw):
    return str(raw).replace("\\", "/")


def _model_pin(input_pins, model_rel, model_sha):
    matches = [value for key, value in input_pins.items() if _norm(key) == _norm(model_rel)]
    if len(matches) != 1 or matches[0] != model_sha:
        raise ValueError("base run is not pinned to the current angle model")


def validate_resume_metadata(evaluation, input_pins, model_rel, model_sha, *,
                             snapshot_sha=SNAPSHOT_SHA, bins=1024, target_power=17):
    """Validate the immutable v2 metadata independent of filesystem access."""
    if evaluation.get("snapshot") != SNAPSHOT or evaluation.get("snapshot_manifest_sha256") != snapshot_sha:
        raise ValueError("resume snapshot identity differs from the fixed current snapshot")
    if int(evaluation.get("bins")) != int(bins):
        raise ValueError("resume bins differ from requested bins")
    model_field = evaluation.get("angle_model")
    if not isinstance(model_field, str) or _norm(model_field) != _norm(model_rel):
        raise ValueError("resume angle-model path differs from current model")
    _model_pin(input_pins, model_rel, model_sha)
    powers = evaluation.get("powers")
    if not isinstance(powers, list) or len(powers) != 3 or powers != list(range(max(powers)-2, max(powers)+1)):
        raise ValueError("resume powers are not a complete three-level suffix")
    base_power = int(max(powers))
    if target_power <= base_power:
        raise ValueError("target power must extend the completed run")
    if base_power < 1 or target_power > 18:
        raise ValueError("power range is unsupported")
    return base_power


def _load_arrays(path, expected_n=None):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != set(REQUIRED_ARRAYS):
            raise ValueError("base NPZ array schema changed: " + str(path))
        arrays = {name: np.asarray(data[name]).copy() for name in REQUIRED_ARRAYS}
    if arrays["q"].ndim != 3 or arrays["q"].shape[1:] != (3, 2):
        raise ValueError("base q has an invalid shape")
    n = len(arrays["q"])
    if expected_n is not None and n != expected_n:
        raise ValueError("base NPZ does not contain the complete Sobol prefix")
    if arrays["log_density"].shape != (n,) or arrays["energy_coupled"].shape != (n,):
        raise ValueError("base scalar arrays have inconsistent length")
    for name in ("raw_orientation", "raw_primary", "raw_physical"):
        if arrays[name].shape != (n, 3):
            raise ValueError("base angle array has inconsistent shape")
    if arrays["nearest_full_symmetry_rms_deg"].shape != (n,):
        raise ValueError("base support array has inconsistent length")
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("base arrays contain nonfinite values")
    return arrays


def validate_resume(base_dir, model_rel, model_sha, *, snapshot_sha=SNAPSHOT_SHA,
                    bins=1024, target_power=17):
    """Validate an immutable completed v2 run and return its max power."""
    root = _path(base_dir)
    if not root.is_dir() or root.parent != HERE:
        raise ValueError("resume directory must be a root-local completed run")
    manifest_path = root / "manifest.json"
    evaluation_path = root / "evaluation.json"
    if not manifest_path.is_file() or not evaluation_path.is_file():
        raise ValueError("resume run has no final manifest/evaluation")
    manifest = read(manifest_path)
    payloads = manifest.get("payloads")
    if not isinstance(payloads, dict) or not payloads:
        raise ValueError("resume payload pins are missing")
    for name, digest in payloads.items():
        payload_path = root / name
        if not payload_path.is_file() or payload_path.is_symlink() or sha(payload_path) != digest:
            raise ValueError("changed resume payload: " + str(name))
    if sha(manifest_path) != manifest.get("input_pins", {}).get(_rel(manifest_path), sha(manifest_path)):
        # v2 does not normally self-pin its manifest; this branch is retained
        # only to reject a malformed self-pin without requiring one.
        raise ValueError("resume manifest self-pin mismatch")
    _verify_pins(manifest.get("source_pins"))
    _verify_pins(manifest.get("input_pins"))
    evaluation = read(evaluation_path)
    base_power = validate_resume_metadata(evaluation, manifest["input_pins"], model_rel, model_sha,
                                          snapshot_sha=snapshot_sha, bins=bins, target_power=target_power)
    expected_n = 2 ** base_power
    for seed in SEEDS:
        _load_arrays(root / f"ntb_seed{seed}.npz", expected_n)
    return {"root": root, "manifest": manifest, "evaluation": evaluation,
            "base_power": base_power, "expected_n": expected_n}


def extend_arrays(base_arrays, full_q, full_logq, suffix_start, predict_suffix,
                  batch_size=256, on_batch=None):
    """Copy the old prefix and call ``predict_suffix`` only for new batches."""
    if not isinstance(base_arrays, dict) or set(base_arrays) != set(REQUIRED_ARRAYS):
        raise ValueError("base arrays are incomplete")
    q0 = np.asarray(base_arrays["q"])
    l0 = np.asarray(base_arrays["log_density"])
    q = np.asarray(full_q)
    logs = np.asarray(full_logq)
    if q.ndim != 3 or q.shape[1:] != (3, 2) or logs.shape != (len(q),):
        raise ValueError("full query arrays have invalid shapes")
    n0 = len(q0)
    if suffix_start != n0 or len(q) <= n0 or not np.array_equal(q[:n0], q0) or not np.array_equal(logs[:n0], l0):
        raise ValueError("full query/log-density prefix differs from completed run")
    out = {"q": q.copy(), "log_density": logs.copy()}
    for name in REQUIRED_ARRAYS[2:]:
        value = np.asarray(base_arrays[name])
        if len(value) != n0:
            raise ValueError("base prediction length mismatch")
        shape = (len(q),) + value.shape[1:]
        out[name] = np.empty(shape, dtype=value.dtype)
        out[name][:n0] = value
    calls = []
    for start in range(n0, len(q), batch_size):
        stop = min(start + batch_size, len(q))
        values = predict_suffix(start, stop, q[start:stop], logs[start:stop])
        if not isinstance(values, dict) or set(values) != set(REQUIRED_ARRAYS[2:]):
            raise ValueError("suffix prediction schema mismatch")
        for name in REQUIRED_ARRAYS[2:]:
            value = np.asarray(values[name])
            if value.shape != out[name][start:stop].shape or not np.isfinite(value).all():
                raise ValueError("suffix prediction shape or finiteness mismatch")
            out[name][start:stop] = value
        calls.append((start, stop))
        if on_batch is not None:
            on_batch(start, stop)
    if not all(np.isfinite(value).all() for value in out.values()):
        raise ValueError("extended arrays contain nonfinite values")
    return out, calls


def validate_run_locations(model_path, out, power):
    """Validate user-facing path/resource bounds before loading data."""
    model = _path(model_path)
    dest = _path(out)
    if (not model.is_relative_to(HERE) or model.is_symlink()
            or not dest.parent == HERE or dest.exists()):
        raise ValueError("model must be below the project root and output must be a new direct child")
    if not 12 <= power <= 18:
        raise ValueError("target power must be in 12..18")
    return model, dest


def _numerical(records, powers):
    return v2.numerical(records, powers)


def run(model_path, out, power=17, bins=1024, resume_from=None):
    model_path, dest = validate_run_locations(model_path, out, power)
    if not model_path.is_file():
        raise ValueError("candidate model is missing")
    context = models.load_snapshot(SNAPSHOT, SNAPSHOT_SHA)
    model_sha = sha(model_path)
    model_manifest = read(model_path.parent / "manifest.json")
    if model_manifest.get("payloads", {}).get(model_path.name) != model_sha:
        raise ValueError("changed candidate model")
    candidate = read(model_path)
    ids = [r["id"] for r in context["rows"] if r["linker"] == "NTB"]
    if candidate.get("training_ids") != ids or candidate.get("n_samples") != 460:
        raise ValueError("candidate training provenance mismatch")
    resume = None
    if resume_from is not None:
        resume = validate_resume(resume_from, _rel(model_path), model_sha, bins=bins, target_power=power)
    source_names = (Path(__file__).name, Path(v2.__file__).name,
                    "angular_orientation_residual_v1_20261129.py", "closed_loop_models_v4_20261127.py",
                    "ring_separable_proposal_v1_20261129.py", "separable_boltzmann_proposal_v1_20261124.py",
                    "periodic_mixture_importance_v1_20261124.py", "equivariant_angle_residual_20261120.py",
                    "harmonic_linker_physical_map_20261123.py", "fast_linker_physical_map_20261123.py",
                    "ntb_ring_candidate_v1_20261126.py", "ntb_full_symmetry_support_v1_20261129.py",
                    "diagnose_joint_importance_population_v1_20261124.py")
    sources = {name: sha(HERE / name) for name in source_names}
    inputs = dict(context["input_pins"])
    inputs[_rel(model_path)] = model_sha
    inputs[_rel(model_path.parent / "manifest.json")] = sha(model_path.parent / "manifest.json")
    if resume is not None:
        inputs.update({f"{resume['root'].name}/{name}": digest for name, digest in resume["manifest"]["payloads"].items()})
        inputs[f"{resume['root'].name}/manifest.json"] = sha(resume["root"] / "manifest.json")
    dest.mkdir()
    def save(name, obj):
        (dest / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save("run_intent.json", {"started_utc": datetime.now(timezone.utc).isoformat(),
                             "source_pins": sources, "input_pins": inputs, "power": power, "bins": bins,
                             "resume_from": None if resume is None else resume["root"].name,
                             "no_new_DFT": True, "scientific_acceptance": False, "model_adoption": False})
    physical = context["angles"]["NTB"]["physical"]
    mapper = HarmonicLinkerPhysicalMap(physical)
    proposal_model = context["energy"]["NTB"]["models"]["separable"]
    proposal_api = proposal if proposal_model.get("input_representation") == "ntb_ring_half_turn_v1" else raw_proposal
    spec = proposal_api.build(proposal_model, bins=bins)
    save("proposal.json", spec); save("physical_parity.json", mapper.parity_report)
    training = np.asarray([r["q"] for r in context["rows"] if r["linker"] == "NTB"], float)
    powers = (power-2, power-1, power)
    records, probes = [], []
    progress = {"stage":"initializing","target_power":power,"completed":[],"scientific_acceptance":False}
    save("progress.json", progress)
    completed_progress = []
    for seed in SEEDS:
        q, logq = proposal_api.draw(spec, power, seed)
        base_arrays = None
        if resume is not None:
            base_arrays = _load_arrays(resume["root"] / f"ntb_seed{seed}.npz", resume["expected_n"])
            if not np.array_equal(q[:resume["expected_n"]], base_arrays["q"]):
                raise ValueError("regenerated query prefix differs from completed v2 run")
            if not np.array_equal(logq[:resume["expected_n"]], base_arrays["log_density"]):
                raise ValueError("regenerated density prefix differs from completed v2 run")
            suffix_start = resume["expected_n"]
        else:
            base_arrays = {name: np.empty((0,) + ((3,2) if name == "q" else (3,) if name.startswith("raw_") else ())) for name in REQUIRED_ARRAYS}
            suffix_start = 0
        def evaluate(start, stop, part, partlog):
            b = mapper.predict_cos2(part); mapped = ring_map(part)
            energy = np.asarray(models.predict_energy(context["energy"]["NTB"]["selected_model"], part), float)
            new = np.asarray(orientation.predict(candidate, mapped, b, return_raw=True)["raw_cos2"], float)
            old = np.asarray(old_predict(context["angles"]["NTB"]["residual"], mapped, b, return_raw=True)["raw_cos2"], float)
            dist = nearest(part, training)
            return {"energy_coupled":energy,"raw_orientation":new,"raw_primary":old,
                    "raw_physical":np.asarray(b,float),"nearest_full_symmetry_rms_deg":np.asarray(dist,float)}
        new_count = 0
        def report_batch(start, stop):
            nonlocal new_count
            new_count = stop - suffix_start
            if resume is not None and (new_count % 4096 == 0 or stop == len(q)):
                progress["stage"] = "extending_suffix"
                progress["completed"] = completed_progress + [{"seed": seed,
                    "prefix_points": suffix_start, "new_points_completed": new_count,
                    "total_target_points": len(q)}]
                save("progress.json", progress)
        arrays, calls = extend_arrays(base_arrays, q, logq, suffix_start, evaluate, 256, report_batch)
        if np.any((arrays["raw_orientation"] < 0) | (arrays["raw_orientation"] > 1)):
            raise ValueError("Invalid bounded angle output")
        np.savez_compressed(dest / f"ntb_seed{seed}.npz", **arrays)
        for p in powers:
            n = 2**p
            for mode, raw in (("orientation", arrays["raw_orientation"]), ("previous_cos2", arrays["raw_primary"]), ("physical_only_sensitivity", arrays["raw_physical"])):
                value = summarize(arrays["energy_coupled"][:n], raw[:n], arrays["nearest_full_symmetry_rms_deg"][:n], arrays["log_density"][:n])
                if mode == "orientation":
                    theta = np.rad2deg(np.arccos(np.sqrt(raw[:n,0]))); w = normalized_weights(arrays["energy_coupled"][:n], arrays["log_density"][:n])
                    value["angle_perturbation_sensitivity_not_confidence_interval"] = {str(e): [float(w[(theta>=46.4+e)&(theta<=56.4-e)].sum()), float(w[(theta>=46.4-e)&(theta<=56.4+e)].sum())] for e in (1.,2.,3.)}
                records.append({"seed":seed,"power":p,"angle_mode":mode,"family":"coupled",**value})
        w = normalized_weights(arrays["energy_coupled"], arrays["log_density"]); theta = np.rad2deg(np.arccos(np.sqrt(arrays["raw_orientation"][:,0])))
        edge = np.minimum(abs(theta-46.4), abs(theta-56.4)); score = w*np.exp(-.5*(edge/2.)**2)*(arrays["nearest_full_symmetry_rms_deg"]>=2.25)
        probes.extend({"seed":seed,"index":int(i),"q":q[i].tolist(),"angle_deg":float(theta[i]),"energy_kcal_mol":float(arrays["energy_coupled"][i]),"normalized_weight":float(w[i]),"full_symmetry_distance_deg":float(arrays["nearest_full_symmetry_rms_deg"][i]),"influence_score":float(score[i]),"status":"model_query_only_not_contact_screened_or_submitted"} for i in np.argsort(-score)[:20])
        completed_progress.append({"seed":seed,"prefix_points":suffix_start,
            "new_points_completed":len(q)-suffix_start,"total_target_points":len(q)})
        progress["stage"] = "seed_complete"; progress["completed"] = list(completed_progress); save("progress.json", progress)
        print(json.dumps({"seed":seed,"n":len(q),"P_conditional":records[-3]["named_arm0_probability"],"ESS":records[-3]["effective_sample_size"],"stage":"seed_complete"}), flush=True)
    result = {"created_utc":datetime.now(timezone.utc).isoformat(),"snapshot":SNAPSHOT,"snapshot_manifest_sha256":SNAPSHOT_SHA,"angle_model":_rel(model_path),"temperature_K":378.15,"target_angle_deg":51.4,"half_width_deg":5.,"powers":powers,"bins":bins,"measure":"uniform product over all six raw signed torsions, full360 degrees","branch_scope":"conditional on represented proton/core optimization branches, no start-count statistical weights","proposal_role":"sampling efficiency only; exact density correction and full coupled energy in every weight","records":records,"numerical_checks":_numerical(records,powers),"support_distance_scope":"exact minimum raw circular RMS under all48 paired-half-turn/C3/global-mirror operations","scientific_acceptance":False,"accepted_probability":None,"model_adoption":False,"no_new_DFT":True,"full_solution_free_energy_claim":False,"interpretation":"Conditional reduced-torsion population; numerical/support diagnostics do not establish branch/model uncertainty or prospective validation.","resumed_from":None if resume is None else resume["root"].name}
    save("evaluation.json", result); save("boundary_influence_queries.json", {"queries":probes,"submitted":False})
    if any(sha(_path(n)) != v for n,v in {**inputs,**sources}.items()): raise ValueError("Changed input/source")
    progress["stage"] = "complete"; progress["completed"] = list(completed_progress); save("progress.json", progress)
    save("manifest.json", {"payloads":{p.name:sha(p) for p in dest.iterdir() if p.is_file()},"source_pins":sources,"input_pins":inputs,"scientific_acceptance":False,"model_adoption":False,"accepted_probability":None})
    print(json.dumps({"out":dest.name,"manifest_sha256":sha(dest/"manifest.json"),"checks":result["numerical_checks"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True); parser.add_argument("--out", required=True)
    parser.add_argument("--power", type=int, default=17); parser.add_argument("--bins", type=int, default=1024)
    parser.add_argument("--resume-from")
    args = parser.parse_args(); run(args.model,args.out,args.power,args.bins,args.resume_from)
