"""Successor model interface with an explicit NTB ring-coordinate route.

The historical v3 interface is left untouched.  A marked NTB energy model
stores its GP coordinates in the paired-half-turn representation
``T(phi, psi) = (2 phi, phi + psi)`` (periodically wrapped).  Raw molecular
torsions remain the public query and training-row representation.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

import closed_loop_models_v3_20261123 as v3
from torsion_energy_gp_20261120 import fit, predict
from physical_angle_map_20261120 import predict as physical_predict
from equivariant_angle_residual_20261120 import fit as residual_fit, predict as residual_predict
from ntb_ring_candidate_v1_20261126 import ring_map

HERE = v3.HERE
DIMS = v3.DIMS
PAYLOADS = v3.PAYLOADS
NTB_RING_MARKER = "ntb_ring_half_turn_v1"
NTB_RING_PROTOCOL = "NTB_RING_PRIMARY_V1_20261127"

sha = v3.sha
read = v3.read
safe_path = v3.safe_path
verify_pins = v3.verify_pins


def _model_array(model, name):
    try:
        x = np.asarray(model[name], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Malformed model.{name}") from exc
    if x.ndim == 0 or not np.isfinite(x).all():
        raise ValueError(f"Malformed model.{name}")
    return x


def _marked(model):
    marker = model.get("input_representation")
    if marker is None:
        return False
    if marker != NTB_RING_MARKER:
        raise ValueError("unknown input_representation marker")
    return True


def _model_q(linker, model, raw_q):
    if _marked(model):
        if linker != "NTB":
            raise ValueError("NTB ring representation is only valid for NTB")
        return ring_map(raw_q)
    return np.asarray(raw_q, dtype=float)


def _validate_model_training(linker, model, raw_rows):
    marked = _marked(model)
    raw_q = np.asarray([r["q"] for r in raw_rows], dtype=float)
    expected_x = _model_q(linker, model, raw_q)
    x = _model_array(model, "X")
    y = _model_array(model, "y")
    if x.shape != expected_x.shape or not np.allclose(x, expected_x, atol=0, rtol=0):
        raise ValueError("Model training array mismatch")
    expected_y = np.asarray([r["energy_kcal_mol"] for r in raw_rows], dtype=float)
    if y.shape != expected_y.shape or not np.allclose(y, expected_y, atol=0, rtol=0):
        raise ValueError("Model energy array mismatch")
    anchor = np.asarray(model.get("anchor_q"), dtype=float)
    if anchor.shape != (3, DIMS[linker]) or not np.isfinite(anchor).all():
        raise ValueError("Invalid model anchor_q")
    return marked


def _ring_residual_training_X(raw_q):
    """Expected canonical-block coordinates for the NTB ring residual."""
    mapped = ring_map(np.asarray(raw_q, dtype=float))
    return np.concatenate(
        [np.roll(mapped, -arm, axis=1).reshape(len(mapped), -1)
         for arm in range(3)], axis=0)


def _validate_ring_angle_entry(entry, raw_rows, protocol):
    """Validate the optional ring residual's mapped training coordinates."""
    mode = entry.get("primary")
    if mode != "physical_plus_ring_equivariant_residual":
        return
    if protocol != NTB_RING_PROTOCOL:
        raise ValueError("NTB ring angle residual requires NTB ring protocol")
    residual = entry.get("residual")
    if not isinstance(residual, dict):
        raise ValueError("NTB ring angle residual model is missing")
    expected = _ring_residual_training_X(np.asarray([r["q"] for r in raw_rows], dtype=float))
    train_x = np.asarray(residual.get("train_X"), dtype=float)
    if train_x.shape != expected.shape or not np.allclose(train_x, expected, atol=0, rtol=0):
        raise ValueError("NTB ring angle residual training array mismatch")


def load_snapshot(path, expected_sha):
    p = Path(path)
    p = (HERE / p if not p.is_absolute() else p).resolve()
    if p.parent != HERE or p.is_symlink() or not p.is_dir():
        raise ValueError("Snapshot must be direct child")
    manifest_path = p / "snapshot_manifest.json"
    if sha(manifest_path) != expected_sha:
        raise ValueError("Snapshot manifest hash mismatch")
    manifest = read(manifest_path)
    if set(manifest.get("payloads", {})) != PAYLOADS:
        raise ValueError("Snapshot payload set mismatch")
    source_pins = verify_pins(manifest.get("source_pins", {}))
    input_pins = verify_pins(manifest.get("input_pins", {}))
    for name, digest in manifest["payloads"].items():
        file = p / name
        if sha(file) != digest:
            raise ValueError(f"Changed snapshot payload {name}")
        input_pins[f"{p.name}/{name}"] = digest
    input_pins[f"{p.name}/snapshot_manifest.json"] = expected_sha
    rows = read(p / "training_data.json")
    energy = read(p / "energy_models.json")
    angles = read(p / "angle_models.json")
    ids = [r.get("id") for r in rows]
    if not rows or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Nonunique source IDs")
    linkers = set(r.get("linker") for r in rows)
    if not linkers <= set(DIMS) or set(energy) != linkers or set(angles) != linkers:
        raise ValueError("Linker set mismatch")
    for row in rows:
        q = np.asarray(row.get("q"), dtype=float)
        xyz = np.asarray(row.get("xyz"), dtype=float)
        if q.shape != (3, DIMS[row["linker"]]) or not np.isfinite(q).all():
            raise ValueError("Invalid geometry/q")
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError("Invalid geometry/q")
        if not np.isfinite(float(row.get("energy_kcal_mol"))):
            raise ValueError("Invalid energy")
    marked_snapshot = False
    protocol = manifest.get("protocol_id")
    for linker in linkers:
        linker_rows = [r for r in rows if r["linker"] == linker]
        training_ids = [r["id"] for r in linker_rows]
        entry = energy[linker]
        if entry.get("training_ids") != training_ids or angles[linker].get("training_ids") != training_ids:
            raise ValueError("Training ID mismatch")
        if entry.get("selected_family") not in entry.get("models", {}):
            raise ValueError("Selected family missing")
        if entry.get("selected_model") != entry["models"][entry["selected_family"]]:
            raise ValueError("Selected model mismatch")
        if entry.get("reference_id") not in training_ids:
            raise ValueError("Unknown reference")
        for family, model in entry["models"].items():
            if model.get("form", [None, None, None])[0] != family or model["form"][2] != 360.0:
                raise ValueError("Invalid periodic family")
            marked_snapshot |= _validate_model_training(linker, model, linker_rows)
        if linker == "NTB":
            _validate_ring_angle_entry(angles[linker], linker_rows, protocol)
            if angles[linker].get("primary") == "physical_plus_ring_equivariant_residual":
                selected = entry["models"][entry["selected_family"]]
                if not _marked(selected):
                    raise ValueError("NTB ring angle residual requires marked coupled energy model")
    if marked_snapshot and protocol != NTB_RING_PROTOCOL:
        raise ValueError("Marked NTB snapshot requires NTB ring protocol")
    return {"root": p, "rows": rows, "energy": energy, "angles": angles,
            "manifest": manifest, "source_pins": source_pins, "input_pins": input_pins}


def load_context(round_dir):
    p = Path(round_dir)
    p = (HERE / p if not p.is_absolute() else p).resolve()
    if p.parent != HERE or not p.is_dir():
        raise ValueError("Round must be direct child")
    context = read(p / "closed_loop_context.json")
    snapshot = load_snapshot(context["source_snapshot"], context["source_snapshot_manifest_sha256"])
    energy = read(p / context["energy_models_file"])
    angles = read(p / context["angle_models_file"])
    if energy != snapshot["energy"] or angles != snapshot["angles"]:
        raise ValueError("Frozen model copy differs from source")
    if context.get("protocol_id") != snapshot["manifest"].get("protocol_id"):
        raise ValueError("Protocol identity mismatch")
    if context.get("kind") not in ("joint", "btc") or (set(energy) == {"BTC"}) != (context["kind"] == "btc"):
        raise ValueError("Round kind mismatch")
    return {**snapshot, "root": p, "round_dir": p, "context": context, "source": snapshot}


def _energy_prediction(linker, model, Q):
    return predict(model, _model_q(linker, model, Q))


def predict_energy(model, raw_Q):
    """Predict an energy model from raw torsions.

    This small public adapter is used by candidate-generation code that has a
    model object but not the enclosing linker map.  A marked model is by
    protocol an NTB model and is mapped through ``T``; an unmarked historical
    model receives raw coordinates unchanged.
    """
    Q = np.asarray(raw_Q, dtype=float)
    if Q.ndim != 3 or Q.shape[1:] not in ((3, 1), (3, 2), (3, 3)) or not np.isfinite(Q).all():
        raise ValueError("Invalid raw energy query shape")
    if _marked(model):
        if Q.shape[2] != 2:
            raise ValueError("Marked NTB energy model requires two torsions per arm")
        Q = ring_map(Q)
    return predict(model, Q)


def forecast(ctx, linker, Q):
    Q = np.asarray(Q, dtype=float)
    if linker not in DIMS or Q.ndim != 3 or Q.shape[1:] != (3, DIMS[linker]) or not np.isfinite(Q).all():
        raise ValueError("Invalid query shape")
    energy_entry = ctx["energy"][linker]
    angle_entry = ctx["angles"][linker]
    predictions = {family: _energy_prediction(linker, model, Q)
                   for family, model in energy_entry["models"].items()}
    mode = angle_entry["primary"]
    if mode == "physical_only":
        result = physical_predict(angle_entry["physical"], Q, return_raw=True)
        angles, raw = result["angles_deg"], result["raw_cos2"]
    elif mode == "physical_plus_ring_equivariant_residual":
        if linker != "NTB":
            raise ValueError("ring angle residual is only valid for NTB")
        baseline = physical_predict(angle_entry["physical"], Q, return_raw=True)["raw_cos2"]
        result = residual_predict(angle_entry["residual"], ring_map(Q), baseline, return_raw=True)
        angles, raw = result["angles_deg"], result["raw_cos2"]
    elif mode == "physical_plus_equivariant_residual":
        baseline = physical_predict(angle_entry["physical"], Q, return_raw=True)["raw_cos2"]
        result = residual_predict(angle_entry["residual"], Q, baseline, return_raw=True)
        angles, raw = result["angles_deg"], result["raw_cos2"]
    elif mode == "physical_plus_bounded_harmonic_residual":
        from bounded_harmonic_angle_20261123 import predict_entry
        angles, raw = predict_entry(angle_entry, Q)
    elif mode == "physical_plus_signed_bounded_residual":
        from signed_bounded_angle_residual_20261123 import predict_entry
        angles, raw = predict_entry(angle_entry, Q)
    elif mode == "physical_plus_endpoint_blended_signed_residual":
        from endpoint_blended_angle_residual_20261123 import predict_entry
        angles, raw = predict_entry(angle_entry, Q)
    else:
        from diagnose_angle_update_20261123 import predict_entry
        angles, raw = predict_entry(angle_entry, Q)
    return {"energy": predictions, "angles": np.asarray(angles, float), "raw_cos2": np.asarray(raw, float)}


def refit_models(ctx, rows):
    energy, angles = {}, {}
    for linker, old_entry in ctx["energy"].items():
        linker_rows = [r for r in rows if r["linker"] == linker]
        raw_q = np.asarray([r["q"] for r in linker_rows], dtype=float)
        y = np.asarray([r["energy_kcal_mol"] for r in linker_rows], dtype=float)
        reference_id = old_entry["reference_id"]
        if not any(r["id"] == reference_id for r in linker_rows):
            raise ValueError("Reference ID disappeared during refit")
        new_entry = copy.deepcopy(old_entry)
        models = {}
        for family, old_model in old_entry["models"].items():
            marked = _marked(old_model)
            train_q = ring_map(raw_q) if marked else raw_q
            # Keep the frozen anchor byte-for-byte.  For marked models this is
            # already a mapped coordinate, but recomputing it would silently
            # change the protocol if the reference representation evolves.
            anchor = np.asarray(old_model["anchor_q"], float)
            fit_model = fit(train_q, y, old_model["form"], anchor, noise=old_model["noise_kcal_mol"])
            if marked:
                fit_model["input_representation"] = NTB_RING_MARKER
            models[family] = fit_model
        new_entry["models"] = models
        new_entry["selected_model"] = models[new_entry["selected_family"]]
        new_entry["training_ids"] = [r["id"] for r in linker_rows]
        energy[linker] = new_entry
        angle_entry = copy.deepcopy(ctx["angles"][linker])
        mode = angle_entry["primary"]
        if mode == "physical_plus_ring_equivariant_residual":
            from summarize_coupled_geometry_20261120 import arm_angles
            from btc_torsion_geometry_20261120 import btc_arm_angles
            actual = np.asarray([btc_arm_angles(np.asarray(r["xyz"])) if linker == "BTC" else arm_angles(np.asarray(r["xyz"]), linker) for r in linker_rows])
            baseline = physical_predict(angle_entry["physical"], raw_q, return_raw=True)["raw_cos2"]
            old_residual = angle_entry["residual"]
            angle_entry["residual"] = residual_fit(ring_map(raw_q), actual, baseline,
                                                    scale=old_residual["scale"], noise=old_residual["noise"])
            angle_entry["training_ids"] = [r["id"] for r in linker_rows]
            angles[linker] = angle_entry
        elif mode == "physical_plus_signed_bounded_residual":
            from signed_bounded_angle_residual_20261123 import refit_entry
            angles[linker] = refit_entry(angle_entry, linker_rows, linker)
        elif mode == "physical_plus_endpoint_blended_signed_residual":
            from endpoint_blended_angle_residual_20261123 import refit_entry
            angles[linker] = refit_entry(angle_entry, linker_rows, linker)
        elif mode == "physical_plus_bounded_harmonic_residual":
            from bounded_harmonic_angle_20261123 import refit_entry
            angles[linker] = refit_entry(angle_entry, linker_rows, linker)
        elif mode not in ("physical_only", "physical_plus_equivariant_residual"):
            from diagnose_angle_update_20261123 import refit_entry
            angles[linker] = refit_entry(angle_entry, linker_rows, linker)
        else:
            from summarize_coupled_geometry_20261120 import arm_angles
            from btc_torsion_geometry_20261120 import btc_arm_angles
            actual = np.asarray([btc_arm_angles(np.asarray(r["xyz"])) if linker == "BTC" else arm_angles(np.asarray(r["xyz"]), linker) for r in linker_rows])
            baseline = physical_predict(angle_entry["physical"], raw_q, return_raw=True)["raw_cos2"]
            if angle_entry.get("residual") is not None:
                old_residual = angle_entry["residual"]
                angle_entry["residual"] = residual_fit(raw_q, actual, baseline, scale=old_residual["scale"], noise=old_residual["noise"])
            angle_entry["training_ids"] = [r["id"] for r in linker_rows]
            angles[linker] = angle_entry
    return energy, angles


__all__ = ["HERE", "DIMS", "PAYLOADS", "NTB_RING_MARKER", "NTB_RING_PROTOCOL", "sha", "read", "safe_path", "verify_pins", "load_snapshot", "load_context", "predict_energy", "forecast", "refit_models"]
