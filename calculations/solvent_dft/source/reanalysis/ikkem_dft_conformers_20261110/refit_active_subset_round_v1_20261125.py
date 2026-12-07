"""Complete r26 active-subset refit with exact inactive-cohort preservation."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import score_active_subset_round_v1_20261125 as scorer
import refit_solvent_successor_round_20261122 as base

HERE = Path(__file__).resolve().parent
sha256 = scorer.sha256
_require = scorer._require


def preflight(round_dir: Path | str, lock_sha256: str) -> dict:
    return scorer.preflight(round_dir, lock_sha256)


def validate_score(score: dict, sm: dict, fs: Path, ctx: dict) -> None:
    _require(set(sm.get("payloads", {})) == {"evaluation.json"} and
             sm["payloads"]["evaluation.json"] == sha256(fs / "evaluation.json"),
             "Score payload hash/schema mismatch")
    for field in ("round_id", "protocol_id", "selection_protocol_id"):
        _require(score.get(field) == ctx[field] and sm.get(field) == ctx[field], f"Score binding mismatch: {field}")
    for field in ("round_dir", "lock_sha256", "manifest_sha256", "primary_family_map", "primary_angle_map", "source_snapshot"):
        _require(score.get(field) == ctx[field], f"Score binding mismatch: {field}")
    for field in ("quotas", "active_linkers", "zero_quota_linkers"):
        _require(score.get(field) == ctx[field] and sm.get(field) == ctx[field], f"Score active-subset binding mismatch: {field}")
    _require(score.get("round_complete") is True and score.get("accepted_count") == 14 and
             score.get("rejected_count") == 0 and score.get("pending_count") == 0,
             "Complete refit requires fourteen accepted active observations")
    _require(score.get("score_before_any_refit") is True and score.get("scoring_only") is True and
             score.get("refit_performed") is False and score.get("model_promotion") is False and
             score.get("scientific_acceptance") is False, "Score is not an immutable pre-refit evaluation")
    points = score.get("pointwise")
    _require(isinstance(points, list) and len(points) == 14 and
             {p.get("index") for p in points} == set(range(14)) and
             len({p.get("job") for p in points}) == 14 and
             all(p.get("linker") == "NTB" for p in points), "Incomplete/invalid active score identities")
    expected = {index: (name, job["linker"]) for name, (index, job) in ctx["jobs"].items()}
    _require(all((p["job"], p["linker"]) == expected[p["index"]] for p in points),
             "Score observation identity mismatch")
    audit = HERE / score["audit"]
    _require(audit.parent == HERE / ctx["round_dir"] and score.get("audit_sha256") == sha256(audit) and
             sm.get("input_pins", {}).get(score["audit"]) == sha256(audit),
             "Score audit is not exactly pinned")


def evaluate(round_dir: Path | str, lock_sha256: str, frozen_score: Path | str,
             out: Path | str) -> dict:
    ctx = preflight(round_dir, lock_sha256)
    fs = scorer.direct_child(frozen_score, "Frozen score")
    dest = scorer.direct_child(out, "Output", exists=False)
    sm = scorer.base._json(fs / "manifest.json")
    source_pins = scorer.verify_pins(sm.get("source_pins"), "Score sources")
    input_pins = scorer.verify_pins(sm.get("input_pins"), "Score inputs")
    score = scorer.base._json(fs / "evaluation.json")
    validate_score(score, sm, fs, ctx)
    replay = scorer.evaluate(HERE / ctx["round_dir"], lock_sha256, HERE / score["audit"])
    for field in ("pointwise", "linkers", "accepted_count", "rejected_count", "pending_count",
                  "round_complete", "terminal_complete", "evidence_archives", "audit_sha256"):
        _require(score.get(field) == replay.get(field), f"Frozen score replay differs: {field}")
    source_rows = list(ctx["model_context"]["rows"])
    ids = {r["id"] for r in source_rows}
    _require(len(ids) == len(source_rows), "Source contains duplicate IDs")
    jobs = {j["job"]: j for j in ctx["manifest"]["jobs"]}
    additions = []
    for p in sorted(score["pointwise"], key=lambda x: x["index"]):
        name = p["job"]
        _require(name not in ids, f"Observation already assimilated: {name}")
        addition = base._row_geometry(score, ctx, p["index"], jobs[name])
        addition["input_signed_torsions_deg"] = jobs[name]["input_signed_torsions_deg"]
        additions.append(addition); ids.add(name)
    rows = source_rows + additions
    _require(len(rows) == len(source_rows) + 14 and len(ids) == len(rows), "Refit append/count identity mismatch")
    dest.mkdir()
    commitment = {"created_utc": datetime.now(timezone.utc).isoformat(), "round_id": ctx["round_id"],
                  "score_evaluation_sha256": sha256(fs / "evaluation.json"),
                  "score_manifest_sha256": sha256(fs / "manifest.json"), "scoring_before_fit": True,
                  "new_observations": 14, "source_training_counts": dict(Counter(r["linker"] for r in source_rows)),
                  "output_training_counts": dict(Counter(r["linker"] for r in rows)),
                  "active_linkers": ctx["active_linkers"], "zero_quota_linkers": ctx["zero_quota_linkers"],
                  "inactive_models_preserved_exactly": True, "prospective_gates_not_inferred_from_training": True}
    cp = dest / "pre_refit_commitment.json"
    cp.write_text(json.dumps(commitment, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    energy, angles = scorer.refit_models_preserving_inactive(ctx, rows)
    _require(set(energy) == set(ctx["model_context"]["energy"]) == set(ctx["all_linkers"]), "Refit energy linker map changed")
    _require(set(angles) == set(ctx["model_context"]["angles"]) == set(ctx["all_linkers"]), "Refit angle linker map changed")
    for linker in ctx["all_linkers"]:
        actual_ids = [r["id"] for r in rows if r["linker"] == linker]
        _require(energy[linker].get("training_ids") == actual_ids and angles[linker].get("training_ids") == actual_ids,
                 f"Refit model row identity mismatch: {linker}")
        if linker in ctx["zero_quota_linkers"]:
            _require(energy[linker] == ctx["model_context"]["energy"][linker] and
                     angles[linker] == ctx["model_context"]["angles"][linker],
                     f"Inactive model payload changed: {linker}")
        else:
            _require(energy[linker]["selected_family"] == ctx["primary_family_map"][linker] and
                     angles[linker]["primary"] == ctx["primary_angle_map"][linker],
                     "Active refit changed primary protocol")
    evaluation = {"schema_version": 2, "created_utc": datetime.now(timezone.utc).isoformat(),
                  "round_id": ctx["round_id"], "operation": "ACTIVE_SUBSET_REFIT_NO_NEW_PRIMARY_VALIDATION",
                  "protocol_id": ctx["protocol_id"], "selection_protocol_id": ctx["selection_protocol_id"],
                  "quotas": ctx["quotas"], "active_linkers": ctx["active_linkers"],
                  "zero_quota_linkers": ctx["zero_quota_linkers"], "n_training": len(rows),
                  "training_counts": dict(Counter(r["linker"] for r in rows)), "new_observations": 14,
                  "score_evaluation_sha256": commitment["score_evaluation_sha256"], "scoring_before_fit": True,
                  "source_snapshot": ctx["source_snapshot"], "population_established": False,
                  "prospective_gates_not_inferred_from_training": True, "scientific_acceptance": False}
    payload = {"training_data.json": rows, "energy_models.json": energy, "angle_models.json": angles, "evaluation.json": evaluation}
    for name, value in payload.items():
        (dest / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    sources = scorer.merge_pins(ctx["source_pins"], source_pins, scorer.base._current_import_closure())
    sources[Path(__file__).name] = sha256(Path(__file__))
    inputs = scorer.merge_pins(ctx["input_pins"], input_pins)
    for p in (fs / "evaluation.json", fs / "manifest.json", cp):
        inputs = scorer.merge_pins(inputs, {scorer.base._relative(p): sha256(p)})
    manifest = {"schema_version": 2, "payloads": {name: sha256(dest / name) for name in payload},
                "source_pins": sources, "input_pins": inputs, "round_id": ctx["round_id"],
                "protocol_id": ctx["protocol_id"], "selection_protocol_id": ctx["selection_protocol_id"],
                "quotas": ctx["quotas"], "active_linkers": ctx["active_linkers"],
                "zero_quota_linkers": ctx["zero_quota_linkers"], "scope": "ACTIVE_SUBSET_REFIT_NO_NEW_PRIMARY_VALIDATION",
                "score_evaluation_sha256": commitment["score_evaluation_sha256"], "scientific_acceptance": False}
    (dest / "snapshot_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"out": dest.name, "round_id": ctx["round_id"], "n_training": len(rows),
            "training_counts": evaluation["training_counts"], "manifest_sha256": sha256(dest / "snapshot_manifest.json"),
            "score_evaluation_sha256": commitment["score_evaluation_sha256"], "scientific_acceptance": False}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--round-dir", type=Path, required=True); p.add_argument("--lock-sha256", required=True)
    p.add_argument("--preflight", action="store_true"); p.add_argument("--frozen-score", type=Path); p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.preflight:
        _require(a.frozen_score is None and a.out is None, "Preflight takes no score/output")
        print(json.dumps(preflight(a.round_dir, a.lock_sha256), default=str))
    else:
        _require(a.frozen_score is not None and a.out is not None, "Refit needs frozen score/output")
        print(json.dumps(evaluate(a.round_dir, a.lock_sha256, a.frozen_score, a.out)))


if __name__ == "__main__":
    main()
