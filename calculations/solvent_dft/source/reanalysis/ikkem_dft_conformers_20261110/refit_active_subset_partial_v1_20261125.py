"""Append-only partial r26 active-subset refit with inactive-map preservation."""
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


def _partition(score: dict, ctx: dict) -> tuple[dict[int, dict], dict[int, dict], dict[int, dict]]:
    jobs = {index: (name, job) for name, (index, job) in ctx["jobs"].items()}
    expected = set(jobs); groups = {}; seen: set[int] = set()
    accepted_records = score.get("accepted", score.get("pointwise"))
    _require(isinstance(accepted_records, list), "Score accepted/pointwise partition missing")
    for label, records in (("accepted", accepted_records), ("rejected", score.get("rejected")), ("pending", score.get("pending"))):
        _require(isinstance(records, list), f"Score {label} partition missing")
        group = {}
        for row in records:
            _require(isinstance(row, dict) and type(row.get("index")) is int, f"Malformed score {label} row")
            i = row["index"]; _require(i in expected and i not in seen, f"Overlapping/out-of-range {label} index")
            name, job = jobs[i]
            _require(row.get("job") == name and row.get("linker") == job["linker"], f"Score {label} identity mismatch")
            seen.add(i); group[i] = row
        groups[label] = group
    _require(seen == expected and score.get("accepted_count") == len(groups["accepted"]) and
             score.get("rejected_count") == len(groups["rejected"]) and score.get("pending_count") == len(groups["pending"]),
             "Accepted/rejected/pending do not partition all active jobs")
    _require(1 <= len(groups["accepted"]) < 14, "Partial score must have one to thirteen accepted observations")
    return groups["accepted"], groups["rejected"], groups["pending"]


def validate_score(score: dict, sm: dict, fs: Path, ctx: dict) -> tuple[dict[int, dict], dict[int, dict], dict[int, dict]]:
    _require(set(sm.get("payloads", {})) == {"evaluation.json"} and sm["payloads"]["evaluation.json"] == sha256(fs / "evaluation.json"),
             "Score payload hash/schema mismatch")
    for field in ("round_id", "protocol_id", "selection_protocol_id"):
        _require(score.get(field) == ctx[field] and sm.get(field) == ctx[field], f"Score binding mismatch: {field}")
    for field in ("round_dir", "lock_sha256", "manifest_sha256", "primary_family_map", "primary_angle_map", "source_snapshot",
                  "quotas", "active_linkers", "zero_quota_linkers"):
        _require(score.get(field) == ctx[field], f"Score binding mismatch: {field}")
    _require(score.get("round_complete") is False and score.get("scoring_only") is True and
             score.get("score_before_any_refit") is True and score.get("refit_performed") is False and
             score.get("model_promotion") is False and score.get("scientific_acceptance") is False,
             "Score is not an incomplete pre-refit score")
    accepted, rejected, pending = _partition(score, ctx)
    _require(score.get("terminal_complete") is False, "Complete terminal score cannot use partial refit")
    audit = HERE / score["audit"]
    _require(audit.parent == HERE / ctx["round_dir"] and score.get("audit_sha256") == sha256(audit) and
             sm.get("input_pins", {}).get(score["audit"]) == sha256(audit), "Score audit is not exactly pinned")
    return accepted, rejected, pending


def evaluate(round_dir: Path | str, lock_sha256: str, frozen_score: Path | str, out: Path | str) -> dict:
    ctx = preflight(round_dir, lock_sha256)
    fs = scorer.direct_child(frozen_score, "Frozen score"); dest = scorer.direct_child(out, "Output", exists=False)
    sm = scorer.base._json(fs / "manifest.json")
    source_pins = scorer.verify_pins(sm.get("source_pins"), "Score sources")
    input_pins = scorer.verify_pins(sm.get("input_pins"), "Score inputs")
    score = scorer.base._json(fs / "evaluation.json")
    accepted, rejected, pending = validate_score(score, sm, fs, ctx)
    replay = scorer.evaluate(HERE / ctx["round_dir"], lock_sha256, HERE / score["audit"])
    for field in ("pointwise", "linkers", "accepted_count", "rejected_count", "pending_count", "round_complete", "terminal_complete", "evidence_archives", "audit_sha256"):
        if field in score and field in replay:
            _require(score[field] == replay[field], f"Frozen partial score replay differs: {field}")
    source_rows = list(ctx["model_context"]["rows"]); ids = {r["id"] for r in source_rows}
    _require(len(ids) == len(source_rows), "Source contains duplicate IDs")
    jobs = {j["job"]: j for j in ctx["manifest"]["jobs"]}; additions = []
    for index in sorted(accepted):
        point = accepted[index]; name = point["job"]
        _require(name in jobs and name not in ids, f"Accepted observation duplicate/unknown: {name}")
        row = base._row_geometry(score, ctx, index, jobs[name]); row["input_signed_torsions_deg"] = jobs[name]["input_signed_torsions_deg"]
        additions.append(row); ids.add(name)
    rows = source_rows + additions
    _require(len(rows) == len(source_rows) + len(additions) and len(ids) == len(rows), "Partial append/count mismatch")
    dest.mkdir()
    pending_records = [pending[i] for i in sorted(pending)]; rejected_records = [rejected[i] for i in sorted(rejected)]
    commitment = {"created_utc": datetime.now(timezone.utc).isoformat(), "round_id": ctx["round_id"],
                  "score_evaluation_sha256": sha256(fs / "evaluation.json"), "score_manifest_sha256": sha256(fs / "manifest.json"),
                  "scoring_before_fit": True, "new_observations": len(additions),
                  "source_training_counts": dict(Counter(r["linker"] for r in source_rows)),
                  "output_training_counts": dict(Counter(r["linker"] for r in rows)), "partial": True,
                  "round_complete": False, "active_linkers": ctx["active_linkers"], "zero_quota_linkers": ctx["zero_quota_linkers"],
                  "pending_indices": sorted(pending), "rejected_indices": sorted(rejected),
                  "pending_records": pending_records, "rejected_records": rejected_records,
                  "inactive_models_preserved_exactly": True, "outstanding_original_coordinates_preserved": True,
                  "complete_refit_policy": "Rebuild from original source plus all fourteen active observations; never append this partial output twice."}
    cp = dest / "pre_refit_commitment.json"; cp.write_text(json.dumps(commitment, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    energy, angles = scorer.refit_models_preserving_inactive(ctx, rows)
    _require(set(energy) == set(ctx["model_context"]["energy"]) and set(angles) == set(ctx["model_context"]["angles"]), "Partial linker map changed")
    for linker in ctx["all_linkers"]:
        ids_l = [r["id"] for r in rows if r["linker"] == linker]
        _require(energy[linker]["training_ids"] == ids_l and angles[linker]["training_ids"] == ids_l, f"Partial refit identity mismatch: {linker}")
        if linker in ctx["zero_quota_linkers"]:
            _require(energy[linker] == ctx["model_context"]["energy"][linker] and angles[linker] == ctx["model_context"]["angles"][linker],
                     f"Inactive model payload changed: {linker}")
        else:
            _require(energy[linker]["selected_family"] == ctx["primary_family_map"][linker] and angles[linker]["primary"] == ctx["primary_angle_map"][linker],
                     "Partial refit changed active primary protocol")
    evaluation = {"schema_version": 2, "created_utc": datetime.now(timezone.utc).isoformat(), "round_id": ctx["round_id"],
                  "operation": "ACTIVE_SUBSET_PARTIAL_REFIT_NO_COMPLETED_ROUND_OR_PROMOTION",
                  "protocol_id": ctx["protocol_id"], "selection_protocol_id": ctx["selection_protocol_id"],
                  "quotas": ctx["quotas"], "active_linkers": ctx["active_linkers"], "zero_quota_linkers": ctx["zero_quota_linkers"],
                  "n_training": len(rows), "training_counts": dict(Counter(r["linker"] for r in rows)), "new_observations": len(additions),
                  "score_evaluation_sha256": commitment["score_evaluation_sha256"], "scoring_before_fit": True,
                  "source_snapshot": ctx["source_snapshot"], "partial": True, "round_complete": False,
                  "accepted_indices": sorted(accepted), "rejected_indices": sorted(rejected), "pending_indices": sorted(pending),
                  "pending_records": pending_records, "rejected_records": rejected_records, "population_established": False,
                  "complete": False, "model_promotion": False, "scientific_acceptance": False}
    payload = {"training_data.json": rows, "energy_models.json": energy, "angle_models.json": angles, "evaluation.json": evaluation}
    for name, value in payload.items():
        (dest / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    sources = scorer.merge_pins(ctx["source_pins"], source_pins, scorer.base._current_import_closure()); sources[Path(__file__).name] = sha256(Path(__file__))
    inputs = scorer.merge_pins(ctx["input_pins"], input_pins)
    for p in (fs / "evaluation.json", fs / "manifest.json", cp): inputs = scorer.merge_pins(inputs, {scorer.base._relative(p): sha256(p)})
    manifest = {"schema_version": 2, "payloads": {n: sha256(dest / n) for n in payload}, "source_pins": sources, "input_pins": inputs,
                "round_id": ctx["round_id"], "protocol_id": ctx["protocol_id"], "selection_protocol_id": ctx["selection_protocol_id"],
                "quotas": ctx["quotas"], "active_linkers": ctx["active_linkers"], "zero_quota_linkers": ctx["zero_quota_linkers"],
                "scope": "ACTIVE_SUBSET_PARTIAL_REFIT_NO_COMPLETED_ROUND_OR_PROMOTION", "partial": True, "round_complete": False,
                "score_evaluation_sha256": commitment["score_evaluation_sha256"], "scientific_acceptance": False,
                "outstanding_original_coordinates": {"rejected": rejected_records, "pending": pending_records}}
    (dest / "snapshot_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"out": dest.name, "round_id": ctx["round_id"], "n_training": len(rows), "accepted": len(accepted),
            "rejected": len(rejected), "pending": len(pending), "manifest_sha256": sha256(dest / "snapshot_manifest.json"), "partial": True,
            "scientific_acceptance": False}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--round-dir", type=Path, required=True); p.add_argument("--lock-sha256", required=True)
    p.add_argument("--frozen-score", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); print(json.dumps(evaluate(a.round_dir, a.lock_sha256, a.frozen_score, a.out), indent=2))


if __name__ == "__main__":
    main()
