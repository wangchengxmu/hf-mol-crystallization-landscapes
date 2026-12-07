"""Routine BTC44-to-BTC58 b04 refit, only after immutable complete frozen scoring."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import score_btc_b04_20261123 as scorer
import refit_solvent_successor_round_20261122 as base
import manage_btc_round_20261120 as manager

HERE = Path(__file__).resolve().parent
sha256 = scorer.sha256
_require = scorer._require


def preflight(round_dir: Path | str, lock_sha256: str) -> dict[str, Any]:
    return scorer.preflight(round_dir, lock_sha256)


def validate_score(score: dict, manifest: dict, fs: Path, ctx: dict) -> None:
    _require(score.get("round_complete") is True and score.get("accepted_count") == 14
             and score.get("rejected_count") == 0 and score.get("pending_count") == 0,
             "b04 refit requires exactly14 accepted, zero rejected/pending")
    points = score.get("pointwise")
    _require(isinstance(points, list) and len(points) == 14
             and {p.get("index") for p in points} == set(range(14))
             and len({p.get("job") for p in points}) == 14,
             "score point identities incomplete or duplicated")
    _require(score.get("score_before_any_refit") is True and score.get("selection_protocol_id") == scorer.SELECTION_PROTOCOL_ID,
             "score chronology or selection protocol mismatch")
    rd = HERE / ctx["round_dir"]
    base._validate_frozen_score(score, manifest, fs, ctx, rd)


def evaluate(round_dir: Path | str, lock_sha256: str, frozen_score: Path | str,
             out: Path | str) -> dict[str, Any]:
    ctx = preflight(round_dir, lock_sha256)
    rd, source = HERE / ctx["round_dir"], ctx["source"]
    manager._validated_receipt(ctx["spec"], manager.payload(ctx["spec"]))
    fs = scorer.direct_child(frozen_score, "Frozen score")
    dest = scorer.direct_child(out, "Output", exists=False)
    sm = scorer.base._json(fs / "manifest.json")
    for section in ("source_pins", "input_pins"):
        scorer.verify_pins(sm.get(section), f"score {section}")
    score = scorer.base._json(fs / "evaluation.json")
    validate_score(score, sm, fs, ctx)
    # Recompute the strict audit and score; no file writes or model fitting.
    replay = scorer.evaluate(rd, lock_sha256, HERE / score["audit"])
    for key in ("pointwise", "linkers", "accepted_count", "rejected_count", "pending_count", "round_complete"):
        _require(score.get(key) == replay.get(key), f"frozen score replay differs: {key}")
    source_rows = list(source["rows"])
    ids = {r["id"] for r in source_rows}
    jobs = {j["job"]: j for j in ctx["manifest"]["jobs"]}
    additions = []
    for point in score["pointwise"]:
        name = point["job"]
        _require(name not in ids, f"observation already assimilated: {name}")
        additions.append(base._row_geometry(score, ctx, point["index"], jobs[name]))
        ids.add(name)
    rows = source_rows + additions
    _require(len(rows) == 58 and len(ids) == 58, "refit must contain58 unique BTC rows")
    dest.mkdir()
    commitment = {"created_utc": datetime.now(timezone.utc).isoformat(), "round_id": scorer.ROUND_ID,
                  "score_evaluation_sha256": sha256(fs / "evaluation.json"),
                  "score_manifest_sha256": sha256(fs / "manifest.json"),
                  "scoring_before_fit": True, "new_observations": 14,
                  "source_training_counts": {"BTC": 44}, "output_training_counts": {"BTC": 58},
                  "prospective_gates_not_inferred_from_training": True}
    cp = dest / "pre_refit_commitment.json"
    cp.write_text(json.dumps(commitment, indent=2) + "\n", encoding="utf-8")
    energy, angle = base._fit_sources(rows, source, "BTC")
    payload = {"training_data.json": rows, "energy_models.json": {"BTC": energy},
               "angle_models.json": {"BTC": angle},
               "evaluation.json": {"schema_version": 2, "created_utc": datetime.now(timezone.utc).isoformat(),
                                   "round_id": scorer.ROUND_ID, "operation": "ROUTINE_REFIT_NO_NEW_PRIMARY_VALIDATION",
                                   "protocol_id": scorer.PROTOCOL_ID, "selection_protocol_id": scorer.SELECTION_PROTOCOL_ID,
                                   "n_training": 58, "training_counts": {"BTC": 58}, "new_observations": 14,
                                   "score_evaluation_sha256": commitment["score_evaluation_sha256"],
                                   "scoring_before_fit": True, "source_snapshot": scorer.SOURCE_SNAPSHOT,
                                   "population_established": False, "complete": False,
                                   "prospective_gates_not_inferred_from_training": True}}
    for name, value in payload.items():
        (dest / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    sources = base._local_closure()
    sources[Path(__file__).name] = sha256(Path(__file__))
    inputs = dict(ctx["input_pins"])
    for section in ("source_pins", "input_pins"):
        for rel, digest in scorer.verify_pins(sm[section], f"score {section}").items():
            _require(rel not in inputs or inputs[rel] == digest, f"source/input collision: {rel}")
            _require(rel not in sources or sources[rel] == digest, f"source/code collision: {rel}")
            inputs[rel] = digest
    for path in (fs / "manifest.json", fs / "evaluation.json", cp):
        inputs[scorer.base._relative(path)] = sha256(path)
    manifest = {"schema_version": 2, "payloads": {name: sha256(dest / name) for name in payload},
                "source_pins": sources, "input_pins": inputs, "protocol_id": scorer.PROTOCOL_ID,
                "selection_protocol_id": scorer.SELECTION_PROTOCOL_ID, "round_id": scorer.ROUND_ID,
                "scope": "ROUTINE_REFIT_NO_NEW_PRIMARY_VALIDATION",
                "score_evaluation_sha256": commitment["score_evaluation_sha256"]}
    (dest / "snapshot_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"out": dest.name, "round_id": scorer.ROUND_ID, "n_training": 58,
            "training_counts": {"BTC": 58}, "manifest_sha256": sha256(dest / "snapshot_manifest.json"),
            "score_evaluation_sha256": commitment["score_evaluation_sha256"]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--round-dir", type=Path, required=True)
    p.add_argument("--lock-sha256", required=True)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--frozen-score", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.preflight:
        _require(a.frozen_score is None and a.out is None, "preflight takes no score/output")
        r = preflight(a.round_dir, a.lock_sha256)
        print(json.dumps({"round_id": r["round_id"], "source_snapshot": r["source_snapshot"],
                          "n_source_rows": len(r["source"]["rows"]), "protocol_id": r["protocol_id"]}, indent=2))
    else:
        _require(a.frozen_score is not None and a.out is not None, "refit needs --frozen-score and --out")
        print(json.dumps(evaluate(a.round_dir, a.lock_sha256, a.frozen_score, a.out), indent=2))


if __name__ == "__main__":
    main()
