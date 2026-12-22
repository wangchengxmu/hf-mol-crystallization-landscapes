"""Reference frequencies, independent test tilts and distribution support."""
import argparse
import csv
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from refit import load_jobs
from target_band import FIELDS, SEEDS, event_masks, stable_weights, verify_digest
from target_search import Surface


def angle(u):
    return float(np.degrees(np.arccos(np.sqrt(u)))) if 0 <= u <= 1 else None


def single_predictions(z, jobs):
    records = []
    for linker in FIELDS:
        surface = Surface(linker, z)
        for job, row in sorted(jobs.items()):
            if row["linker"] != linker or (row["group"] != "independent_test" and
                    "optfreq" not in job and job != "bbc_joint_smd_r07_p08"):
                continue
            is_test = row["group"] == "independent_test"
            q = row["initial" if is_test else "q"][None]
            value = surface.raw_cos2(q)[0, 0]
            predicted = angle(value)
            measured = row["tilt"][0]
            freq = None
            if "optfreq" in job:
                log = z.read(f"gaussian/fit/{job}/gaussian.log")
                freq = min(float(v) for line in re.findall(rb"Frequencies --([^\n]*)", log)
                           for v in line.split())
            records.append(dict(linker=linker, job=job, group=row["group"],
                input="requested torsions" if is_test else "optimized torsions",
                arm0_q_deg=json.dumps(q[0, 0].tolist()), rigid_deg=angle(surface.physical(q)[0, 0]),
                residual=surface.angle_residual(q)[0, 0], predicted_cos2=value,
                predicted_deg=predicted, measured_deg=measured,
                predicted_inside=None if predicted is None else 46.4 <= predicted <= 56.4,
                measured_inside=46.4 <= measured <= 56.4, lowest_frequency_cm_1=freq))
    return records


def support(z):
    for linker, (ek, ak, dk) in FIELDS.items():
        for seed in SEEDS:
            with np.load(io.BytesIO(z.read(f"integrations/{linker}/seed{seed}.npz")),
                         allow_pickle=False) as data:
                weights = stable_weights(data[ek], data[dk] if dk else None)
                masks = event_masks(data[ak], 46.4, 56.4)
                distance_key, = [key for key in data if key.startswith("nearest_")]
                distance = data[distance_key]
                for event in ("arm0_event", "all_three_event"):
                    hit = masks[event]
                    normalized = weights[hit] / weights[hit].sum()
                    yield dict(linker=linker, seed=seed, event=event, hits=int(hit.sum()),
                               event_ess=1.0 / (normalized @ normalized),
                               largest_weight_fraction=float(normalized.max()),
                               fraction_beyond_30deg_rms=normalized[distance[hit] > 30].sum(),
                               metric=distance_key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    verify_digest(args.archive)
    args.out.mkdir(parents=True, exist_ok=False)
    with ZipFile(args.archive) as z, threadpool_limits(1):
        records = single_predictions(z, load_jobs(z))
        examples = [r for r in records if r["job"] == "bbc_joint_smd_r07_p08"]
        example, = examples
        np.testing.assert_allclose([example[k] for k in ("rigid_deg", "predicted_deg", "measured_deg")],
                                   [49.45, 51.30, 51.50], atol=.005, rtol=0)
        misses = [r for r in records if r["linker"] == "BBC" and r["group"] == "independent_test"
                  and r["predicted_inside"] and not r["measured_inside"]]
        if len(misses) != 2 or sum(r["lowest_frequency_cm_1"] is not None for r in records) != 8:
            raise ValueError("Unexpected boundary checks or reference count")
        for name, rows in (("geometry_checks", records), ("event_support", list(support(z)))):
            with (args.out / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
        print("Verified 8 reference minima, 6 independent geometries, one BBC fit example and 16 event diagnostics.")


if __name__ == "__main__":
    main()
