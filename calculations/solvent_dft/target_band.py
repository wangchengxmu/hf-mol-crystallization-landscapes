"""Integrate the one-arm and simultaneous three-arm 51.4 +/- 5 degree events in the four-linker dataset."""
import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
import zipfile

import numpy as np

from reference.analysis.summarize_final_populations import (
    BAND, event_masks, histogram, stable_weights, weighted_interval,
)

FIELDS = {
    "BTC": ("energy_within", "raw_primary", None),
    "NTB": ("energy_coupled", "raw_orientation", "log_density"),
    "BTB": ("energy_separable", "raw_primary", "log_density"),
    "BBC": ("energy_separable", "raw_primary", "log_density"),
}
SEEDS = (20261123, 20261124)


def evaluate(energy, cos2, log_density, width=5.0):
    weights = stable_weights(energy, log_density)
    masks = event_masks(cos2, 51.4 - width, 51.4 + width)
    if masks["angle0"].shape != weights.shape:
        raise ValueError("Expected three arm predictions per energy")
    single = weighted_interval(weights, masks, "arm0_event")
    joint = weighted_interval(weights, masks, "all_three_event")
    return dict(n=len(weights), effective_sample_size=1.0 / float(weights @ weights),
                arm0_lower=single["lower_valid_event"], arm0_upper=single["upper_with_invalid_mass"],
                arm0_invalid_mass=single["invalid_mass"], all_three_lower=joint["lower_valid_event"],
                all_three_upper=joint["upper_with_invalid_mass"], all_three_invalid_mass=joint["invalid_mass"],
                joint_hits=int(masks["all_three_event"].sum()),
                any_invalid_mass=float(weights[~masks["all_valid"]].sum()))


def integrate(energy, cos2, log_density):
    """Return the named-arm interval and effective sample size (original API)."""
    result = evaluate(energy, cos2, log_density)
    return result["arm0_lower"], result["arm0_upper"], result["effective_sample_size"]


def tables(z):
    summaries, convergence, histograms, sensitivity = [], [], [], []
    for linker, (energy, raw, density) in FIELDS.items():
        for seed in SEEDS:
            name = f"integrations/{linker}/seed{seed}.npz"
            with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as data:
                e, u = data[energy], data[raw]
                ld = data[density] if density else None
            key = dict(linker=linker, seed=seed)
            row = evaluate(e, u, ld)
            summaries.append({**key, **row})
            weights = stable_weights(e, ld)
            masks = event_masks(u, *BAND)
            hist = histogram(masks["angle0"], weights, masks["arm0_valid"])
            if not math.isclose(sum(r["weighted_mass"] for r in hist) + row["arm0_invalid_mass"],
                                1., rel_tol=0., abs_tol=1e-12):
                raise ValueError(f"Histogram does not close for {name}")
            histograms.extend({**key, **h} for h in hist)
            for width in (3, 4, 5, 6, 7):
                sensitivity.append({**key, "half_width_deg": width, **evaluate(e, u, ld, width)})
            for power in range(10, len(e).bit_length()):
                n = 2 ** power
                part = evaluate(e[:n], u[:n], None if ld is None else ld[:n])
                convergence.append({**key, "power": power, **part})
            if convergence[-1]["n"] != len(e):
                raise ValueError("Integration size must be a power of two")
    return {"population_summary": summaries, "population_convergence": convergence,
            "angle_histograms": histograms, "band_sensitivity": sensitivity}


def write_tables(out, values):
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in values.items():
        with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def check_table(rows, reference, name):
    if len(rows) != len(reference):
        raise ValueError(f"Unexpected reference length: {name}")
    for row, expected in zip(rows, reference, strict=True):
        for key, value in row.items():
            if isinstance(value, str):
                ok = value == expected[key]
            else:
                ok = math.isclose(value, float(expected[key]), rel_tol=1e-10, abs_tol=1e-13)
            if not ok:
                raise ValueError(f"{name}: {row['linker']} seed {row['seed']}, {key} differs")


def verify_digest(archive, expected=None):
    if expected is None:
        expected = Path(__file__).with_name("SHA256SUMS").read_text().split()[0]
    h = hashlib.sha256()
    with Path(archive).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != expected.lower():
        raise ValueError("Supplement SHA-256 mismatch")
    return h.hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path, help="hf-mol-solvent-dft-v2.zip")
    cli.add_argument("--sha256", help="expected ZIP digest; defaults to adjacent SHA256SUMS")
    cli.add_argument("--out", type=Path, help="write recomputed tables here")
    args = cli.parse_args()
    verify_digest(args.archive, args.sha256)
    with zipfile.ZipFile(args.archive) as z:
        results = tables(z)
        for name, rows in results.items():
            text = z.read("results/" + name + ".csv").decode("utf-8-sig")
            check_table(rows, list(csv.DictReader(io.StringIO(text))), name)
    with Path(__file__).with_name("reference").joinpath(
            "analysis/final_population_summary.csv").open(encoding="utf-8-sig", newline="") as f:
        check_table(results["population_summary"], list(csv.DictReader(f)), "independent reference")
    if args.out:
        write_tables(args.out, results)
    print("Linker  seed       n         arm 0 (%)             all three (%)                ESS")
    for row in results["population_summary"]:
        print("{linker:5} {seed} {n:7} ".format(**row), end="")
        for key in ("arm0", "all_three"):
            print(f" {100*row[key+'_lower']:11.7f}–{100*row[key+'_upper']:11.7f}", end="")
        print(f" {row['effective_sample_size']:11.3f}")


if __name__ == "__main__":
    main()
