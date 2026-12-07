"""Integrate the one-arm 51.4 +/- 5 degree event in the four-linker dataset."""
import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
import zipfile

import numpy as np

RT = 0.00198720425864083 * 378.15  # kcal/mol
FIELDS = {
    "BTC": ("energy_within", "raw_primary", None),
    "NTB": ("energy_coupled", "raw_orientation", "log_density"),
    "BTB": ("energy_separable", "raw_primary", "log_density"),
    "BBC": ("energy_separable", "raw_primary", "log_density"),
}
SEEDS = (20261123, 20261124)


def integrate(energy, cos2, log_density):
    e = np.asarray(energy, dtype=float)
    u = np.asarray(cos2, dtype=float)
    if not len(e) or e.ndim != 1 or u.shape != (len(e), 3) or not np.isfinite(e).all():
        raise ValueError("Expected finite energies and three arm predictions per sample")
    logw = -e / RT
    if log_density is not None:
        ld = np.asarray(log_density, dtype=float)
        if ld.shape != e.shape or not np.isfinite(ld).all():
            raise ValueError("Invalid proposal log-density")
        logw -= ld
    w = np.exp(logw - logw.max())
    w /= w.sum()
    named = u[:, 0]
    valid = np.isfinite(named) & (named >= 0) & (named <= 1)
    angle = np.degrees(np.arccos(np.sqrt(named[valid])))
    lower = w[valid][(angle >= 46.4) & (angle <= 56.4)].sum()
    unresolved = w[~valid].sum()
    return float(lower), float(lower + unresolved), float(1 / np.dot(w, w))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path, help="hf-mol-solvent-dft-v1.zip")
    cli.add_argument("--sha256", help="expected ZIP digest; defaults to adjacent SHA256SUMS")
    args = cli.parse_args()
    expected = args.sha256 or Path(__file__).with_name("SHA256SUMS").read_text().split()[0]
    h = hashlib.sha256()
    with args.archive.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != expected.lower():
        raise ValueError("Supplement SHA-256 mismatch")
    with zipfile.ZipFile(args.archive) as z:
        reference = list(csv.DictReader(io.StringIO(z.read("results/population_summary.csv").decode("utf-8-sig"))))
        keyed = {(r["linker"], int(r["seed"])): r for r in reference}
        if len(keyed) != len(reference) or set(keyed) != {(l, s) for l in FIELDS for s in SEEDS}:
            raise ValueError("Expected exactly two reference rows per linker")
        print("linker  seed          n    lower (%)   upper (%)    effective n")
        for linker, (energy, raw, density) in FIELDS.items():
            for seed in SEEDS:
                with np.load(io.BytesIO(z.read(f"integrations/{linker}/seed{seed}.npz")), allow_pickle=False) as data:
                    n = len(data[energy])
                    lo, hi, ess = integrate(data[energy], data[raw], data[density] if density else None)
                r = keyed[linker, seed]
                if int(r["n"]) != n or not all(math.isclose(x, float(r[key]), rel_tol=1e-11, abs_tol=1e-12)
                                               for x, key in [(lo, "arm0_lower"), (hi, "arm0_upper"),
                                                              (ess, "effective_sample_size")]):
                    raise ValueError(f"Reference result differs for {linker}, seed {seed}")
                print(f"{linker:5}  {seed}  {n:7}  {100*lo:10.6f}  {100*hi:10.6f}  {ess:12.3f}")


if __name__ == "__main__":
    main()
