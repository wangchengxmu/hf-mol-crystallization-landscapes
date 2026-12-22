"""Generate BTC and NTB Sobol samples from the released solvent-DFT models.

The reference integrations are not opened until new predictions are complete.
Use an unmodified v2 ZIP and an empty (not yet created) output path.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import itertools
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

from regenerate_sampling import RT, SEEDS, weights


POWER = {"BTC": 14, "NTB": 17}
ATOL = {
    "q": 1e-12, "log_density": 1e-12, "nearest_training_rms_deg": 1e-10,
    "nearest_full_symmetry_rms_deg": 1e-10, "raw_physical": 1e-10,
    "raw_primary": 1e-10, "raw_orientation": 1e-9, "angles_primary": 1e-7,
    "angles_physical": 1e-7, "energy_separable": 1e-8, "energy_within": 1e-8,
    "energy_coupled": 1e-8,
}


def ntb_masses(z):
    """Check the stored marginal proposal against the raw-coordinate model."""
    from target_search import Surface

    spec = json.loads(z.read("sampling/proposals/NTB_1024.json"))
    bins = 1024
    if (spec["bins"], spec["period_deg"], spec["temperature_K"]) != (bins, 360., 378.15):
        raise ValueError("Unexpected NTB proposal")
    surface = Surface("NTB", z, family="separable")
    zero = surface.energy(np.zeros((1, 3, 2)))[0]
    grid = (np.arange(bins) + 0.5) * (360.0 / bins) - 180.0
    marginal = np.asarray(spec["marginal_bin_masses"])
    if (marginal.shape != (2, bins) or not np.all(marginal > 0)
            or not np.allclose(marginal.sum(axis=1), 1., atol=1e-13, rtol=0)):
        raise ValueError("NTB needs two normalized, full-support histograms")
    for axis in range(2):
        q = np.zeros((bins, 3, 2))
        q[:, 0, axis] = grid
        increments = np.concatenate([surface.energy(part) for part in np.split(q, 8)]) - zero
        log_mass = -increments / RT
        np.testing.assert_allclose(increments, spec["one_coordinate_energy_increments_kcal_mol"][axis],
                                   atol=1e-8, rtol=0)
        np.testing.assert_allclose(log_mass - logsumexp(log_mass), np.log(marginal[axis]),
                                   atol=1e-8, rtol=0)
    # Even roundoff in a small cell's mass can move a sample after inversion.
    # Use the independently checked, unrounded archive masses for that step.
    return marginal


def draw(linker, seed, power, marginal=None):
    """Scrambled full-period torsions; NTB draws in *raw* (phi, psi) space."""
    d = 1 if linker == "BTC" else 2
    u = qmc.Sobol(3*d, scramble=True, seed=seed).random_base2(power).reshape(-1, 3, d)
    if linker == "BTC":
        return {"q": u * 360. - 180.}
    if linker != "NTB" or marginal is None:
        raise ValueError("NTB requires checked marginal histograms")
    width = 360. / marginal.shape[1]
    q = np.empty_like(u)
    log_density = np.zeros(len(q))
    for arm in range(3):
        for axis, mass in enumerate(marginal):
            cdf = np.r_[0., np.cumsum(mass)]
            cdf[-1] = 1.
            p = u[:, arm, axis]
            cell = np.searchsorted(cdf, p, side="right") - 1
            q[:, arm, axis] = -180. + width * (cell + (p - cdf[cell])/mass[cell])
            log_density += np.log(mass[cell]) - np.log(width)
    if not np.all((q >= -180.) & (q < 180.)):
        raise ValueError("Nonfinite or out-of-range torsions")
    return {"q": q, "log_density": log_density}


def nearest_training(q, training):
    """Minimum circular RMS in degrees using all six or 48 symmetry images."""
    n = q.shape[1] * q.shape[2]
    rotations = [s * np.roll(training, k, axis=1) for k in range(3) for s in (-1, 1)]
    # Each NTB half-turn shifts *both* torsions on that arm by 180 degrees.
    flips = itertools.product((0., 180.), repeat=3) if n == 6 else [(0., 0., 0.)]
    images = np.concatenate([r + np.asarray(f)[None, :, None] for f in flips for r in rotations])
    tree = cKDTree(images.reshape(-1, n) % 360., boxsize=360.)
    return tree.query(q.reshape(-1, n) % 360.)[0] / np.sqrt(n)


def predict(linker, z, arrays):
    """Rebuild the selected and sensitivity predictions, including all arms."""
    from target_search import Surface

    rows = json.loads(z.read("observations/observations.json"))
    training = np.asarray([r["q"] for r in rows if r["linker"] == linker])
    q = arrays["q"]
    distance = "nearest_training_rms_deg" if linker == "BTC" else "nearest_full_symmetry_rms_deg"
    arrays[distance] = nearest_training(q, training)
    surface = Surface(linker, z)
    if linker == "BTC":
        extra = {family: Surface(linker, z, family=family) for family in ("separable", "coupled")}
    else:
        previous = Surface(linker, z, angle_mode="cos2")
    blocks = []
    for start in range(0, len(q), 128):
        x = q[start:start+128]
        values = {"raw_physical": surface.physical(x)}
        if linker == "BTC":
            values["energy_within"] = surface.energy(x)
            values["raw_primary"] = surface.raw_cos2(x)
            for family, model in extra.items():
                values["energy_" + family] = model.energy(x)
            for kind in ("primary", "physical"):
                values["angles_" + kind] = np.degrees(np.arccos(np.sqrt(values["raw_" + kind])))
        else:
            values["energy_coupled"] = surface.energy(x)
            values["raw_orientation"] = surface.raw_cos2(x)
            values["raw_primary"] = previous.raw_cos2(x)
        blocks.append(values)
    arrays.update({k: np.concatenate([v[k] for v in blocks]) for k in blocks[0]})


def fractions(linker, arrays):
    """One named arm or three simultaneous hits, with one weight per sample."""
    energy, angle = (("energy_within", "raw_primary") if linker == "BTC"
                     else ("energy_coupled", "raw_orientation"))
    w = weights(arrays[energy], arrays.get("log_density", 0.))
    raw = arrays[angle]
    if not np.all((raw >= 0) & (raw <= 1)):
        raise ValueError("Selected angle model produced invalid predictions")
    low, high = np.cos(np.deg2rad([56.4, 46.4]))**2
    hit = (low <= raw) & (raw <= high)
    return {"arm0": float(w[hit[:, 0]].sum()), "all_three": float(w[hit.all(axis=1)].sum())}


def verify(linker, arrays, ref):
    n = len(arrays["q"])
    if set(arrays) != set(ref):
        raise ValueError("Array inventory mismatch")
    differences = {}
    for name, actual in arrays.items():
        expected = ref[name][:n]
        if (actual.shape != expected.shape or not np.isfinite(actual).all()
                or not np.isfinite(expected).all()):
            raise ValueError(f"Shape mismatch or nonfinite predictions in {name}")
        delta = float(np.max(np.abs(actual - expected)))
        if delta > ATOL[name]:
            raise ValueError(f"{name}: maximum error {delta} exceeds {ATOL[name]}")
        differences[name] = delta
    fresh = fractions(linker, arrays)
    saved = fractions(linker, {k: a[:n] for k, a in ref.items()})
    for key in fresh:
        if abs(fresh[key] - saved[key]) > 1e-11:
            raise ValueError(f"{linker} {key} target-band fraction changed")
    return {"max_abs_errors": differences, "fresh_fractions": fresh, "saved_fractions": saved}


def run(job):
    path, out, linker, seed, prefix = job
    name = f"{linker}_seed{seed}"
    power = POWER[linker] if prefix is None else prefix.bit_length()-1
    with ZipFile(path) as z, threadpool_limits(1):
        marginal = ntb_masses(z) if linker == "NTB" else None
        arrays = draw(linker, seed, power, marginal)
        predict(linker, z, arrays)
        np.savez_compressed(out / (name+".npz"), **arrays)
        with np.load(io.BytesIO(z.read(f"integrations/{linker}/seed{seed}.npz")),
                     allow_pickle=False) as ref:
            if len(ref["q"]) != 2**POWER[linker]:
                raise ValueError("Incorrect reference sample count")
            result = verify(linker, arrays, dict(ref))
    print(f"{name}: {len(arrays['q'])} new predictions checked", flush=True)
    return dict(linker=linker, seed=seed, n_fresh_predictions=len(arrays["q"]), **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path, help="Solvent-DFT v2 ZIP")
    p.add_argument("--output", required=True, type=Path, help="New directory")
    p.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    p.add_argument("--prefix", type=int, help="Only check a power-of-two prefix (2 to 16384)")
    args = p.parse_args()
    n = args.prefix
    if n is not None and (not 2 <= n <= 16384 or n & (n-1)):
        p.error("--prefix must be a power of two from 2 to 16384")
    with ZipFile(args.archive) as z:
        if "sampling/proposals/NTB_1024.json" not in z.namelist():
            p.error("NTB proposal not found; use the v2 archive")
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [(args.archive, args.output, linker, seed, n) for linker in POWER for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        reports = list(pool.map(run, jobs))
    total = sum(r["n_fresh_predictions"] for r in reports)
    report = dict(status="PASS", prefix_only=n is not None, total_fresh_predictions=total,
                  array_tolerances=ATOL, fraction_atol=1e-11, groups=reports)
    (args.output / "btc_ntb_audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"PASS: {total} fresh configurations ({'prefix only' if n else 'full integrations'})")


if __name__ == "__main__":
    main()
