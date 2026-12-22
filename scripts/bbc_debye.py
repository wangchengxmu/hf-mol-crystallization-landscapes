"""Reconstruct the finite Hf–BBC powder profile from the distributed P1 CIF.

The simulation never reads a diffraction trace. Optional comparisons are made only
after computing the profile. See docs/bbc_debye.md for conventions and limitations.
"""
from __future__ import annotations

import argparse
from itertools import combinations_with_replacement
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate2d

ROOT = Path(__file__).resolve().parents[1]
CIF = ROOT / "data/structures/hf_bbc_structural_model.cif"
PROFILES = ROOT / "data/processed/hf_bbc_pxrd_comparison.csv"
STEP_DEG = 0.005
WAVELENGTH = 1.5406  # angstrom
B_ISO = 1.5         # angstrom squared
FWHM = 0.08         # degrees 2 theta

# Neutral-atom Waasmaier–Kirfel coefficients a, b, c from XrayDB 4.5.8,
# table Waasmaier (https://doi.org/10.1107/S0108767394013292).
WK = {
    "C": ([2.657506, 1.078079, 1.490909, -4.241070, 0.713791],
          [14.780758, 0.776775, 42.086842, -0.000294, 0.239535], 4.297983),
    "O": ([2.960427, 2.508818, 0.637853, 0.722838, 1.142756],
          [14.182259, 5.936858, 0.112726, 34.958481, 0.390240], 0.027014),
    "Hf": ([30.617033, 15.145351, 54.933548, 4.096253, 16.896156],
           [1.795613, 9.934469, 0.000739, 76.189705, 0.175914], -49.719837),
}


def form_factor(element, q):
    a, b, c = WK[element]
    s2 = (np.asarray(q) / (4 * np.pi)) ** 2
    return c + np.exp(-s2[..., None] * b) @ np.array(a)


def read_cell(path):
    """Read this full-occupancy P1 CIF only, preserving its boundary images."""
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    tags = {ln.split()[0]: ln.split(maxsplit=1)[1] for ln in lines
            if ln.startswith("_") and len(ln.split()) > 1}
    if tags.get("_symmetry_Int_Tables_number") != "1":
        raise ValueError("Expected P1 with explicit atomic positions")
    angles = [float(tags["_cell_angle_" + key]) for key in ("alpha", "beta", "gamma")]
    a, b, c = [float(tags["_cell_length_" + key]) for key in "abc"]
    if angles != [90, 90, 120] or min(a, b, c) <= 0 or a != b:
        raise ValueError("Expected basal a=b, gamma=120 degrees and normal c")
    lattice = np.array([[a, 0., 0.], [-b/2, np.sqrt(3)*b/2, 0.], [0., 0., c]])
    headers = ["_atom_site_" + field for field in
               ("label", "type_symbol", "fract_x", "fract_y", "fract_z", "occupancy")]
    start = lines.index(headers[0])
    if lines[start:start + len(headers)] != headers:
        raise ValueError("Unexpected site columns")
    frac = {key: [] for key in WK}
    labels = set()
    for line in lines[start + len(headers):]:
        label, symbol, x, y, z, occ = line.split()
        if label in labels or float(occ) != 1 or symbol not in (*WK, "H"):
            raise ValueError(f"Unexpected site: {line}")
        labels.add(label)
        if symbol != "H":
            frac[symbol].append([float(x), float(y), float(z)])
    if {e: len(v) for e, v in frac.items()} != {"Hf": 6, "C": 96, "O": 32}:
        raise ValueError("Expected 134 heavy sites per cell")
    xyz = {e: np.asarray(v) @ lattice for e, v in frac.items()}
    if not np.isfinite(np.vstack(list(xyz.values()))).all():
        raise ValueError("Nonfinite coordinates")
    return lattice, xyz


def sheet_indices(radius):
    if radius < 0 or int(radius) != radius:
        raise ValueError("Expected nonnegative integer radius")
    r = int(radius)
    i, j = np.mgrid[-r:r+1, -r:r+1]
    return np.column_stack((i.ravel(), j.ravel()))[np.abs(i+j).ravel() <= r]


def pair_histograms(lattice, atoms, radius, step):
    """Full ordered counts (both directions), excluding only self-scattering."""
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Invalid bin width")
    ij = sheet_indices(radius)
    mask = np.zeros((2 * radius + 1,) * 2, dtype=np.int64)
    mask[tuple((ij + radius).T)] = 1
    # Multiplicity of each cell displacement for a finite, nonperiodic sheet.
    counts = correlate2d(mask, mask, mode="full")
    vectors = (np.argwhere(counts) - 2 * radius) @ lattice[:2]
    weights = counts[counts > 0]
    if weights.sum() != len(ij) ** 2:
        raise ArithmeticError("Incorrect count of cell pairs")
    pairs = list(combinations_with_replacement(atoms, 2))
    extent = np.ptp(np.vstack(list(atoms.values())), axis=0)
    limit = np.linalg.norm(vectors, axis=1).max() + np.linalg.norm(extent)
    hist = np.zeros((int(limit / step) + 2, len(pairs)), dtype=np.int64)
    for k, (e, f) in enumerate(pairs):
        delta = (atoms[e][:, None, :] - atoms[f]).reshape(-1, 3)
        for start in range(0, len(vectors), 48):
            shifts = vectors[start:start + 48]
            dsq = sum((shifts[:, None, h] + delta[:, h])**2 for h in range(3))
            bins = (np.sqrt(dsq).ravel() / step).astype(np.int64)
            # All multiplicities, including sums of weights, are exactly
            # representable as float64 in bincount for the 1,801-cell sheet.
            group = np.bincount(bins, weights=np.repeat(weights[start:start+48], len(delta)))
            hist[:len(group), k] += group.astype(np.int64)
        if e == f:
            hist[0, k] -= len(ij) * len(atoms[e])
        else:
            hist[:, k] *= 2
    n = len(ij) * sum(map(len, atoms.values()))
    if hist.min() < 0 or hist.sum() != n * (n - 1):
        raise ArithmeticError("Incorrect count of distinct atom pairs")
    used = hist.any(axis=1)
    return pairs, (np.flatnonzero(used) + .5) * step, hist[used]


def scattering(lattice, atoms, radius, step, q):
    """I(q) including undamped self terms. q is in inverse angstroms."""
    q = np.asarray(q, dtype=float)
    factors = {e: form_factor(e, q) for e in atoms}
    ncell = len(sheet_indices(radius))
    self_term = ncell * sum(len(atoms[e]) * factors[e]**2 for e in atoms)
    pairs, r, hist = pair_histograms(lattice, atoms, radius, step)
    ff = np.column_stack([factors[e] * factors[f] for e, f in pairs])
    cross = np.empty_like(q)
    hist = np.ascontiguousarray(hist, dtype=float)
    for start in range(0, len(q), 64):
        part = slice(start, start+64)
        values = np.sinc(q[part, None] * r / np.pi)
        # Avoid launching a large BLAS thread pool for a six-column product.
        transform = np.einsum("ij,jk->ik", values, hist)
        cross[part] = (transform * ff[part]).sum(axis=1)
    return self_term + np.exp(-B_ISO * q**2 / (8 * np.pi**2)) * cross


def profile(raw):
    smooth = gaussian_filter1d(raw, FWHM / (np.sqrt(8*np.log(2)) * STEP_DEG),
                               mode="reflect", truncate=4)
    return (smooth - smooth.min()) / np.ptp(smooth)


def sheet_stats(lattice, atoms, radius):
    shifts = sheet_indices(radius) @ lattice[:2]
    span = np.ptp(shifts, axis=0) + np.ptp(np.vstack(list(atoms.values())), axis=0)
    return {"cells": len(shifts), "heavy_atoms": len(shifts) * sum(map(len, atoms.values())),
            "xyz_span_nm": (span/10).tolist()}


def difference(x, y):
    return {"pearson": float(np.corrcoef(x, y)[0, 1]),
            "rmse": float(np.sqrt(np.mean((x-y)**2))),
            "max_abs": float(np.max(np.abs(x-y)))}


def compare(x, sim, out):
    old_x, obs, old_sim = np.loadtxt(PROFILES, delimiter=",", skiprows=1).T
    np.testing.assert_allclose(x, old_x, atol=1e-10, rtol=0)
    reference = difference(sim, old_sim)
    np.savetxt(out / "profile_comparison.csv", np.column_stack((x, sim, old_sim, sim-old_sim)),
               delimiter=",", header="two_theta_deg,from_cif,archived,from_cif_minus_archived",
               comments="")
    # Retain the original floating-point selection on the archived grid.
    mask = (old_x >= 3.25) & (old_x <= 15.0)
    def agreement(curve):
        a, b = curve[mask], obs[mask]
        return {"pearson": float(np.corrcoef(a, b)[0, 1]),
                "cosine": float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))}

    peaks = []
    for hkl, nominal in zip(("100", "110", "200", "210", "220"), (3.69, 6.39, 7.38, 9.76, 12.79)):
        window = np.abs(x - nominal) < .15
        def maximum(y):
            return round(float(x[window][np.argmax(y[window])]), 5)
        peaks.append(dict(hkl=hkl, calculated=maximum(sim), archived=maximum(old_sim),
                          observed=maximum(obs)))
    errors = np.array([row["observed"] - row["calculated"] for row in peaks])
    if any(row["calculated"] != row["archived"] for row in peaks):
        raise ValueError("Peak displacement relative to the archived grid")
    if not (reference["max_abs"] < .002 and reference["pearson"] > .99999):
        raise ValueError(f"Full curve outside reconstruction tolerance: {reference}")
    return {"vs_archive_3_20": reference, "n_processed": int(mask.sum()),
            "vs_experiment_3.25_15": agreement(sim),
            "archive_vs_experiment_3.25_15": agreement(old_sim),
            "maxima_deg": peaks, "peak_rmse_deg": float(np.sqrt(np.mean(errors**2)))}


def validate_small_sheet(lattice, atoms, x, q, out):
    """Independent, unbinned pair sum; requires the optional backend."""
    from importlib.metadata import version

    import torch
    from debyecalculator import DebyeCalculator

    if version("debyecalculator") != "1.0.14":
        raise ValueError("Use DebyeCalculator 1.0.14")
    shifts = sheet_indices(1) @ lattice[:2]
    xyz = np.vstack([(coords + shifts[:, None, :]).reshape(-1, 3)
                     for coords in atoms.values()])
    symbols = [e for e in atoms for _ in range(len(atoms[e]) * len(shifts))]
    calc = DebyeCalculator(device="cpu", qmin=.2, qmax=1.5, qstep=.01,
                           biso=B_ISO, dtype=torch.float64, batch_size=1000)
    # The default uniform q grid is not uniform in angle. Set the exact grid
    # before the package creates its atomic form factors from the structure.
    calc.q = torch.tensor(q, dtype=torch.float64).reshape(-1, 1)
    backend_q, direct = calc.iq((symbols, xyz))
    np.testing.assert_allclose(backend_q.ravel(), q, rtol=0, atol=1e-12)
    # The package counts i<j plus half the self term; normalization cancels 2.
    exact = profile(2 * direct.ravel())
    approx = profile(scattering(lattice, atoms, 1, .01, q))
    np.savetxt(out / "small_sheet.csv", np.column_stack((x, approx, exact, approx-exact)),
               delimiter=",", header="two_theta_deg,histogram,direct,histogram_minus_direct",
               comments="")
    result = difference(approx, exact)
    if not (result["max_abs"] < .0001 and result["pearson"] > .9999999):
        raise ValueError(f"Direct-pair check failed: {result}")
    return {**sheet_stats(lattice, atoms, 1), **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cif", type=Path, default=CIF)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/bbc_debye")
    parser.add_argument("--compare", action="store_true", help="Also compare to archived curves")
    parser.add_argument("--backend", action="store_true", help="Also check the 938-site direct sum")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lattice, atoms = read_cell(args.cif)
    x = np.arange(3.0, 20 + STEP_DEG/2, STEP_DEG)
    q = 4 * np.pi * np.sin(np.deg2rad(x/2)) / WAVELENGTH
    y = profile(scattering(lattice, atoms, 24, .04, q))
    if not np.isfinite(y).all():
        raise ArithmeticError("Nonfinite profile")
    np.savetxt(args.out / "from_cif.csv", np.column_stack((x, y)), delimiter=",",
               header="two_theta_deg,finite_monolayer_debye", comments="")
    report = {"radius24": sheet_stats(lattice, atoms, 24), "grid_points": len(x)}
    if args.compare:
        report.update(compare(x, y, args.out))
    if args.backend:
        report["direct_check"] = validate_small_sheet(lattice, atoms, x, q, args.out)
    content = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "check.json").write_text(content + "\n", encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
