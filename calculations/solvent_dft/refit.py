"""Reconstruct labels from Gaussian logs and refit the selected kernels, offline."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.special import logit
from threadpoolctl import threadpool_limits

from target_search import Surface

HARTREE = 627.5094740631


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def dihedrals(x, axes):
    a, b, c, d = np.moveaxis(x[axes - 1], -2, 0)
    axis = unit(c - b)
    v, w = a - b, d - c
    v -= axis * (v * axis).sum(-1, keepdims=True)
    w -= axis * (w * axis).sum(-1, keepdims=True)
    return np.degrees(np.arctan2((np.cross(axis, v) * w).sum(-1), (v * w).sum(-1)))


def tilts(x, definition):
    center = x[np.array(definition["central_plane_1based"]) - 1]
    center -= center.mean(0)
    normal = unit(np.cross(center, np.roll(center, -1, axis=0)).sum(0))
    p = x[np.array(definition["OCO_planes_1based"]) - 1]
    n = unit(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
    return np.degrees(np.arccos(np.clip(abs(n @ normal), 0, 1)))


def delta(q1, q2):
    return abs((np.asarray(q1) - q2 + 180) % 360 - 180)


def parse_log(z, path, log, coords, atom_numbers, obs):
    _, group, job, _ = path.split("/")
    linker = job[:3].upper()
    definition = coords[linker]
    axes = np.array(definition["axes_1based"])
    output = json.loads(z.read(path[:-12] + "output.json"))
    deck = z.read(path[:-12] + "input.gjf").decode()
    for marker in (b"Standard basis: def2SVP", b"Optimization completed", b"Normal termination",
                   b"E(RwB97XD)", b"n,n-DiMethylFormamide", b"SMD", b"Multiplicity = 1"):
        require(marker in log, f"{job}: missing {marker!r}")
    for marker in ("wb97xd/def2svp", "scrf=(smd,solvent=n,n-dimethylformamide)", "\n0 1\n"):
        require(marker in deck.lower(), f"{job}: missing {marker}")
    e = float(re.findall(rb"SCF Done:.*?=\s*(-?\d+\.\d+)", log)[-1])
    start = log.rindex(b"Input orientation:")
    lines = log[start:].splitlines()[5:5+len(atom_numbers[linker])]
    x = np.array([[float(v) for v in row.split()[-3:]] for row in lines])
    require([int(r.split()[1]) for r in lines] == output["atomic_numbers"] == atom_numbers[linker], job)
    require(e == output["final_scf_energy_hartree"], f"{job}: energy")
    require(np.array_equal(x, output["last_printed_xyz_angstrom"]), f"{job}: geometry")
    q, tilt = dihedrals(x, axes), tilts(x, definition)
    if group == "fit":
        require(np.array_equal(x, obs[job]["xyz"]), f"{job}: fitting geometry")
        require(delta(q, obs[job]["q"]).max() < 1e-8, f"{job}: fitted torsions")
        require(abs(tilt - obs[job]["actual_arm_angles_deg"]).max() < 1e-6, f"{job}: tilt")
    if group == "direct_target":
        require("QTIL(Frozen)" in deck and abs(tilt[0]-51.4) < 0.001, f"{job}: constrained tilt")
    elif "optfreq" not in job:
        frozen = [list(map(int, s.split()[1:5])) for s in deck.splitlines()
                  if s.startswith("D ") and s.endswith(" F")]
        require(frozen == axes.reshape(-1, 4).tolist(), f"{job}: frozen axes")
    else:
        freq = [float(v) for line in re.findall(rb"Frequencies --([^\n]*)", log) for v in line.split()]
        require(min(freq) > 0, f"{job}: reference frequency")
    inputs = deck.split("0 1\n", 1)[1].split("\n\n")[0].splitlines()
    initial = np.array([[float(s) for s in row.split()[1:4]] for row in inputs])
    return dict(group=group, linker=linker, e=e, q=q, tilt=tilt, initial=dihedrals(initial, axes))


def load_jobs(z):
    manifest = json.loads(z.read("MANIFEST.json"))
    inventory = {r["path"] for r in manifest["files"]}
    require(len(inventory) == len(manifest["files"]) == len(z.namelist()) - 1
            and inventory == set(z.namelist()) - {"MANIFEST.json"}, "Duplicate or missing ZIP members")
    coords = json.loads(z.read("observations/coordinates.json"))
    obs = {v["id"]: v for v in json.loads(z.read("observations/observations.json"))}
    atoms = {l: [r[0] for r in json.loads(z.read(f"observations/graphs/{l}.json"))["indexed_atoms"]]
             for l in coords}
    jobs = {}
    for entry in manifest["files"]:
        name = entry["path"]
        buf = z.read(name)
        require(len(buf) == entry["bytes"] and hashlib.sha256(buf).hexdigest() == entry["sha256"], name)
        if name.endswith("/gaussian.log"):
            job = name.split("/")[-2]
            require(job not in jobs, job)
            jobs[job] = parse_log(z, name, buf, coords, atoms, obs)
    require(Counter(r["group"] for r in jobs.values()) ==
            {"fit": 787, "direct_target": 32, "independent_test": 6}, "Unexpected job counts")
    require(set(obs) == {j for j, r in jobs.items() if r["group"] == "fit"}, "Fit IDs")
    return jobs


def energy_kernel(x, model):
    family, scale, period = model["form"]
    x = np.concatenate([x, np.array(model["anchor_q"])[None]])
    gram = np.zeros((len(x), len(x)))
    for roll in range(3):
        for sign in (1, -1):
            diff = 2*np.pi/period * (x[:, None] - sign*np.roll(x, roll, axis=1)[None])
            d = (np.cos(diff) - 1) / scale**2
            gram += np.exp(d).mean((2, 3))
            if family != "separable":
                gram += .45 * np.exp(d.sum(3)).mean(2)
            if family == "coupled":
                gram += .35 * np.exp(d.sum((2, 3)))
    gram /= 6
    return gram[:-1, :-1] - gram[-1:, :-1] - gram[:-1, -1:] + gram[-1, -1]


def angle_kernel(x, scale):
    trig = np.column_stack((np.sin(np.deg2rad(x)), np.cos(np.deg2rad(x))))
    mirror = trig.copy()
    mirror[:, :x.shape[1]] *= -1
    return sum(.5 * np.exp(-cdist(trig, t, "sqeuclidean") / (4*scale**2)) for t in (trig, mirror))


def refit(k, y, noise, reference):
    alpha = solve(k + np.eye(len(y))*noise**2, y, assume_a="pos")
    # Compare predictions: nearly collinear rows can amplify round-off in coefficients.
    error = np.max(abs(k @ (alpha - np.asarray(reference))))
    require(error < 1e-7, f"Refit drift: {error}")
    return alpha, float(error)


def refit_linker(z, jobs, linker, out):
    surface = Surface(linker, z)
    em, am = surface.em, surface.am
    ids = json.loads(z.read(f"models/{linker}/energy_models.json"))["training_ids"]
    require(set(ids) == {j for j, r in jobs.items() if r["linker"] == linker and r["group"] == "fit"},
            f"{linker}: IDs")
    q = np.stack([jobs[j]["q"] for j in ids])
    x = surface.representation(q)
    require(delta(x, np.asarray(em["X"])).max() < 1e-8, f"{linker}: energy inputs")
    reference = min((j for j in ids if "optfreq" in j), key=lambda j: jobs[j]["e"])
    e0 = jobs[reference]["e"]
    require(delta(x[ids.index(reference)], np.array(em["anchor_q"])).max() < 1e-8, "Energy anchor")
    y = np.array([(jobs[j]["e"]-e0)*HARTREE for j in ids])
    np.testing.assert_allclose(y, em["y"], rtol=0, atol=1e-9)
    gram = energy_kernel(x, em)
    alpha, eerr = refit(gram, y, em["noise_kcal_mol"]/em["amplitude_kcal_mol"], em["alpha"])
    rmse = np.sqrt(np.mean((gram @ alpha - y)**2))
    # Some tilt fits used the requested (deck) torsions, before Cartesian rounding.
    # Match each row against either measured or requested q; validate all cyclic copies.
    train = np.array(am["train_X"])
    selected = train[:len(ids)].reshape(q.shape)
    requested = np.stack([jobs[j]["initial"] for j in ids])
    use_requested = delta(selected, x).max((1, 2)) > 1e-7
    angle_q = q.copy()
    angle_q[use_requested] = requested[use_requested]
    xt = surface.representation(angle_q)
    ordered = np.concatenate([np.roll(xt, -i, 1).reshape(len(ids), -1) for i in range(3)])
    require(delta(ordered, train).max() < 1e-7, f"{linker}: tilt inputs")
    # Use the published full precision matrix after verifying its provenance.
    if use_requested.any():
        require(linker in ("BBC", "BTC"), "Unexpected input-coordinate branch")
        angle_q[use_requested] = selected[use_requested]
    b = surface.physical(angle_q)
    actual = np.stack([jobs[j]["tilt"] for j in ids])
    truth = np.cos(np.deg2rad(actual))**2
    if linker == "NTB":
        residual = actual - np.rad2deg(np.arccos(np.sqrt(b)))
    elif linker == "BBC":
        residual = logit(truth) - logit(b)
    else:
        residual = truth - b
    residual = residual.T.ravel()
    np.testing.assert_allclose(residual, am["train_y"], atol=1e-8, rtol=0)
    tilt_alpha, terr = refit(angle_kernel(train, am["scale"]), residual, am["noise"], am["alpha"])
    np.savez(out / f"{linker}_coefficients.npz", energy_alpha=alpha, angle_alpha=tilt_alpha,
             energy_X=x, energy_y=y, angle_X=train, angle_y=residual)
    validation = list(csv.DictReader(io.StringIO(z.read("results/model_validation.csv").decode("utf-8-sig"))))
    entry = dict(training_n=len(ids), energy_rmse_kcal_mol=float(rmse), reference=reference,
                 energy_prediction_max_delta=eerr, tilt_residual_prediction_max_delta=terr,
                 requested_angle_inputs=int(use_requested.sum()))
    for flag, key in (("True", "independent"), ("False", "sequential")):
        errors = []
        for r in validation:
            if r["linker"] != linker or r["independent_of_final_training"] != flag:
                continue
            j = r["job"]
            require((j in ids) == (flag == "False") and jobs[j]["linker"] == linker, j)
            observed = (jobs[j]["e"] - e0)*HARTREE
            require(abs(observed - float(r["observed_energy_kcal_mol"])) < 1e-8, j)
            errors.append(float(r["predicted_energy_kcal_mol"]) - observed)
        entry[key] = {"n": len(errors),
                      "rmse_kcal_mol": float(np.sqrt(np.mean(np.square(errors)))) if errors else None}
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with ZipFile(args.archive) as z, threadpool_limits(1):
        jobs = load_jobs(z)
        result = {l: refit_linker(z, jobs, l, args.out) for l in ("BTC", "NTB", "BTB", "BBC")}
    summary = {"verified_jobs": len(jobs), "refits": result}
    (args.out / "refits.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
