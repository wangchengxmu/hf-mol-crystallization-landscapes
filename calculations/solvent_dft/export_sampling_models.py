"""Export numerical BTB/BBC sampling models from the hash-bound source snapshot.

The Fourier coefficients here are calculated from the frozen physical model,
not fitted to the saved integration arrays. No integration array is read.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

from threadpoolctl import threadpool_limits

SNAP = "union_joint342_20261125_0722"
SNAP_SHA = "e86ccfd82a4d5a50e685a37752bb08039f870c8a56f89fe1c79e356959b874d7"
PRE = "joint342_factorized_importance_20261125_0724"
PRE_SHA = "f0797e3d5b8fafd40194a131d31d11eff17b04672ab0ca3e177904e6694848ed"
KERNELS = ("bounded_equivariant_angle_residual_20261122", "equivariant_angle_residual_20261120",
           "coupled_torsion_kernel_20261120", "torsion_energy_gp_20261120",
           "separable_boltzmann_proposal_v1_20261124")


def read(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Source digest mismatch for {path.name}")
    return json.loads(data)


def export(calc, output):
    snapshot = read(calc / SNAP / "snapshot_manifest.json", SNAP_SHA)
    precursor = read(calc / PRE / "manifest.json", PRE_SHA)
    def load(name):
        return read(calc / SNAP / name, snapshot["payloads"][name])
    energy, angle, rows = load("energy_models.json"), load("angle_models.json"), load("training_data.json")
    sys.path.insert(0, str(calc.resolve()))
    from harmonic_linker_physical_map_20261123 import HarmonicLinkerPhysicalMap
    output.mkdir(parents=True, exist_ok=False)
    for sub in ("models", "proposals", "kernels"):
        (output/sub).mkdir()
    for stem in KERNELS:
        fn = stem + ".py"
        path = calc/fn
        if hashlib.sha256(path.read_bytes()).hexdigest() != precursor["source_pins"][fn]:
            raise ValueError(f"Numerical kernel digest mismatch: {fn}")
        shutil.copyfile(path, output/"kernels"/fn)
    with threadpool_limits(1):
        for linker in ("BTB", "BBC"):
            physical = HarmonicLinkerPhysicalMap(angle[linker]["physical"])
            mode = angle[linker]["primary"]
            key = {"physical_plus_equivariant_residual":"residual",
                   "physical_plus_bounded_equivariant_residual":"bounded_residual"}[mode]
            model = {"linker":linker, "source_snapshot_sha256":SNAP_SHA, "primary":mode,
                     "angle_residual":angle[linker][key], "energy":energy[linker]["models"],
                     "physical_fourier_coefficients":physical.coefficients.tolist(),
                     "physical_cartesian_parity":physical.parity_report,
                     "training_torsions_deg":[r["q"] for r in rows if r["linker"] == linker]}
            (output/"models"/f"{linker}.json").write_text(json.dumps(model, allow_nan=False)+"\n",encoding="utf-8")
            for bins in (1024,2048):
                name = f"{linker.lower()}_proposal{bins}.json"
                read(calc/PRE/name, precursor["payloads"][name])
                shutil.copyfile(calc/PRE/name, output/"proposals"/f"{linker}_{bins}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calculation-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    export(args.calculation_root, args.output)
