"""Regenerate and test BTB/BBC torsional integrations from frozen solvent-DFT fits.

Run with --supplement EXTRACTED_DATA --output NEW_DIRECTORY. Each process
draws and predicts all 65536 configurations from scratch, including the
first 16384; the frozen arrays are opened only after predictions are written.
No Gaussian calculations, refitting, or cluster access are involved.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

KERNELS = {
    "bounded_equivariant_angle_residual_20261122.py":"f7c285741e8a79d7c2bbeebfd8aab3c964f7a1a276d642d942308d1dd7be7bc8",
    "coupled_torsion_kernel_20261120.py":"b9e8aa7bf6b7bfe82e0a0ebeafb490ead9a05503a88e34ea1987bc5d5112607b",
    "equivariant_angle_residual_20261120.py":"335538f5a6b8b5983b925c05eace69452bf45cc1c7c81558b9ad638970d388de",
    "separable_boltzmann_proposal_v1_20261124.py":"c3d21437370b0b3aa59d374fabea7e4b8266eccc5fb91cb3446398b099a353a4",
    "torsion_energy_gp_20261120.py":"699fd903b9eaf157207aa02ff146184136df4ac289fffb722caea62df43dc2c0",
}
ARRAY_ATOL = {"q":1.e-12,"log_density":1.e-12,"raw_primary":1.e-10,"raw_physical":1.e-10,
              "nearest_training_rms_deg":1.e-10,"energy_separable":1.e-8,
              "energy_within":1.e-8,"energy_coupled":1.e-8}
PROB_ATOL = 1.e-11
SEEDS = (20261123, 20261124)
RT = 0.00198720425864083 * 378.15


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weights(e, log_density):
    v = -e / RT - log_density
    w = np.exp(v - v.max())
    return w / w.sum()


def summarize(e, raw, ld):
    w = weights(e,ld)
    arm = raw[:,0]
    valid = (arm >= 0.) & (arm <= 1.)
    lo, hi = np.cos(np.deg2rad([56.4,46.4]))**2
    lower = w[valid & (arm >= lo) & (arm <= hi)].sum()
    invalid = w[~valid].sum()
    return {"lower":float(lower),"upper":float(lower+invalid),
            "unresolved_mass":float(invalid),"effective_sample_size":float(1./np.sum(w*w))}


def harmonic(q, coeff):
    # Tensor-product basis order agrees with the rigid-reference Cartesian
    # calibration in export_sampling_models.py. The physical map has degree
    # two in the Fourier expansion of each signed single-bond torsion.
    rad = np.deg2rad(q)
    single = np.stack((np.ones_like(rad),np.cos(rad),np.sin(rad),np.cos(2*rad),np.sin(2*rad)),axis=-1)
    d = q.shape[-1]
    basis = np.stack([np.prod(single[:,:,np.arange(d),c],axis=-1)
                      for c in itertools.product(range(5),repeat=d)],axis=-1)
    return np.einsum("naf,af->na",basis,coeff)


def nearest(q, train):
    # A cyclic arm relabeling and a simultaneous inversion of all torsions
    # are symmetry-equivalent; independent reflection of each arm is not.
    distances = []
    for turn in range(3):
        rolled = np.roll(train,turn,axis=1)
        for sign in (-1.,1.):
            delta = (q[:,None]-sign*rolled[None]+180.)%360.-180.
            distances.append(np.sqrt(np.mean(delta*delta,axis=(-2,-1))).min(axis=1))
    return np.minimum.reduce(distances)


def check_arrays(estimate, ref):
    if set(estimate) != set(ref.files) or set(estimate) != set(ARRAY_ATOL):
        raise ValueError("Unexpected numerical array inventory")
    differences = {}
    for name,tol in ARRAY_ATOL.items():
        truth = ref[name]
        actual = estimate[name]
        if actual.shape != truth.shape or not np.isfinite(truth).all() or not np.isfinite(actual).all():
            raise ValueError(f"Invalid shape or nonfinite values: {name}")
        delta = float(np.abs(actual-truth).max())
        differences[name]={"max_abs_difference":delta,"abs_tolerance":tol}
        if delta > tol:
            raise ValueError(f"{name} maximum absolute discrepancy {delta} exceeds {tol}")
    return differences


def regenerate(args):
    root,out,linker,bins,seed = args
    out = Path(out)
    science = Path(root)/"sampling"
    kernel_dir = science/"kernels"
    for name,sha in KERNELS.items():
        if digest(kernel_dir/name) != sha:
            raise ValueError("Numerical kernel differs: "+name)
    sys.path.insert(0,str(kernel_dir))
    import separable_boltzmann_proposal_v1_20261124 as proposal
    import torsion_energy_gp_20261120 as energy
    import equivariant_angle_residual_20261120 as ordinary
    import bounded_equivariant_angle_residual_20261122 as bounded

    with threadpool_limits(1):
        mp,pp = science/"models"/f"{linker}.json",science/"proposals"/f"{linker}_{bins}.json"
        model,spec = load(mp),load(pp)
        if model["linker"] != linker or spec["bins"] != bins:
            raise ValueError("Wrong linker or proposal")
        train = np.asarray(model["training_torsions_deg"])
        coeff = np.asarray(model["physical_fourier_coefficients"])
        pred = {"physical_plus_equivariant_residual": ordinary.predict,
                "physical_plus_bounded_equivariant_residual":bounded.predict}[model["primary"]]
        q,ld = proposal.draw(spec,16,seed)
        if q.shape != (65536,3,{"BTB":2,"BBC":3}[linker]) or ld.shape != (65536,):
            raise ValueError("Unexpected proposal shape")
        partials = {k:[] for k in ARRAY_ATOL if k not in ("q","log_density")}
        for start in range(0,len(q),128):
            part = q[start:start+128]
            phys = harmonic(part,coeff)
            partials["raw_physical"].append(phys)
            partials["raw_primary"].append(pred(model["angle_residual"],part,phys,return_raw=True)["raw_cos2"])
            partials["nearest_training_rms_deg"].append(nearest(part,train))
            for family in ("separable","within","coupled"):
                partials["energy_"+family].append(energy.predict(model["energy"][family],part))
        arrays = {"q":q,"log_density":ld,**{k:np.concatenate(v) for k,v in partials.items()}}
        fn = f"{linker}_{bins}_seed{seed}"
        np.savez_compressed(out/(fn+".npz"),**arrays)
        # Comparisons begin here. None of these references entered generation.
        ref_root = Path(root)/"integrations" if bins == 1024 else science/"reference2048"
        ref_path = ref_root/linker/f"seed{seed}.npz"
        with np.load(ref_path,allow_pickle=False) as ref:
            differences = check_arrays(arrays,ref)
            summary = summarize(arrays["energy_separable"],arrays["raw_primary"],ld)
            reference = summarize(ref["energy_separable"],ref["raw_primary"],ref["log_density"])
            prob_delta = max(abs(summary[k]-reference[k]) for k in ("lower","upper","unresolved_mass"))
            if prob_delta > PROB_ATOL:
                raise ValueError(f"Target-band fraction changed by {prob_delta}")
        report = dict(linker=linker, bins=bins, seed=seed, n_drawn=len(q), n_fresh_predictions=len(q),
                      n_reused_prefix_predictions=0, n_new_dft=0, selected_energy_family="separable",
                      model_sha256=digest(mp), proposal_sha256=digest(pp), reference_sha256=digest(ref_path),
                      array_comparisons=differences, fresh_statistics=summary, reference_statistics=reference,
                      max_abs_probability_difference=prob_delta, probability_abs_tolerance=PROB_ATOL)
        (out/(fn+".json")).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print(f"{fn}: passed all array and probability comparisons",flush=True)
        return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--supplement",required=True,type=Path,help="Root of extracted data ZIP")
    p.add_argument("--output",required=True,type=Path,help="A new output directory")
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--bins",type=int,nargs="+",default=[1024,2048],choices=(1024,2048))
    args = p.parse_args()
    bins = sorted(set(args.bins))
    if not 1 <= args.jobs <= 8:
        p.error("--jobs must be between 1 and 8")
    args.output.mkdir(parents=True,exist_ok=False)
    jobs = [(args.supplement.resolve(),args.output.resolve(),l,b,seed) for l in ("BTB","BBC")
            for b in bins for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(regenerate,jobs))
    report = {"status":"PASS","target":"one specified arm, acute central to O-C-O plane, 51.4 +/- 5 degrees",
              "temperature_K":378.15,"total_new_dft":0,"total_new_fits":0,
              "total_fresh_predictions":sum(x["n_fresh_predictions"] for x in results),
              "scope":"Numerical reproducibility on fixed torsional models, not experimental validation.",
              "groups":results}
    (args.output/"sampling_audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(f"PASS: {len(results)} integrations; {report['total_fresh_predictions']} fresh configurations")


if __name__ == "__main__":
    main()
