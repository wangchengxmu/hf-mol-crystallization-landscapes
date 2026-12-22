"""Recompute the free-linker cost for arm 0 at 51.4 degrees from a data ZIP.

Default: optimize the released surfaces from each stored starting point.
--evaluate-only: recompute energies and angles at archived solutions only.
Neither mode submits Gaussian calculations or certifies global minima.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from target_search import Surface

TARGET = 51.4
TARGET_COS2 = np.cos(np.deg2rad(TARGET)) ** 2
LINKERS = ("BTC", "NTB", "BTB", "BBC")
HARTREE_TO_KCAL = 627.5094740631


def check_close(label, computed, expected, atol):
    if not np.allclose(computed, expected, rtol=0, atol=atol):
        raise ValueError(f"{label}: expected {expected}, got {computed} (tolerance {atol})")


def direct_cost(z, linker):
    """Subtract the lowest optimized reference from the best constrained SCF."""
    def lowest(prefix, suffix, expected):
        files = [n for n in z.namelist() if n.startswith(prefix) and n.endswith(suffix)]
        if len(files) != expected:
            raise ValueError(f"{linker}: expected {expected} logs, found {len(files)}")
        values = {}
        for name in files:
            log = z.read(name)
            if b"Normal termination" not in log or b"Optimization completed" not in log:
                raise ValueError(f"{name}: incomplete optimization")
            values[name] = float(re.findall(rb"SCF Done:.*?=\s*(-?\d+\.\d+)", log)[-1])
        return min(values.values())

    free = lowest("gaussian/fit/" + linker.lower() + "_", "optfreq/gaussian.log", 2)
    target = lowest("gaussian/direct_target/" + linker.lower() + "_", "/gaussian.log", 8)
    return (target - free) * HARTREE_TO_KCAL


def evaluate_saved(model, data):
    """Check every saved constrained and free solution, not only the winner."""
    targets, free = data["search"]["records"], data["unconstrained_searches"]
    q = np.asarray([t["q"] for t in targets + free])
    e = model.energy(q)
    raw = model.raw_cos2(q[:len(targets)])
    check_close("saved solution energies", e, [t["energy"] for t in targets + free], 1e-8)
    check_close("saved solution cos²", raw, [t["raw_cos2"] for t in targets], 1e-9)
    check_close("target angle (cos²)", raw[:, 0], TARGET_COS2, 1e-6)
    if not np.all((raw >= 0) & (raw <= 1)):
        raise ValueError("Unresolved terminal tilt in saved target solutions")
    baseline = min(np.min(e[len(targets):]), min(model.em["y"]))
    check_close("reference minimum", baseline, data["fitted_reference_minimum"], 1e-8)
    return float(np.min(e[:len(targets)]) - baseline)


def optimize(model, starts):
    """Independent replay with vectorized central differences in degrees."""
    dim = model.dim
    bounds = [(-180, 180)] * (3 * dim)
    n = len(bounds)
    step = 1e-4
    offsets = step * np.concatenate((np.eye(n), -np.eye(n)))

    def gradient(f, flat):
        result = f((flat + offsets).reshape(2 * n, 3, dim))
        return (result[:n] - result[n:]) / (2 * step)

    def energy(flat):
        return model.energy(flat.reshape(1, 3, dim))[0]

    def constraint(flat):
        return model.raw_cos2(flat.reshape(1, 3, dim))[0, 0] - TARGET_COS2

    def run(initial, constrained):
        kwargs = dict(method="L-BFGS-B", options={"ftol": 1e-11, "maxiter": 200})
        if constrained:
            kwargs = dict(method="SLSQP", options={"ftol": 1e-8, "maxiter": 200},
                          constraints={"type": "eq", "fun": constraint,
                                       "jac": lambda x: gradient(model.raw_cos2, x)[:, 0]})
        opt = minimize(energy, initial.ravel(), bounds=bounds,
                       jac=lambda x: gradient(model.energy, x), **kwargs)
        q = opt.x.reshape(3, dim)
        raw = model.raw_cos2(q[None])[0]
        feasible = bool(opt.success and np.isfinite(opt.fun))
        if constrained:
            feasible &= bool(abs(raw[0] - TARGET_COS2) <= 1e-6 and np.all((raw >= 0) & (raw <= 1)))
        return dict(q=q.tolist(), energy=float(opt.fun), raw_cos2=raw.tolist(),
                    message=str(opt.message), feasible=feasible, success=bool(opt.success))

    free = [run(q, False) for q in starts[:6]]
    successful = [r["energy"] for r in free if r["feasible"]]
    if not successful:
        raise ValueError("No successful unconstrained optimization")
    baseline = min(min(model.em["y"]), min(successful))
    records = []
    for i, initial in enumerate(starts):
        offset = 0.5 + 0.1 * (i % 3)
        trials = [run((initial + delta + 180) % 360 - 180, True)
                  for delta in (0, offset, -offset)]
        best = min(trials, key=lambda r: (not r["feasible"], r["energy"]))
        records.append(dict(best, index=i, attempts=trials))
    feasible = [r for r in records if r["feasible"]]
    if not feasible:
        raise ValueError("No feasible constrained optimization")
    best = min(feasible, key=lambda r: r["energy"])
    return dict(search=dict(n_starts=len(starts), n_feasible=len(feasible),
                            n_optimizer_calls=3 * len(starts), records=records, best=best),
                unconstrained_searches=free, fitted_reference_minimum=baseline,
                best_target_cost_relative_to_fitted_minimum=best["energy"] - baseline)


def run_linker(z, linker, ref, evaluate_only):
    model = Surface(linker, z)
    data = json.loads(z.read(f"results/target_search/{linker}.json"))
    if data["target_deg"] != TARGET or data["target_arm_zero_based"] != 0:
        raise ValueError(f"{linker}: unexpected angle or target arm")
    if len(data["starts"]) != int(ref["fitted_starts"]) or len(data["search"]["records"]) != len(data["starts"]):
        raise ValueError(f"{linker}: inconsistent number of starts")
    # Use only initial torsions for the replay, never saved optima as warm starts.
    result = {} if evaluate_only else optimize(model, np.asarray(data["starts"]))
    archived = evaluate_saved(model, data)
    direct = direct_cost(z, linker)
    reference = float(ref["fitted_target_cost_kcal_mol"])
    check_close("saved optimum", archived, reference, 1e-8)
    check_close("archived target cost", data["best_target_cost_relative_to_fitted_minimum"], reference, 1e-8)
    check_close("direct DFT cost", direct, float(ref["direct_DFT_target_cost_kcal_mol"]), 1e-8)
    if evaluate_only:
        result.update(search={"n_feasible": len(data["search"]["records"])},
                      best_target_cost_relative_to_fitted_minimum=archived)
    fitted = result["best_target_cost_relative_to_fitted_minimum"]
    check_close("fitted target cost", fitted, reference, 5e-5)
    if result["search"]["n_feasible"] != int(ref["fitted_feasible"]):
        raise ValueError(f"{linker}: changed number of feasible parent starts")
    summary = dict(linker=linker, fitted_target_cost_kcal_mol=fitted,
                   direct_DFT_target_cost_kcal_mol=direct, fitted_starts=len(data["starts"]),
                   fitted_feasible=result["search"]["n_feasible"])
    result.update(linker=linker, starts=data["starts"], selected_family=model.family,
                  archived_cost_recomputed_kcal_mol=archived, direct_cost_kcal_mol=direct,
                  target_deg=TARGET, target_arm_zero_based=0, global_minimum_certified=False,
                  optimization_rerun=not evaluate_only)
    return result, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("supplement", type=Path, help="Unextracted solvent-DFT ZIP")
    parser.add_argument("--linker", choices=LINKERS, action="append", help="Repeat to select several")
    parser.add_argument("--out", type=Path, help="New output directory; omit for a text summary only")
    parser.add_argument("--evaluate-only", action="store_true", help="Replay saved solutions without optimizing")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    rows = {}
    with ZipFile(args.supplement) as z, threadpool_limits(1):
        table = csv.DictReader(io.StringIO(z.read("results/target_costs.csv").decode("utf-8-sig")))
        refs = {row["linker"]: row for row in table}
        for linker in dict.fromkeys(args.linker or LINKERS):
            result, rows[linker] = run_linker(z, linker, refs[linker], args.evaluate_only)
            if args.out:
                (args.out / f"{linker}_target.json").write_text(
                    json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(json.dumps(rows[linker], allow_nan=False), flush=True)
    if args.out:
        report = dict(status="PASS", optimization_rerun=not args.evaluate_only, results=rows)
        (args.out / "summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        with (args.out / "target_costs.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=next(iter(rows.values())).keys())
            writer.writeheader()
            writer.writerows(rows.values())
    print("PASS:", "saved solutions checked" if args.evaluate_only else "fitted minima reoptimized")


if __name__ == "__main__":
    main()
