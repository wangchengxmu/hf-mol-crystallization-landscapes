"""Verify the v2 archive, refit selected kernels and replay torsional calculations."""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import scipy

from target_band import FIELDS, SEEDS, check_table, evaluate, verify_digest

HERE = Path(__file__).resolve().parent


def run(*command):
    cmd = [sys.executable, "-B", "-X", "utf8", *map(str, command)]
    print("$", *cmd, flush=True)
    subprocess.run(cmd, check=True, cwd=HERE, env=dict(os.environ, PYTHONUTF8="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1"))


def regenerate(archive, out, jobs):
    # Only sampling data and the digest-pinned BTB/BBC kernels are needed on disk.
    extracted = out / "inputs"
    with ZipFile(archive) as z:
        for name in z.namelist():
            if name.startswith(("integrations/BTB/", "integrations/BBC/", "sampling/")):
                z.extract(name, extracted)
    left, right = out / "btc_ntb", out / "btb_bbc"
    run("regenerate_btc_ntb.py", "--archive", archive, "--output", left, "--jobs", jobs)
    run("regenerate_sampling.py", "--supplement", extracted, "--output", right, "--jobs", jobs)
    run("verify_sampling_archive.py", "--archive", archive, "--output", right,
        "--report", out / "sampling_archive.json")
    # Integrate the new primary samples, not the arrays in the ZIP.
    fresh = []
    for linker, (energy, angle, density) in FIELDS.items():
        for seed in SEEDS:
            name = f"{linker}_seed{seed}.npz"
            path = left / name if linker in ("BTC", "NTB") else right / f"{linker}_1024_seed{seed}.npz"
            with np.load(path, allow_pickle=False) as arr:
                result = evaluate(arr[energy], arr[angle], arr[density] if density else None)
            fresh.append(dict(linker=linker, seed=seed, **result))
    ref = HERE / "reference/analysis/final_population_summary.csv"
    with ref.open(encoding="utf-8", newline="") as f:
        check_table(fresh, list(csv.DictReader(f)), "fresh population summary")
    with (out / "fresh_integrals.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fresh[0])
        writer.writeheader()
        writer.writerows(fresh)
    return sum(r["n"] for r in fresh) + 4 * 65536  # extra 2048-bin sensitivity runs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", required=True, type=Path, help="new results directory")
    p.add_argument("--full", action="store_true", help="also regenerate all samples from the models")
    p.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = p.parse_args()
    archive = args.archive.resolve(strict=True)
    digest = verify_digest(archive)
    out = args.out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    run("-m", "unittest", "-v", "test_target_band", "test_target_search", "test_btc_ntb",
        "test_regenerate_sampling", "reference.analysis.test_final_populations")
    run("refit.py", archive, "--out", out / "models")
    run("reference/analysis/search_final_target.py", archive, "--out", out / "targets")
    run("target_band.py", archive, "--out", out / "integrals")
    count = regenerate(archive, out, args.jobs) if args.full else 0
    summary = dict(status="PASS", python=platform.python_version(), numpy=np.__version__,
                   scipy=scipy.__version__, archive_sha256=digest, full=args.full,
                   fresh_predictions=count, new_gaussian_jobs=0,
                   targets=json.loads((out / "targets/summary.json").read_text())["results"],
                   refits=json.loads((out / "models/refits.json").read_text()))
    (out / "verification.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"PASS: log checks, refits, constrained searches and integrations; {count} fresh predictions.")


if __name__ == "__main__":
    main()
