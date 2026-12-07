"""Compare completed fresh draws to the exact distributed supplement and its 2^14 precursors."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from regenerate_sampling import ARRAY_ATOL, KERNELS, check_arrays


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda:f.read(2**20),b""):
            h.update(buf)
    return h.hexdigest()


def audit(archive, output, report_path):
    if report_path.exists():
        raise FileExistsError(report_path)
    run = json.loads((output/"sampling_audit.json").read_text(encoding="utf-8"))
    if run["status"] != "PASS" or run["total_new_dft"] != 0:
        raise ValueError("Fresh sample audit was not completed without DFT")
    checks = []
    with zipfile.ZipFile(archive) as z:
        def read_verified(name,sha):
            data = z.read(name)
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError("Distributed bytes differ from those used to regenerate: "+name)
            return data
        for file,sha in KERNELS.items():
            read_verified("sampling/kernels/"+file,sha)
        for row in run["groups"]:
            ligand,seed,bins = row["linker"],row["seed"],row["bins"]
            read_verified(f"sampling/models/{ligand}.json",row["model_sha256"])
            read_verified(f"sampling/proposals/{ligand}_{bins}.json",row["proposal_sha256"])
            prefix = "integrations" if bins == 1024 else "sampling/reference2048"
            final_bytes = read_verified(f"{prefix}/{ligand}/seed{seed}.npz",row["reference_sha256"])
            precursor_path = f"sampling/precursor/{ligand}/{bins}_seed{seed}.npz"
            precursor = z.read(precursor_path)
            with (np.load(output/f"{ligand}_{bins}_seed{seed}.npz",allow_pickle=False) as new,
                  np.load(io.BytesIO(final_bytes),allow_pickle=False) as final,
                  np.load(io.BytesIO(precursor),allow_pickle=False) as old):
                arrays = {k:new[k] for k in new.files}
                full = check_arrays(arrays, final)
                sub = check_arrays({k:arrays[k][:16384] for k in ARRAY_ATOL}, old)
            checks.append(dict(linker=ligand,seed=seed,bins=bins,precursor_n=16384,final_n=65536,
                               precursor_sha256=hashlib.sha256(precursor).hexdigest(),
                               precursor_array_comparisons=sub, final_array_comparisons=full))
    report = dict(status="PASS", archive_name=archive.name, archive_sha256=file_sha(archive),
                  fresh_draws_verified=sum(x["final_n"] for x in checks),
                  predecessor_prefixes_verified=len(checks), groups=checks)
    report_path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(f"PASS: {len(checks)} distributed 2^14 predecessors and 2^16 final ensembles")


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for option in ("archive","output","report"):
        ap.add_argument("--"+option,type=Path,required=True)
    a=ap.parse_args()
    audit(a.archive,a.output,a.report)
