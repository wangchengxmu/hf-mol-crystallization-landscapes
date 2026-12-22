"""Build the v2 data asset from pinned v1 inputs, checking all unchanged members."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

from target_band import check_table, tables, verify_digest

HERE = Path(__file__).resolve().parent
V1 = "5bf82183ec6add3d2efe7f5c3df4e9a014887451c7777bef75baa013066056ef"


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


def csv_bytes(rows):
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue().encode()


def build(source, proposal, output):
    verify_digest(source, V1)
    with ZipFile(source) as src:
        changes = {"sampling/proposals/NTB_1024.json": proposal.read_bytes()}
        coords = json.loads(src.read("observations/coordinates.json"))
        for linker, arm, old, new in (("NTB", 1, 2, 20), ("BTB", 0, 11, 33), ("BBC", 0, 17, 51)):
            row = coords[linker]["axes_1based"][arm][0]
            if row[0] != old:
                raise ValueError("Unexpected original torsion definition")
            row[0] = new
        changes["observations/coordinates.json"] = encode(coords)
        results = tables(src)
        with (HERE / "reference/analysis/final_population_summary.csv").open(encoding="utf-8") as f:
            check_table(results["population_summary"], list(csv.DictReader(f)), "independent summary")
        for name, rows in results.items():
            changes[f"results/{name}.csv"] = csv_bytes(rows)
        intro = src.read("README.md").decode().split("## Offline reproduction")[0]
        intro = intro.replace("Select the event for arm 0.", "Select arm 0 or require all three arms simultaneously.")
        intro = intro.replace("BTB/BBC numerical models", "NTB proposal, BTB/BBC numerical models")
        intro = intro.replace("Plane and torsion atom lists", "Fitted plane and torsion atom lists")
        changes["README.md"] = (intro + (HERE / "supplement_scope.md").read_text(encoding="utf-8")).encode()
        # Use the versioned source release for all commands. Do not ship stale v1 runners.
        prior = {x["path"]: x for x in json.loads(src.read("MANIFEST.json"))["files"]}
        keep = {p for p in prior if not p.startswith("code/")}
        manifest = []
        output.parent.mkdir(exist_ok=True, parents=True)
        with ZipFile(output, "x") as dest:
            def put(name, data):
                info = ZipInfo(name, (2020, 1, 1, 0, 0, 0))
                info.external_attr = 0o100644 << 16
                dest.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)

            for name in sorted(keep | changes.keys()):
                data = changes[name] if name in changes else src.read(name)
                item = dict(path=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
                if name not in changes and item != prior[name]:
                    raise ValueError(f"Source member mismatch: {name}")
                manifest.append(item)
                put(name, data)
            put("MANIFEST.json", encode({"schema": "hf-mol-solvent-dft-data/2", "files": manifest}))
    with ZipFile(output) as dest:
        for item in manifest:
            if hashlib.sha256(dest.read(item["path"])).hexdigest() != item["sha256"]:
                raise ValueError(item["path"])
    print(hashlib.sha256(output.read_bytes()).hexdigest(), output.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="pinned v1 ZIP")
    parser.add_argument("proposal", type=Path, help="sampling/proposals/NTB_1024.json from v2")
    parser.add_argument("output", type=Path, help="new v2 ZIP")
    args = parser.parse_args()
    build(args.source, args.proposal, args.output)
