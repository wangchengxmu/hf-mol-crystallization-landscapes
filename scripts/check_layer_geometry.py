"""Measure terminal ring and O-C-O tilts separately on the finite, orthogonal drawing CIFs."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/figure1/mol_models"


def atoms(path):
    # Narrow parser for these specific P1, orthogonal, finite models only.
    lines = [s.split() for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    params = {r[0]: float(r[1]) for r in lines if r[0].startswith(("_cell_angle_", "_cell_length_"))}
    if any(params["_cell_angle_" + k] != 90 for k in ("alpha", "beta", "gamma")):
        raise ValueError("Requires orthogonal cell")
    lengths = [params["_cell_length_" + k] for k in "abc"]
    return {symbol: np.array([r[3:6] for r in lines if r[0] == symbol and len(r) == 7],
                             dtype=float)*lengths for symbol in ("Hf", "C", "O")}


def ring_containing(i, adjacency):
    def walk(chain):
        if len(chain) == 6:
            if adjacency[chain[-1], chain[0]]:
                yield tuple(sorted(chain))
        else:
            for j in np.flatnonzero(adjacency[chain[-1]]):
                if j not in chain:
                    yield from walk(chain + [j])
    ring, = set(walk([i]))
    return list(ring)


def tilt(x):
    n = np.linalg.svd(x - x.mean(0), full_matrices=False)[2][-1]
    return float(np.degrees(np.arccos(abs(n[2]))))


def measure(record):
    data = atoms(ROOT / record["cif"])
    c, o, hf = (data[k] for k in ("C", "O", "Hf"))
    cc = cdist(c, c)
    adjacent = (cc > 1.0) & (cc < 1.65)
    out = []
    for i, distances in enumerate(cdist(c, o)):
        oxy = o[distances < 1.6]
        if len(oxy) != 2:
            continue
        ipso, = np.flatnonzero(adjacent[i])
        ring = c[ring_containing(ipso, adjacent)]
        lengths = cdist(oxy, hf).min(axis=1)
        out.append(dict(linker=record["system"], carbon_index_1based_among_C=i+1,
                        ring_to_xy_deg=tilt(ring), oco_to_xy_deg=tilt(np.vstack((c[i], oxy))),
                        O1_Hf_A=lengths[0], O2_Hf_A=lengths[1]))
    if len(out) != 18:
        raise ValueError("Expected six tritopic linkers per finite patch")
    for field, keys in (("measured_angle_range_deg", ["ring_to_xy_deg"]),
                        ("O_Hf_distance_range_A", ["O1_Hf_A", "O2_Hf_A"])):
        values = [row[k] for row in out for k in keys]
        np.testing.assert_allclose([min(values), max(values)], record[field], atol=5e-5, rtol=0)
    return out


def main():
    records = json.loads((ASSETS / "model_validation.json").read_text(encoding="utf-8"))["systems"]
    rows = [row for entry in records for row in measure(entry)]
    path = ROOT / "outputs/layer_geometry.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} terminal groups checked; XY is the reference layer plane.")


if __name__ == "__main__":
    main()
