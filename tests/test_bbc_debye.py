from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.bbc_debye import form_factor, read_cell, scattering, sheet_indices


CELL = ROOT / "data" / "structures" / "hf_bbc_structural_model.cif"

# Waasmaier--Kirfel neutral-atom coefficients used by the implementation.
# Keeping the short table here makes the small direct-sum check independent of
# the implementation's form-factor helper.
_WK = {
    "C": (
        (2.657506, 1.078079, 1.490909, -4.241070, 0.713791),
        (14.780758, 0.776775, 42.086842, -0.000294, 0.239535),
        4.297983,
    ),
    "O": (
        (2.960427, 2.508818, 0.637853, 0.722838, 1.142756),
        (14.182259, 5.936858, 0.112726, 34.958481, 0.390240),
        0.027014,
    ),
    "Hf": (
        (30.617033, 15.145351, 54.933548, 4.096253, 16.896156),
        (1.795613, 9.934469, 0.000739, 76.189705, 0.175914),
        -49.719837,
    ),
}


def _independent_f0(element: str, q: np.ndarray) -> np.ndarray:
    a, b, c = _WK[element]
    x = (np.asarray(q, dtype=float) / (4.0 * np.pi)) ** 2
    return sum(ai * np.exp(-bi * x) for ai, bi in zip(a, b)) + c


def _direct_debye(
    lattice: np.ndarray,
    atoms: dict[str, np.ndarray],
    radius: int,
    q: np.ndarray,
) -> np.ndarray:
    """A deliberately simple ordered-pair-free Debye sum for a tiny sheet."""
    ij = [(i, j) for i in range(-radius, radius+1)
          for j in range(-radius, radius+1) if abs(i+j) <= radius]
    expanded: list[tuple[str, np.ndarray]] = []
    for element, xyz in atoms.items():
        for shift_i, shift_j in ij:
            shift = shift_i * lattice[0] + shift_j * lattice[1]
            expanded.extend((element, point + shift) for point in xyz)

    q = np.asarray(q, dtype=float)
    total = np.zeros_like(q)
    for i, (element_i, point_i) in enumerate(expanded):
        fi = _independent_f0(element_i, q)
        total += fi * fi
        for element_j, point_j in expanded[i + 1 :]:
            fj = _independent_f0(element_j, q)
            distance = np.linalg.norm(point_i - point_j)
            pair = np.sinc(q * distance / np.pi)
            pair *= np.exp(-1.5 * q * q / (8.0 * np.pi * np.pi))
            total += 2.0 * fi * fj * pair
    return total


class BBCDebyeTests(unittest.TestCase):
    def test_sheet_and_cif_counts(self) -> None:
        lattice, atoms = read_cell(CELL)
        self.assertEqual(lattice.shape, (3, 3))
        self.assertEqual({key: len(value) for key, value in atoms.items()}, {"C": 96, "O": 32, "Hf": 6})
        self.assertEqual(len(sheet_indices(24)), 1801)
        self.assertEqual(len(sheet_indices(1)), 7)
        sheet = sheet_indices(24)
        self.assertEqual(sheet.shape, (1801, 2))
        self.assertEqual(len(np.unique(sheet, axis=0)), 1801)
        self.assertLessEqual(np.abs(sheet).max(), 24)
        self.assertLessEqual(np.abs(sheet.sum(axis=1)).max(), 24)

    def test_neutral_form_factors_at_zero_q(self) -> None:
        expected = {"C": 6.0, "O": 8.0, "Hf": 72.0}
        for element, atomic_number in expected.items():
            self.assertAlmostEqual(float(form_factor(element, np.array([0.0]))[0]), atomic_number, delta=0.06)

    def test_scattering_matches_independent_tiny_direct_sum(self) -> None:
        lattice = np.array(
            [[4.0, 0.0, 0.0], [-2.0, 3.464101615, 0.0], [0.0, 0.0, 6.0]],
            dtype=float,
        )
        atoms = {
            "C": np.array([[0.35, 0.45, 0.30]], dtype=float),
            "O": np.array([[1.45, 1.15, 0.80]], dtype=float),
        }
        q = np.array([0.0, 0.37, 1.10], dtype=float)
        observed = scattering(lattice, atoms, radius=1, step=1e-4, q=q)
        expected = _direct_debye(lattice, atoms, radius=1, q=q)
        np.testing.assert_allclose(observed, expected, rtol=1e-4, atol=1e-5)
        self.assertAlmostEqual(float(observed[0]), float(expected[0]), places=9)

    def test_missing_heavy_atom_is_rejected(self) -> None:
        lines = CELL.read_text(encoding="utf-8").splitlines()
        lines = [line for line in lines if not line.startswith("Hf6 ")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.cif"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_cell(path)

    def test_nonunit_occupancy_is_rejected(self) -> None:
        lines = CELL.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if line.startswith("Hf1 "):
                fields = line.split()
                fields[-1] = "0.5"
                lines[i] = " ".join(fields)
                break
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "occupancy.cif"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_cell(path)


if __name__ == "__main__":
    unittest.main()
