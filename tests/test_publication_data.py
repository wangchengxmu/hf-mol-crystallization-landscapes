from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hf_mol.data import load_formulations, validate_publication_data
from hf_mol.bbc import validate_bbc_field
from hf_mol.landscapes import (
    direct_transform,
    formulation_groups,
    full_composition_transform,
    labels_from_formulations,
    optimized_descriptor_gate,
    repeated_grouped_validation,
)
from hf_mol.preassociation import calculated_site_occupancy, fit_dai_exchange


class PublicationDataTests(unittest.TestCase):
    def test_publication_counts(self) -> None:
        report = validate_publication_data()
        self.assertEqual(report["ntb_rows"], 148)
        self.assertEqual(report["ntb_positive"], 117)
        self.assertEqual(report["ntb_formulation_groups"], 142)
        self.assertEqual(report["btb_rows"], 148)
        self.assertEqual(report["btb_positive"], 71)
        self.assertEqual(report["btb_formulation_groups"], 120)
        self.assertEqual(report["bbc_rows"], 134)
        self.assertEqual(report["bbc_target_lattice_present"], 27)
        self.assertEqual(report["structural_pxrd_rows"], 3401)
        self.assertEqual(report["reflection_rows"], 13)

    def test_verified_btb_118_formulation(self) -> None:
        btb = load_formulations("btb").set_index("sample_id")
        observed = btb.loc[
            "BTB-118",
            [
                "water_fraction",
                "hf_fraction",
                "linker_fraction",
                "formic_acid_fraction",
                "tea_fraction",
            ],
        ].to_numpy(float)
        expected = np.array(
            [0.066666666, 0.1, 0.188888889, 0.366666667, 0.277777778]
        )
        self.assertTrue(np.allclose(observed, expected, atol=2e-9))

    def test_bbc_blocks_and_target_phase_counts(self) -> None:
        bbc = load_formulations("bbc")
        block_sizes = bbc.groupby("acquisition_block", sort=False).size().to_dict()
        self.assertEqual(
            block_sizes,
            {
                "initial": 92,
                "block_1": 12,
                "block_2": 10,
                "block_3": 10,
                "block_4": 10,
            },
        )
        target_phase = (
            bbc.assign(is_target=bbc["pxrd_class"].eq("target_phase"))
            .groupby("acquisition_block", sort=False)["is_target"]
            .sum()
            .astype(int)
            .to_dict()
        )
        self.assertEqual(
            target_phase,
            {
                "initial": 0,
                "block_1": 0,
                "block_2": 3,
                "block_3": 2,
                "block_4": 4,
            },
        )

    def test_dai_exchange_fit_and_recipe_occupancy(self) -> None:
        nmr = np.genfromtxt(
            ROOT / "data" / "processed" / "linker_exchange_nmr.csv",
            delimiter=",",
            names=True,
            dtype=None,
            encoding="utf-8",
        )
        expected = {
            "NTB": (14.8902, 0.22355),
            "BTB": (23.8377, 0.23830),
        }
        for linker, (expected_k, expected_accessible) in expected.items():
            subset = nmr[nmr["linker"] == linker]
            fit = fit_dai_exchange(
                subset["solution_linker_to_formic_acid_ratio"],
                subset["recovered_solid_linker_to_formic_acid_ratio"],
            )
            self.assertAlmostEqual(
                fit.molecular_exchange_coefficient,
                expected_k,
                places=3,
            )
            self.assertAlmostEqual(
                fit.accessible_fraction,
                expected_accessible,
                places=4,
            )
            formulations = load_formulations(linker)
            occupancy = calculated_site_occupancy(
                formulations["hf_mM"],
                formulations["linker_mM"],
                formulations["formic_acid_M"],
                fit.molecular_exchange_coefficient,
            )
            self.assertTrue(np.all(np.isfinite(occupancy)))
            self.assertTrue(np.all((occupancy >= 0) & (occupancy <= 1)))
            gate = optimized_descriptor_gate(
                labels_from_formulations(formulations),
                occupancy,
                formulation_groups(formulations),
            )
            expected_gate = {
                "NTB": (0.0062021272, 0.6744468132),
                "BTB": (0.0052805301, 0.8190440178),
            }[linker]
            self.assertAlmostEqual(gate["threshold"], expected_gate[0], places=8)
            self.assertAlmostEqual(gate["roc_auc"], expected_gate[1], places=8)

    def test_locked_landscape_validation(self) -> None:
        expected = {
            "NTB": {
                "direct": (0.7528118797, 0.7528118797),
                "full": (0.7469308241, 0.7653091230),
            },
            "BTB": {
                "direct": (0.7491974318, 0.8009630819),
                "full": (0.8080935918, 0.8692894184),
            },
        }
        for system in ("NTB", "BTB"):
            frame = load_formulations(system)
            direct = repeated_grouped_validation(
                frame,
                system,
                direct_transform(system),
            )
            full = repeated_grouped_validation(
                frame,
                system,
                full_composition_transform,
            )
            for observed, key in ((direct, "direct"), (full, "full")):
                expected_ba, expected_auc = expected[system][key]
                self.assertAlmostEqual(
                    observed.balanced_accuracy,
                    expected_ba,
                    places=8,
                )
                self.assertAlmostEqual(observed.roc_auc, expected_auc, places=8)

    def test_locked_bbc_field_validation(self) -> None:
        result = validate_bbc_field(load_formulations("BBC"))
        self.assertAlmostEqual(
            result.balanced_accuracy_mean,
            0.9489812921632143,
            places=10,
        )
        self.assertAlmostEqual(
            result.roc_auc_mean,
            0.9571100858206123,
            places=10,
        )
        self.assertEqual(result.scored_folds, 25)


if __name__ == "__main__":
    unittest.main()
