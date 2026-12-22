from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hf_mol.data import boolean_values, load_formulations, validate_publication_data
from hf_mol.exchange import fit_dai_site_exchange


class PublicationDataTests(unittest.TestCase):
    def test_publication_counts_and_endpoints(self) -> None:
        report = validate_publication_data()
        self.assertEqual(report["btc_rows"], 201)
        self.assertEqual(report["btc_target_assigned"], 0)
        self.assertEqual(report["ntb_rows"], 148)
        self.assertEqual(report["ntb_positive"], 117)
        self.assertEqual(report["ntb_formulation_groups"], 142)
        self.assertEqual(report["btb_rows"], 148)
        self.assertEqual(report["btb_positive"], 71)
        self.assertEqual(report["btb_formulation_groups"], 120)
        self.assertEqual(report["bbc_rows"], 134)
        self.assertEqual(report["bbc_target_lattice_present"], 27)
        self.assertEqual(report["nmr_rows"], 21)
        self.assertEqual(report["bbc_primary_exchange_rows"], 4)
        self.assertAlmostEqual(
            report["bbc_target_angle_penalty_kcal_mol"],
            1.7063464731836933,
            places=12,
        )

    def test_campaign_endpoints_are_explicit(self) -> None:
        for system in ("NTB", "BTB"):
            frame = load_formulations(system)
            self.assertEqual(
                set(frame["analysis_endpoint"]),
                {"mol_product_detected_by_pxrd"},
            )
        bbc = load_formulations("BBC")
        self.assertEqual(set(bbc["analysis_endpoint"]), {"target_lattice_present"})
        self.assertTrue(
            np.array_equal(
                boolean_values(bbc["analysis_positive"]),
                boolean_values(bbc["target_lattice_present"]),
            )
        )

    def test_btb_curated_recipe_crosscheck(self) -> None:
        btb = load_formulations("BTB").set_index("sample_id")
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
        bbc = load_formulations("BBC")
        self.assertEqual(
            bbc.groupby("acquisition_block", sort=False).size().to_dict(),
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
            {"initial": 0, "block_1": 0, "block_2": 3, "block_3": 2, "block_4": 4},
        )

    def test_site_equivalent_dai_exchange_fit(self) -> None:
        data = pd.read_csv(
            ROOT / "data" / "processed" / "linker_exchange_site_equivalent.csv"
        )
        expected = {
            "NTB": (0.4634979064, 7.1592157542),
            "BTB": (0.4842386222, 11.6428704245),
            "BTC": (0.7164522360, 8.7341486466),
            "BBC_low": (0.6209745623, 1.4627598731),
            "BBC_all": (0.4801764327, 3.2873440085),
        }
        for fit_key, (expected_f, expected_k) in expected.items():
            linker = fit_key.split("_")[0]
            subset = data.loc[data["linker"].eq(linker)]
            if fit_key == "BBC_low":
                subset = subset.loc[
                    subset["primary_fit"].astype(str).str.lower().eq("true")
                ]
            fit = fit_dai_site_exchange(
                subset["x_carboxylate_over_formic_acid"],
                subset["R_carboxylate_over_formate"],
            )
            self.assertAlmostEqual(
                fit.accessible_fraction,
                expected_f,
                # Fit termination varies by a few parts in 1e9 across supported builds.
                delta=5.0e-9,
            )
            self.assertAlmostEqual(
                fit.site_exchange_coefficient,
                expected_k,
                delta=2.0e-5,
            )


if __name__ == "__main__":
    unittest.main()
