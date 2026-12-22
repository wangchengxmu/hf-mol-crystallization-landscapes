"""Independent checks on reaction identities, mass balances and DMF sensitivity."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import trial_analysis as trial
import trial_analysis_dmf as dmf


class TrialAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = trial.trials()
        scenario = next(s for s in trial.SCENARIOS if s["name"] == "full_sbu_sink")
        cls.reference = trial.coordinates(cls.data, trial.primary_constants(), scenario)
        cls.rows = cls.reference.set_index("sample_id")

    def test_no_outcome_or_condition_migration(self):
        self.assertEqual(len(self.reference), 631)
        for system in (*trial.SYSTEMS, "BTC"):
            original = trial.load_formulations(system).set_index("sample_id")
            cols = ["analysis_positive", "reaction_time_min", "hf_mM", "linker_mM",
                    "formic_acid_M", "water_mM", "tea_mM"]
            pd.testing.assert_frame_equal(self.rows.loc[original.index, cols], original[cols])
        pair = self.rows.loc[["BBC-016", "BBC-040"]]
        self.assertEqual(pair.formulation_group_id.tolist(), ["G041", "G041"])
        self.assertEqual(pair.analysis_positive.tolist(), [False, True])
        self.assertEqual(pair.reaction_time_min.tolist(), [18, 21])
        np.testing.assert_allclose(pair.linker_mM, [1.67053683, 2.505805245])
        np.testing.assert_allclose(pair.chi_L, [2.78364658, 2.60755598], atol=1e-6)

    def test_balance_and_empty_pool(self):
        row = self.rows.loc["NTB-029"]
        self.assertTrue(row.analysis_positive)
        self.assertTrue(row.formate_supply_limited)
        self.assertAlmostEqual(row.formate_deficit_M, 0.00922111855, places=10)
        self.assertTrue(row[["chi_L", "chi_SBU", "chi_loop"]].isna().all())
        valid = self.rows.loc[~self.rows.formate_supply_limited]
        self.assertEqual(len(valid), 630)
        np.testing.assert_allclose(valid.free_hcooh_M + valid.free_formate_M,
                                   valid.formic_acid_M - 12 * valid.hf_mM / 6000)
        np.testing.assert_allclose(valid.free_LCOOH_site_M + valid.free_LCOO_site_M,
                                   3 * valid.linker_mM / 1000)
        np.testing.assert_allclose(valid.free_TEA_M + valid.TEAH_M, valid.tea_mM / 1000)
        h = 10.0 ** (-valid.apparent_pH_aqueous_reference)
        np.testing.assert_allclose(h + valid.TEAH_M,
                                   valid.free_formate_M + valid.free_LCOO_site_M + 1e-14 / h)

    def test_medians_and_acid_windows(self):
        med, acid = trial.summaries(self.reference)
        med = med.set_index(["system", "analysis_positive"])
        acid = acid.set_index("system")
        # Independent ideal charge balance and log-parameter uptake fits.
        for key, expected in {
            ("NTB", True): (116, 1.656283, 2.654264, -0.464922),
            ("NTB", False): (31, 2.221395, 3.190117, -0.165305),
            ("BTB", True): (71, 1.801641, 2.670404, -0.400692),
            ("BTB", False): (77, 2.092098, 2.747357, -0.376511),
            ("BBC", True): (27, 2.566741, 3.400697, 0.440403),
            ("BBC", False): (107, 2.805850, 3.556468, 0.446874),
        }.items():
            np.testing.assert_allclose(med.loc[key], expected, rtol=0, atol=1e-6)
        self.assertEqual(len(med), 6)
        for key, expected in {
            "NTB": (117, 0.8016371476, 9.7166659598),
            "BTB": (71, 1.9995012206, 9.7166666658),
            "BBC": (27, 2.174, 4.8435273029),
        }.items():
            np.testing.assert_allclose(acid.loc[key, ["n", "q05_M", "q95_M"]],
                                       expected, rtol=0, atol=1e-9)

    def test_conversion_bounds_and_group_integrity(self):
        data = dmf.inputs(self.data)
        ntb = data.loc[data.system.eq("NTB")]
        table = dmf.converted(ntb, 0.001)
        np.testing.assert_allclose(table.effective_total_formate_M - ntb.formic_acid_M,
                                   table.effective_base_total_M - ntb.tea_mM / 1000)
        self.assertAlmostEqual(table.demand_over_formate.max(), 1.570553555, places=8)
        self.assertAlmostEqual(table.conversion_percent_to_supply_sites.max(),
                               0.162105575, places=8)
        splits = dmf.split_table(ntb, range(30))
        grouped = splits.groupby("formulation_key")
        np.testing.assert_allclose(grouped.formulation_weight.sum(), 1.)
        self.assertTrue((grouped.nunique().filter(like="seed_") == 1).all().all())
        self.assertTrue((splits.filter(like="seed_").nunique() == 5).all())

    def test_ntb_grouped_proxy_auc(self):
        data = dmf.inputs(self.data)
        ntb = data.loc[data.system.eq("NTB")]
        seeds = range(30)
        folds = dmf.split_table(ntb, seeds)
        x = dmf.proxy_models(ntb)["baseline_linker_plus_added_acid_per_hf"]
        values = dmf.repeated_auc(ntb, x, folds, seeds)
        # Mid-rank sensitivity of near-tied predictions across numerical libraries.
        self.assertAlmostEqual(np.median(values), 0.73149305, delta=2e-4)


if __name__ == "__main__":
    unittest.main()
