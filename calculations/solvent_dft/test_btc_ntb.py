"""Sampling checks independent of the large numerical supplement."""
import unittest

import numpy as np
from scipy.stats import qmc

import regenerate_btc_ntb as sample


class SamplingTests(unittest.TestCase):
    def test_btc_uniform_full_period(self):
        seed = 123
        arr = sample.draw("BTC", seed, 6)
        self.assertEqual(set(arr), {"q"})
        np.testing.assert_array_equal(arr["q"][..., 0],
                                      qmc.Sobol(3, scramble=True, seed=seed).random_base2(6)*360-180)

    def test_ntb_draws_raw_torsions_with_degree_density(self):
        mass = np.array([[.3, .7], [.6, .4]])
        arr = sample.draw("NTB", 3, 8, mass)
        q = arr["q"]
        self.assertTrue(np.all((q >= -180.) & (q < 180.)))
        density = np.where(q < 0, mass[:, 0], mass[:, 1]) / 180.
        np.testing.assert_allclose(np.log(density).sum(axis=(1, 2)), arr["log_density"])
        np.testing.assert_allclose(np.mean(q < 0, axis=(0, 1)), mass[:, 0], atol=1/256)
        prefix = sample.draw("NTB", 3, 4, mass)
        for name in arr:
            np.testing.assert_array_equal(arr[name][:16], prefix[name])

    def test_half_turns_are_paired_and_ntb_only(self):
        x = np.array([[[10., -1.], [155., 70.], [2., 5.]]])
        y = -np.roll(x, 1, axis=1)
        y[:, 2] += 180.
        self.assertAlmostEqual(sample.nearest_training(x, y)[0], 0.)
        y[:, 2, 1] -= 180.
        self.assertGreater(sample.nearest_training(x, y)[0], 1.)
        self.assertGreater(sample.nearest_training(x[:, :, :1], y[:, :, :1])[0], 1.)

    def test_no_product_of_marginals_or_incorrect_selection(self):
        c = np.cos(np.deg2rad(51.4))**2
        a = {"raw_orientation": np.array([[c, c, c], [c, 0., c], [0., 0., 0.]]),
             "raw_primary": np.ones((3, 3)), "log_density": np.log([1., 2., 2.]),
             "energy_coupled": np.zeros(3)}
        fractions = sample.fractions("NTB", a)
        self.assertAlmostEqual(fractions["arm0"], .75)
        self.assertAlmostEqual(fractions["all_three"], .5)
        a["raw_orientation"][1, 0] = -1e-6
        with self.assertRaises(ValueError):
            sample.fractions("NTB", a)

    def test_verify_rejects_drift_and_nonfinite_data(self):
        a = {"q": np.ones((3, 3, 1)), "energy_within": np.zeros(3), "raw_primary": np.ones((3, 3))}
        for val in (np.nan, 1e-4):
            with self.assertRaises(ValueError):
                sample.verify("BTC", dict(a, energy_within=np.full(3, val)), a)


if __name__ == "__main__":
    unittest.main()
