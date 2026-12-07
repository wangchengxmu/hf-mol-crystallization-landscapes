import unittest

import numpy as np

from target_band import integrate


class BandTests(unittest.TestCase):
    def test_other_arms_do_not_define_event(self):
        t = np.cos(np.deg2rad(51.4)) ** 2
        lo, hi, ess = integrate([0., 0.], [[t, 1, 1], [1, t, t]], None)
        self.assertEqual((lo, hi, ess), (.5, .5, 2.))

    def test_invalid_weight_remains_in_denominator(self):
        t = np.cos(np.deg2rad(51.4)) ** 2
        lo, hi, _ = integrate([0, 0], [[t, 0, 0], [1.2, 0, 0]], np.log([3., 1.]))
        self.assertAlmostEqual(lo, .25)
        self.assertAlmostEqual(hi, 1.)

    def test_shape_and_nonfinite_energy(self):
        with self.assertRaises(ValueError):
            integrate([np.nan], [[0, 0, 0]], None)
        with self.assertRaises(ValueError):
            integrate([0, 1], [[0, 0]], None)
