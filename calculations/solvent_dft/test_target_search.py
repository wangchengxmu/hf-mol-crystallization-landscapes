"""Small tests that run without downloading the geometry data."""
import unittest

import numpy as np

from reference.analysis.search_final_target import TARGET_COS2, evaluate_saved, optimize
from target_search import _basis, _embed, _rbf


class Quadratic:
    """The target fixes one coordinate; the other two must relax to zero."""
    dim = 1
    em = {"y": [0.0]}

    @staticmethod
    def energy(q):
        return (q ** 2).sum((1, 2)) / 100

    @staticmethod
    def raw_cos2(q):
        return TARGET_COS2 + (q[..., 0] - 5) / 360


class SearchTests(unittest.TestCase):
    def test_target_and_reference_are_separate(self):
        initial = np.array([[[1.], [4.], [-2.]]])
        result = optimize(Quadratic(), initial)
        self.assertAlmostEqual(result["best_target_cost_relative_to_fitted_minimum"], 0.25, places=7)
        self.assertEqual(result["search"]["n_optimizer_calls"], 3)
        self.assertAlmostEqual(evaluate_saved(Quadratic(), result), 0.25, places=7)
        result["search"]["records"][0]["raw_cos2"][1] += 0.01
        with self.assertRaises(ValueError):
            evaluate_saved(Quadratic(), result)

    def test_tensor_order_and_harmonics(self):
        rad = np.deg2rad([11, -37, 79])
        terms = [[1, np.cos(a), np.sin(a), np.cos(2*a), np.sin(2*a)] for a in rad]
        expected = np.kron(terms[0], np.kron(terms[1], terms[2]))
        np.testing.assert_allclose(_basis(np.array([[11, -37, 79]]))[0], expected)

    def test_energy_and_geometry_use_different_scales(self):
        x = np.array([[13, -76], [-23, 211]])
        delta = np.sin(np.pi * (x[:, None] - x[None]) / 360) ** 2
        sc = 0.65
        for divisor, factor in ((2, 2), (4, 1)):
            k = _rbf(_embed(x), _embed(x + 360), divisor * sc**2)
            np.testing.assert_allclose(k, np.exp(-factor * delta.sum(-1) / sc**2))


if __name__ == "__main__":
    unittest.main()
