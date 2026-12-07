"""Deterministic tests for the cached torsion-population summaries."""
from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_final_populations as sp


def raw_angles(*angles: float) -> np.ndarray:
    """Make a three-arm raw cos^2 array with the same angle on each arm."""
    a = np.asarray(angles, dtype=float)
    return np.repeat(np.cos(np.deg2rad(a))[:, None] ** 2, 3, axis=1)


class FinalPopulationTests(unittest.TestCase):
    def test_density_correction_and_normalization(self) -> None:
        weights = sp.stable_weights(np.array([0.0, 0.0]), np.log(np.array([1.0, 3.0])))
        np.testing.assert_allclose(weights, [0.75, 0.25], rtol=0, atol=1e-15)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=15)

    def test_invalid_denominator_and_other_arm_validity(self) -> None:
        target = math.cos(math.radians(51.4)) ** 2
        raw = np.array([[target, target, target],
                        [target, 2.0, target],
                        [2.0, target, target]], dtype=float)
        masks = sp.event_masks(raw, *sp.BAND)
        weights = np.array([0.4, 0.3, 0.3])
        arm0 = sp.weighted_interval(weights, masks, "arm0_event")
        all3 = sp.weighted_interval(weights, masks, "all_three_event")
        self.assertAlmostEqual(arm0["lower_valid_event"], 0.7, places=15)
        self.assertAlmostEqual(arm0["invalid_mass"], 0.3, places=15)
        self.assertAlmostEqual(arm0["upper_with_invalid_mass"], 1.0, places=15)
        self.assertAlmostEqual(all3["lower_valid_event"], 0.4, places=15)
        self.assertAlmostEqual(all3["invalid_mass"], 0.6, places=15)
        self.assertAlmostEqual(all3["upper_with_invalid_mass"], 1.0, places=15)

    def test_one_arm_is_not_product_of_marginals(self) -> None:
        target = math.cos(math.radians(51.4)) ** 2
        outside = math.cos(math.radians(70.0)) ** 2
        raw = np.array([[target, target, target],
                        [target, outside, target],
                        [outside, target, target]], dtype=float)
        masks = sp.event_masks(raw, *sp.BAND)
        weights = np.array([0.5, 0.25, 0.25])
        arm0 = sp.weighted_interval(weights, masks, "arm0_event")
        all3 = sp.weighted_interval(weights, masks, "all_three_event")
        self.assertAlmostEqual(arm0["lower_valid_event"], 0.75, places=15)
        self.assertAlmostEqual(all3["lower_valid_event"], 0.5, places=15)
        self.assertNotAlmostEqual(all3["lower_valid_event"], 0.75 * 0.75, places=12)

    def test_eroded_and_dilated_one_and_two_degree_bands(self) -> None:
        masks = sp.event_masks(raw_angles(47.0, 49.0, 53.0, 55.0), *sp.BAND)
        weights = np.full(4, 0.25)
        self.assertAlmostEqual(sp.weighted_interval(weights, masks, "arm0_event")["lower_valid_event"], 1.0)
        for delta, expected_eroded in ((1.0, 0.75), (2.0, 0.5)):
            eroded = sp.event_masks(raw_angles(47.0, 49.0, 53.0, 55.0),
                                    sp.BAND[0] + delta, sp.BAND[1] - delta)
            dilated = sp.event_masks(raw_angles(47.0, 49.0, 53.0, 55.0),
                                     sp.BAND[0] - delta, sp.BAND[1] + delta)
            self.assertAlmostEqual(sp.weighted_interval(weights, eroded, "arm0_event")["lower_valid_event"], expected_eroded)
            self.assertAlmostEqual(sp.weighted_interval(weights, dilated, "arm0_event")["lower_valid_event"], 1.0)

    def test_histogram_includes_exact_90_and_closes(self) -> None:
        hist = sp.histogram(np.array([0.0, 90.0, np.nan]), np.array([0.2, 0.3, 0.5]), np.array([True, True, False]))
        self.assertAlmostEqual(hist[-1]["weighted_mass"], 0.3, places=15)
        valid_mass = sum(row["weighted_mass"] for row in hist)
        invalid_mass = 0.5
        self.assertAlmostEqual(valid_mass + invalid_mass, 1.0, places=15)

    def test_two_seed_aggregation(self) -> None:
        def row(value: float) -> dict:
            empty = {"lower_valid_event": value, "upper_with_invalid_mass": value, "invalid_mass": 0.0}
            sensitivity = {}
            for d in ("1", "2"):
                sensitivity[d] = {
                    "eroded_lower": empty, "dilated_upper": empty,
                    "eroded_all_three": empty, "dilated_all_three": empty,
                }
            return {"linker": "X", "seed": str(value), "n": 4,
                    "selected_energy_family": "within", "interval_arm0": empty,
                    "interval_all_three": empty, "sensitivity": sensitivity}
        result = sp.aggregate([row(0.2), row(0.4)])
        self.assertAlmostEqual(result["X"]["arm0_lower_mean"], 0.3, places=15)
        self.assertEqual(result["X"]["arm0_lower_seed_range"], [0.2, 0.4])

    def test_cached_evaluation_cross_checks_and_prefixes(self) -> None:
        index_path = Path(sp.INDEX)
        index = json.loads(index_path.read_text(encoding="utf-8"))
        for linker, entry in index["linkers"].items():
            record, _, _ = sp.summarize_one(linker, entry, entry["NPZs"][0])
            self.assertEqual(record["saved_evaluation_check"]["status"], "match")
            self.assertTrue(record["all_denominator_points_retained"])
            prefixes = sp._convergence_rows(linker, entry, entry["NPZs"][0])
            self.assertEqual(prefixes[0]["power"], 10)
            self.assertEqual(prefixes[-1]["n"], record["n"])
            for prefix in prefixes:
                self.assertAlmostEqual(prefix["normalization"], 1.0, places=14)


if __name__ == "__main__":
    unittest.main(verbosity=2)
