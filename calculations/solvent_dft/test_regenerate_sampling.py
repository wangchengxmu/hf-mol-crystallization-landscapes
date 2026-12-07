"""Small tests of the validation rules, independent of the large supplement."""
import io
import unittest
import numpy as np
import regenerate_sampling as sampling


class RegenerationTests(unittest.TestCase):
    def test_invalid_angle_keeps_denominator_mass(self):
        c = np.cos(np.deg2rad(51.4))**2
        raw = np.array([[c,c,c],[1.01,c,c],[0.95,c,c]])
        s = sampling.summarize(np.zeros(3),raw,np.zeros(3))
        self.assertAlmostEqual(s["lower"],1/3)
        self.assertAlmostEqual(s["upper"],2/3)
        self.assertAlmostEqual(s["unresolved_mass"],1/3)

    def test_proposal_density_enters_once(self):
        w = sampling.weights(np.zeros(2),np.log([1.,4.]))
        np.testing.assert_allclose(w,[.8,.2])

    def test_distance_respects_symmetry_and_periodicity(self):
        q = np.array([[[5.,6.],[3.,10.],[-7.,16.]]])
        np.testing.assert_allclose(sampling.nearest(q,np.roll(-q+360.,1,axis=1)),[0.])
        other = q.copy()
        other[:,0] += 10.
        self.assertGreater(sampling.nearest(other,q)[0],0.)

    def test_comparison_rejects_nonnumeric_or_different_predictions(self):
        predicted = {k:np.ones(2) for k in sampling.ARRAY_ATOL}
        ref = io.BytesIO()
        np.savez(ref,**predicted)
        ref.seek(0)
        with np.load(ref,allow_pickle=False) as target:
            self.assertEqual(sampling.check_arrays(predicted,target)["q"]["max_abs_difference"],0.)
            for value in (np.nan, 2.):
                with self.assertRaises(ValueError):
                    sampling.check_arrays(dict(predicted,raw_primary=np.full(2,value)),target)


if __name__ == "__main__":
    unittest.main()
