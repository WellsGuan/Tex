import unittest
from unittest.mock import Mock

import numpy as np
from scipy.integrate import quad
from scipy.special import expit, ndtri

from algorithms import RegularizedKernelUpdate, enkf


class KernelTests(unittest.TestCase):
    def reference_cdf(self, h, y, bandwidth, points):
        lower = min(h.min(), y) - 40 * max(bandwidth, 1)
        upper = max(h.max(), y) + 40 * max(bandwidth, 1)

        def density(x):
            u = y - x
            if u > 700:
                return 0.0
            z = (x - h) / bandwidth
            prior = np.mean(expit(z) * expit(-z)) / bandwidth
            return prior * np.exp(u / 2 - np.exp(u) / 2) / np.sqrt(2 * np.pi)

        split = np.unique(np.r_[h, points])
        normalizer = quad(density, lower, upper, points=split, epsabs=1e-10, limit=400)[0]
        return np.array([
            quad(density, lower, x, points=split[(split > lower) & (split < x)], epsabs=1e-10, limit=400)[0] / normalizer
            for x in points
        ])

    def test_cdf_matches_independent_adaptive_quadrature(self):
        cases = [(np.array([0.0]), 0.0, 0.4),
                 (np.array([-3.0, 0.0, 2.0]), 1.0, 0.4),
                 (np.array([-12.0, -9.0, -8.0]), -10.0, 0.03)]
        for h, y, bandwidth in cases:
            update = RegularizedKernelUpdate(bandwidth=bandwidth)
            x, cdf = update._posterior_cdf(h, y)
            points = x[np.searchsorted(cdf, [.01, .1, .25, .5, .75, .9, .99])]
            exact = self.reference_cdf(h, y, bandwidth, points)
            np.testing.assert_allclose(np.interp(points, x, cdf), exact, atol=1.5e-3, rtol=0)
            self.assertTrue(np.all(np.diff(x) > 0))
            self.assertTrue(np.all(np.diff(cdf) >= 0))
            self.assertEqual(cdf[0], 0)
            self.assertEqual(cdf[-1], 1)

    def test_refined_grid_reduces_cdf_error(self):
        h, y, bandwidth = np.array([0.0]), 0.0, 0.4
        errors = []
        for size in (65, 129, 257):
            x, cdf = RegularizedKernelUpdate(bandwidth=bandwidth, grid_size=size)._posterior_cdf(h, y)
            points = x[np.searchsorted(cdf, [.1, .25, .5, .75, .9])]
            errors.append(np.max(np.abs(np.interp(points, x, cdf) - self.reference_cdf(h, y, bandwidth, points))))
        self.assertLess(errors[1], errors[0] / 2)
        self.assertLess(errors[2], errors[1] / 2)

    def test_quadratic_inverse_matches_independent_quadrature(self):
        cases = [(np.array([0.0]), 0.0, 0.4),
                 (np.array([-3.0, 0.0, 2.0]), 1.0, 0.4),
                 (np.array([-12.0, -9.0, -8.0]), -10.0, 0.03)]
        probabilities = np.array([.01, .1, .25, .5, .75, .9, .99])
        for h, y, bandwidth in cases:
            update = RegularizedKernelUpdate(bandwidth=bandwidth)
            x, cdf, left, right = update._posterior_representation(h, y)
            quantiles = update._inverse_cdf(x, cdf, left, right, probabilities)
            exact = self.reference_cdf(h, y, bandwidth, quantiles)
            np.testing.assert_allclose(exact, probabilities, atol=1.5e-5, rtol=0)
            self.assertTrue(np.all(np.diff(quantiles) > 0))

    def test_noise_transport_orientation_and_continuous_output(self):
        h = np.array([-3.0, 0.0, 2.0])
        v = np.array([.1, .5, .9])
        update = RegularizedKernelUpdate(mu_r=.3, bandwidth=.4)
        update.rng = Mock()
        update.rng.standard_normal.return_value = ndtri((1 + v) / 2)
        data = np.append(h, .3 + np.exp(.5))
        original = data.copy()
        actual = update(data)
        np.testing.assert_allclose(self.reference_cdf(h, 1, .4, actual), 1-v, atol=1.5e-3, rtol=0)
        self.assertTrue(np.all(np.diff(actual) < 0))
        self.assertFalse(np.isin(actual, h).any())
        np.testing.assert_array_equal(data, original)

    def test_duplicate_centers_preserve_multiplicity(self):
        update = RegularizedKernelUpdate(bandwidth=.4)
        h = np.array([-1.0, -1.0, 2.0])
        x, cdf = update._posterior_cdf(h, 0.0)
        points = x[np.searchsorted(cdf, [.1, .5, .9])]
        np.testing.assert_allclose(np.interp(points, x, cdf), self.reference_cdf(h, 0, .4, points), atol=1.5e-3, rtol=0)

    def test_far_observation_and_single_particle_can_move(self):
        update = RegularizedKernelUpdate(q=.85, seed=701)
        actual = update(np.array([-20.0, 1.0]))
        self.assertTrue(np.isfinite(actual).all())
        self.assertGreater(actual[0], -10)
        self.assertTrue(np.isfinite(update(np.array([-2.0, 0.0]))).all())

    def test_reproducibility_and_no_current_observation_leakage(self):
        parameter = np.array([.1, -2., .6, .2])
        R = np.array([.2, -.1, .3, 0., .05])
        update = RegularizedKernelUpdate(mu_r=.1, q=.2)
        a = enkf(parameter, R, 13, M=5, update_fn=update, seed=12)["samples"][:, :, 0]
        b = enkf(parameter, R, 13, M=5, update_fn=update, seed=12)["samples"][:, :, 0]
        np.testing.assert_array_equal(a, b)
        changed = R.copy()
        changed[2] = 10
        c = enkf(parameter, changed, 13, M=5, update_fn=update, seed=12)["samples"][:, :, 0]
        np.testing.assert_array_equal(a[:, :2], c[:, :2])
        self.assertFalse(np.allclose(a[:, 2], c[:, 2]))


if __name__ == "__main__":
    unittest.main()
