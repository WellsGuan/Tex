import unittest
from unittest.mock import Mock

import numpy as np
from scipy.special import ndtri

from algorithms import OptimalAffineUpdate, ResamplingUpdate, enkf


class ResamplingTests(unittest.TestCase):
    def test_noise_quantiles_select_reverse_ordered_particles(self):
        update = ResamplingUpdate(mu_r=0.3)
        update.rng = Mock()
        update.rng.standard_normal.return_value = ndtri((1 + np.array([0.1, 0.4, 0.8])) / 2)
        data = np.append(np.log([4.0, 1.0, 9.0]), 1.3)
        original = data.copy()
        np.testing.assert_array_equal(update(data), np.log([9.0, 4.0, 1.0]))
        np.testing.assert_array_equal(data, original)

    def test_duplicate_particle_frequencies_follow_bayes_weights(self):
        support = np.array([-2.0, 0.0, 1.0])
        h = np.tile(support, 20000)
        mu_r, observed = 0.1, 0.3
        update = ResamplingUpdate(mu_r=mu_r, seed=701)
        actual = update(np.append(h, observed))
        likelihood = np.exp(-support / 2 - (observed - mu_r)**2 * np.exp(-support) / 2)
        expected = likelihood / likelihood.sum()
        frequencies = np.array([(actual == value).mean() for value in support])
        np.testing.assert_allclose(frequencies, expected, atol=0.01, rtol=0)
        self.assertTrue(np.isin(actual, support).all())

    def test_tiny_likelihoods_and_zero_centered_return_are_supported(self):
        update = ResamplingUpdate(mu_r=0.3, seed=701)
        np.testing.assert_array_equal(update(np.array([-102.0, -100.0, -101.0, 0.5])), [-100.0] * 3)
        result = update(np.array([-3.0, -1.0, 0.0, 0.3]))
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue(np.isin(result, [-3, -1, 0]).all())

    def test_endpoint_rounding_stays_inside_particle_support(self):
        update = ResamplingUpdate()
        update.rng = Mock()
        update.rng.standard_normal.return_value = np.array([0.0, 10.0])
        result = update(np.array([-2.0, 1.0, 0.5]))
        np.testing.assert_array_equal(result, [1.0, -2.0])

    def test_reused_update_is_reproducible_and_causal(self):
        parameter = np.array([0.1, -2.0, 0.6, 0.2])
        R = np.array([0.2, -0.1, 0.3, 0.0, 0.05])
        update = ResamplingUpdate(mu_r=parameter[0])
        a = enkf(parameter, R, 13, M=32, update_fn=update, seed=12)["samples"][:, :, 0]
        b = enkf(parameter, R, 13, M=32, update_fn=update, seed=12)["samples"][:, :, 0]
        np.testing.assert_array_equal(a, b)
        changed = R.copy()
        changed[2] = 10
        c = enkf(parameter, changed, 13, M=32, update_fn=update, seed=12)["samples"][:, :, 0]
        np.testing.assert_array_equal(a[:, :2], c[:, :2])
        self.assertFalse(np.allclose(a[:, 2], c[:, 2]))

    def test_single_particle_agrees_with_affine_degeneracy(self):
        parameter = np.array([0.1, -2.0, 0.6, 0.2])
        R = np.array([0.2, -0.1, 0.3])
        a = enkf(parameter, R, 7, M=1, update_fn=ResamplingUpdate(mu_r=0.1), seed=42)["samples"][:, :, 0]
        b = enkf(parameter, R, 7, M=1, update_fn=OptimalAffineUpdate(mu_r=0.1), seed=42)["samples"][:, :, 0]
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
