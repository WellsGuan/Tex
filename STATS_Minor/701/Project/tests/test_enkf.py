import unittest
from unittest.mock import Mock

import numpy as np

from algorithms import EnsembleUpdate, OptimalAffineUpdate, enkf, generalized_inverse_update
from utilities import crps_score, forecast_result


class EnKFTests(unittest.TestCase):
    def setUp(self):
        self.parameter = np.array([0.0, -2.0, 0.6, 0.2])
        self.R = np.array([0.1, -0.2, 0.3, -0.1, 0.05])

    def test_prediction_shape_seed_and_score(self):
        original = self.R.copy()
        a = enkf(self.parameter, self.R, 19, M=8, seed=701)["samples"][:, :, 0]
        b = enkf(self.parameter, self.R, 19, M=8, seed=701)["samples"][:, :, 0]
        self.assertEqual(a.shape, (19, self.R.size))
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(self.R, original)
        self.assertTrue(np.isfinite(crps_score(forecast_result(a[:, :, None], np.arange(self.R.size)), self.R)))

    def test_default_update_is_affine_and_uses_parameter_return_mean(self):
        parameter = self.parameter.copy()
        parameter[0] = 0.3
        a = enkf(parameter, self.R, 7, M=16, seed=42)["samples"]
        b = enkf(parameter, self.R, 7, M=16,
                 update_fn=OptimalAffineUpdate(mu_r=parameter[0]), seed=42)["samples"]
        c = enkf(parameter, self.R + 1, 7, M=16, seed=42)["samples"]
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.allclose(a, c))

    def test_single_state_particle_still_generates_k_return_samples(self):
        a = enkf(self.parameter, self.R, 7, M=1, seed=42)["samples"][:, :, 0]
        b = enkf(self.parameter, self.R + 100, 7, M=1, seed=42)["samples"][:, :, 0]
        self.assertEqual(a.shape, (7, self.R.size))
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue(np.all(np.ptp(a, axis=0) > 0))
        np.testing.assert_array_equal(a, b)

    def test_observation_affects_next_prediction_only_after_update(self):
        def update(data):
            return np.full(data.size - 1, data[-1])

        changed = self.R.copy()
        changed[2] += 1
        a = enkf(self.parameter, self.R, 11, M=8, update_fn=update, seed=12)["samples"][:, :, 0]
        b = enkf(self.parameter, changed, 11, M=8, update_fn=update, seed=12)["samples"][:, :, 0]
        np.testing.assert_array_equal(a[:, :2], b[:, :2])
        np.testing.assert_allclose(b[:, 2], np.exp(self.parameter[2] / 2) * a[:, 2])
        np.testing.assert_array_equal(a[:, 3:], b[:, 3:])

    def test_update_receives_all_particles_and_current_observation(self):
        class RecordingUpdate(EnsembleUpdate):
            def __init__(self):
                self.inputs = []

            def _update(self, data):
                self.inputs.append(data.copy())
                return data[:-1]

        update = RecordingUpdate()
        enkf(self.parameter, self.R, 3, M=9, update_fn=update, seed=2)
        self.assertEqual(len(update.inputs), self.R.size)
        self.assertTrue(all(data.shape == (10,) for data in update.inputs))
        np.testing.assert_array_equal([data[-1] for data in update.inputs], self.R)

    def test_invalid_update_result_is_rejected(self):
        for update in [lambda data: data, lambda data: np.full(data.size - 1, np.nan)]:
            with self.assertRaisesRegex(ValueError, "update_fn must return"):
                enkf(self.parameter, self.R, 4, M=8, update_fn=update, seed=1)

    def test_unfinished_update_does_not_fall_back_to_default(self):
        with self.assertRaises(NotImplementedError):
            enkf(self.parameter, self.R, 4, M=8, update_fn=generalized_inverse_update, seed=1)

    def test_log_affine_correction_with_known_noise(self):
        H = np.array([-1.0, -1.0, 1.0, 1.0])
        eta = np.array([-1.0, 1.0, -1.0, 1.0])
        update = OptimalAffineUpdate(mu_r=0.3)
        update.rng = Mock()
        update.rng.standard_normal.return_value = np.exp(eta / 2)
        data = np.append(H, 0.3 + np.e)
        original = data.copy()
        np.testing.assert_allclose(update(data), H / 2 + 1 - eta / 2)
        np.testing.assert_array_equal(data, original)

    def test_gaussian_replacement_uses_matched_noise_moments(self):
        H = np.array([-1.0, -1.0, 1.0, 1.0])
        Z = np.array([-1.0, 1.0, -1.0, 1.0])
        update = OptimalAffineUpdate(observation="log_squared_gaussian")
        update.rng = Mock()
        update.rng.standard_normal.return_value = Z
        a = -np.euler_gamma - np.log(2)
        b = np.pi / np.sqrt(2)
        expected = H + (2 - H - a - b * Z) / (1 + b**2)
        np.testing.assert_allclose(update(np.append(H, np.e)), expected)

    def test_squared_return_correction(self):
        H = np.log([1.0, 1.0, 3.0, 3.0])
        update = OptimalAffineUpdate(mu_r=0.5, observation="squared")
        update.rng = Mock()
        update.rng.standard_normal.return_value = np.sqrt([1.0, 3.0, 1.0, 3.0])
        expected = H + np.log(3) / 9 * (4 - np.array([1, 3, 3, 9]))
        np.testing.assert_allclose(update(np.append(H, 2.5)), expected)

    def test_affine_is_reproducible_and_causal(self):
        update = OptimalAffineUpdate(mu_r=self.parameter[0])
        a = enkf(self.parameter, self.R, 13, M=32, update_fn=update, seed=12)["samples"][:, :, 0]
        b = enkf(self.parameter, self.R, 13, M=32, update_fn=update, seed=12)["samples"][:, :, 0]
        np.testing.assert_array_equal(a, b)
        changed = self.R.copy()
        changed[2] = 10
        c = enkf(self.parameter, changed, 13, M=32, update_fn=update, seed=12)["samples"][:, :, 0]
        np.testing.assert_array_equal(a[:, :2], c[:, :2])
        self.assertFalse(np.allclose(a[:, 2], c[:, 2]))

    def test_affine_single_particle_and_zero_return_are_finite(self):
        update = OptimalAffineUpdate(mu_r=self.parameter[0])
        a = enkf(self.parameter, self.R, 7, M=1, update_fn=update, seed=42)["samples"][:, :, 0]
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue(np.isfinite(update(np.array([-3.0, -2.0, -1.0, 0.0]))).all())
        np.testing.assert_array_equal(update(np.array([-2.0, -2.0, 0.0])), [-2, -2])


if __name__ == "__main__":
    unittest.main()
