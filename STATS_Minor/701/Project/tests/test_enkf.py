import unittest

import numpy as np

from algorithms import enkf, identity_update, squared_return_update
from utilities import SVParameters


class EnKFInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.params = SVParameters()

    def test_default_identity_ignores_observations(self):
        a = enkf([0.01, 0.02, 0.03], self.params, 8, rng=42, store_particles=True)
        b = enkf([-1, 7, 9], self.params, 8, rng=42, store_particles=True)
        np.testing.assert_array_equal(a["particle_history"], b["particle_history"])
        self.assertIsNone(enkf([0.01], self.params, 8, rng=42)["particle_history"])

    def test_named_and_callable_updates_agree(self):
        a = enkf([0.01, 0.02], self.params, 8, update_fn=identity_update, rng=3)
        b = enkf([0.01, 0.02], self.params, 8, update_fn="identity_update", rng=3)
        np.testing.assert_array_equal(a["particles"], b["particles"])

    def test_callback_receives_each_observation_and_its_parameters(self):
        received = []

        def update(forecast_particles, observed_return, *, params, rng, offset):
            received.append(observed_return)
            self.assertIs(params, self.params)
            self.assertIsInstance(rng, np.random.Generator)
            return np.full_like(forecast_particles, observed_return + offset)

        result = enkf(
            [1, 2, 3],
            self.params,
            8,
            update_fn=update,
            update_kwargs={"offset": 10},
            initial_particles=np.zeros(8),
            rng=5,
            store_particles=True,
        )
        self.assertEqual(received, [1, 2, 3])
        np.testing.assert_array_equal(result["mean"], [11, 12, 13])
        np.testing.assert_array_equal(result["particles"], np.full(8, 13))
        self.assertEqual(result["particle_history"].shape, (3, 8))

    def test_prediction_runs_once_between_updates(self):
        def update(forecast_particles, observed_return, *, params, rng):
            return np.zeros_like(forecast_particles)

        deterministic_drift = SVParameters(mu_h=2, phi=0.5, q=0.2)
        captured = []

        def capture(forecast_particles, observed_return, *, params, rng):
            captured.append(forecast_particles.copy())
            return update(forecast_particles, observed_return, params=params, rng=rng)

        enkf([0, 0], deterministic_drift, 8, update_fn=capture, initial_particles=np.zeros(8), rng=23)
        expected_rng = np.random.default_rng(23)
        np.testing.assert_array_equal(captured[0], 1 + 0.2 * expected_rng.normal(size=8))
        np.testing.assert_array_equal(captured[1], 1 + 0.2 * expected_rng.normal(size=8))

    def test_invalid_callback_output_is_rejected(self):
        def update(forecast_particles, observed_return, *, params, rng):
            return forecast_particles[:-1]

        with self.assertRaisesRegex(ValueError, "update_fn must return"):
            enkf([0.01], self.params, 8, update_fn=update, rng=1)

    def test_unfinished_algorithm_is_not_silently_identity(self):
        with self.assertRaises(NotImplementedError):
            enkf([0.01], self.params, 8, update_fn=squared_return_update, rng=1)


if __name__ == "__main__":
    unittest.main()
