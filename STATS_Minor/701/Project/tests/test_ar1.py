import unittest

import numpy as np

from utilities import ar_1_parameter_initialization, ar_1_prediction, crps_score


class AR1Tests(unittest.TestCase):
    def test_recovers_known_noise_free_model(self):
        R = np.empty(20)
        R[0] = -1
        for t in range(1, R.size):
            R[t] = 0.3 + 0.6 * R[t - 1]
        parameter = ar_1_parameter_initialization(R)
        np.testing.assert_allclose(parameter, [0.3, 0.6, 0], atol=1e-14)

    def test_prediction_uses_origin_observation_and_recursive_simulation(self):
        R = np.array([0.1, -0.2, 0.05, 0.3, -0.1, 0.2])
        parameter = np.array([0.01, 0.4, 0.03])
        changed = R.copy()
        changed[3] += 1
        a = ar_1_prediction(R, 10, *parameter, k=3, seed=701)
        b = ar_1_prediction(changed, 10, *parameter, k=3, seed=701)
        self.assertTrue(np.isfinite(a["samples"]).all())
        np.testing.assert_array_equal(a["samples"][:, :3], b["samples"][:, :3])
        expected = np.broadcast_to(parameter[1]**np.arange(1, 4), (10, 3))
        np.testing.assert_allclose(b["samples"][:, 3] - a["samples"][:, 3], expected)
        np.testing.assert_array_equal(a["samples"][:, 4:], b["samples"][:, 4:])
        self.assertTrue(np.isfinite(crps_score(a, R, start=3)).all())

    def test_noise_free_multistep_forecast(self):
        R = np.array([2.0, -100.0, 500.0])
        result = ar_1_prediction(R, 4, 1.0, 0.5, 0.0, k=3)
        np.testing.assert_allclose(result["samples"][:, 0], np.full((4, 3), 2.0))
        np.testing.assert_allclose(result["samples"][:, 1], np.tile([-49.0, -23.5, -10.75], (4, 1)))


if __name__ == "__main__":
    unittest.main()
