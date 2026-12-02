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

    def test_prediction_uses_previous_observation_with_fixed_parameters(self):
        R = np.array([0.1, -0.2, 0.05, 0.3, -0.1, 0.2])
        parameter = np.array([0.01, 0.4, 0.03])
        changed = R.copy()
        changed[3] += 1
        a = ar_1_prediction(R, 10, *parameter, seed=701)
        b = ar_1_prediction(changed, 10, *parameter, seed=701)
        self.assertTrue(np.isnan(a[:, 0]).all())
        np.testing.assert_array_equal(a[:, 1:4], b[:, 1:4])
        np.testing.assert_allclose(b[:, 4] - a[:, 4], np.full(10, parameter[1]))
        np.testing.assert_array_equal(a[:, 5:], b[:, 5:])
        self.assertTrue(np.isfinite(crps_score(a, R, start=4)))


if __name__ == "__main__":
    unittest.main()
