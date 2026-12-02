import unittest
import tempfile
from unittest.mock import patch

import numpy as np

from algorithms import EnsembleUpdate, OptimalAffineUpdate, enkf, filter_ensemble, forecast_from_ensemble
from utilities import ar_1_prediction, crps_score, forecast_result, random_positive_prediction


class RollingForecastTests(unittest.TestCase):
    def setUp(self):
        self.parameter = np.array([0.0, -2.0, .6, .2])
        self.R = np.array([.1, -.2, .3, -.1, .05, .2])

    def test_shape_and_target_indices_include_unobserved_future(self):
        result = enkf(self.parameter, self.R, n_samples=7, k=3, M=5, forecast_start=2, seed=12)
        self.assertEqual(result["samples"].shape, (7, 4, 3))
        np.testing.assert_array_equal(result["origins"], [2, 3, 4, 5])
        np.testing.assert_array_equal(result["targets"], [[3, 4, 5], [4, 5, 6], [5, 6, 7], [6, 7, 8]])

    def test_entire_window_uses_only_data_available_at_origin(self):
        changed = self.R.copy()
        changed[3:] += 10

        def update(data):
            return np.full(data.size - 1, data[-1])

        a = enkf(self.parameter, self.R, 11, k=4, M=8, update_fn=update, seed=12)
        b = enkf(self.parameter, changed, 11, k=4, M=8, update_fn=update, seed=12)
        np.testing.assert_array_equal(a["samples"][:, :3], b["samples"][:, :3])
        self.assertFalse(np.allclose(a["samples"][:, 3], b["samples"][:, 3]))

    def test_recursive_latent_paths_do_not_feed_back_into_filter(self):
        def update(data):
            return np.full(data.size - 1, data[-1])

        changed = self.R.copy()
        changed[2] += 1
        a = enkf(self.parameter, self.R, 11, k=4, M=8, update_fn=update, seed=12)
        b = enkf(self.parameter, changed, 11, k=4, M=8, update_fn=update, seed=12)
        expected_ratio = np.exp(self.parameter[2]**np.arange(1, 5) / 2)
        np.testing.assert_allclose(b["samples"][:, 2], a["samples"][:, 2] * expected_ratio)
        np.testing.assert_array_equal(a["samples"][:, 3:], b["samples"][:, 3:])

    def test_horizon_and_sample_count_do_not_change_filter_inputs(self):
        class RecordingUpdate(EnsembleUpdate):
            def __init__(self):
                self.inputs = []

            def _update(self, data):
                self.inputs.append(data.copy())
                return data[:-1]

        update = RecordingUpdate()
        a = enkf(self.parameter, self.R, 7, k=1, M=8, update_fn=update, seed=12)
        inputs = np.array(update.inputs)
        update.inputs = []
        b = enkf(self.parameter, self.R, 7, k=4, M=8, update_fn=update, seed=12)
        np.testing.assert_array_equal(inputs, update.inputs)
        np.testing.assert_array_equal(a["samples"], b["samples"][:, :, :1])
        update.inputs = []
        enkf(self.parameter, self.R, 19, k=3, M=8, update_fn=update, seed=12)
        np.testing.assert_array_equal(inputs, update.inputs)

    def test_baselines_share_shape_alignment_and_horizon_prefix(self):
        for function, args in ((ar_1_prediction, (.01, .4, .03)),
                               (random_positive_prediction, (.01,))):
            a = function(self.R, 7, *args, k=1, forecast_start=2, seed=12)
            b = function(self.R, 7, *args, k=4, forecast_start=2, seed=12)
            np.testing.assert_array_equal(a["samples"], b["samples"][:, :, :1])
            self.assertEqual(b["samples"].shape, (7, 4, 4))

    def test_scoring_matches_targets_and_excludes_unobserved_tail(self):
        R = np.array([10., 20., 30., 40., 50.])
        samples = np.full((2, 3, 3), 1000.)
        samples[:, 0, 0] = 40
        samples[:, 0, 1] = 50
        samples[:, 1, 0] = 50
        result = forecast_result(samples, np.array([2, 3, 4]))
        scores = crps_score(result, R, start=3)
        np.testing.assert_array_equal(scores[:2], [0, 0])
        self.assertTrue(np.isnan(scores[2]))
        self.assertEqual(crps_score(result, R, start=3, horizon=2), 0)

    def test_crps_ensemble_term_is_retained(self):
        samples = np.array([[[0.]], [[2.]]])
        result = forecast_result(samples, np.array([0]))
        self.assertEqual(crps_score(result, np.array([100., 1.]), horizon=1), .5)

    def test_filter_and_future_generation_can_be_called_separately(self):
        filtered = filter_ensemble(self.parameter, self.R, M=8, seed=12, forecast_start=2)
        direct = forecast_from_ensemble(self.parameter, filtered, n_samples=7, k=4, seed=12)
        combined = enkf(self.parameter, self.R, 7, k=4, M=8, seed=12, forecast_start=2)
        np.testing.assert_array_equal(direct["samples"], combined["samples"])

    def test_changing_horizon_reuses_filter_cache_without_running_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            a = enkf(self.parameter, self.R, 7, k=1, M=8, seed=12, cache_dir=directory)
            self.assertFalse(a["filter_cache_hit"])
            with patch.object(OptimalAffineUpdate, "_update", side_effect=AssertionError("filter was recomputed")):
                b = enkf(self.parameter, self.R, 7, k=4, M=8, seed=12, cache_dir=directory)
                c = enkf(self.parameter, self.R, 19, k=2, M=8, seed=12, cache_dir=directory)
            self.assertTrue(b["filter_cache_hit"])
            self.assertTrue(c["filter_cache_hit"])
            np.testing.assert_array_equal(a["samples"], b["samples"][:, :, :1])

    def test_changed_data_parameters_or_seed_invalidates_filter_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            a = enkf(self.parameter, self.R, 7, M=8, seed=12, cache_dir=directory)
            changed = self.R.copy()
            changed[-1] += 1
            b = enkf(self.parameter, changed, 7, M=8, seed=12, cache_dir=directory)
            p = self.parameter.copy()
            p[3] += .1
            c = enkf(p, self.R, 7, M=8, seed=12, cache_dir=directory)
            d = enkf(self.parameter, self.R, 7, M=8, seed=13, cache_dir=directory)
            self.assertFalse(any(result["filter_cache_hit"] for result in (a, b, c, d)))

    def test_custom_updates_do_not_reuse_unidentified_disk_cache(self):
        calls = []

        def update(data):
            calls.append(data[-1])
            return data[:-1]

        with tempfile.TemporaryDirectory() as directory:
            for _ in range(2):
                result = enkf(self.parameter, self.R, 7, M=8, update_fn=update, seed=12, cache_dir=directory)
                self.assertFalse(result["filter_cache_hit"])
        self.assertEqual(len(calls), 2*self.R.size)


if __name__ == "__main__":
    unittest.main()
