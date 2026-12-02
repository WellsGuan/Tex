import base64
import json
from pathlib import Path

import numpy as np


def sv_simulation(mu_r, mu_h, phi, q, size, *, seed=None):
    if not all(np.isscalar(value) and np.isreal(value) and np.isfinite(value) for value in (mu_r, mu_h, phi, q)):
        raise ValueError("SV parameters must be finite real numbers")
    if abs(phi) >= 1 or q <= 0:
        raise ValueError("require abs(phi) < 1 and q > 0")
    if not isinstance(size, (int, np.integer)) or isinstance(size, (bool, np.bool_)) or size < 1:
        raise ValueError("size must be a positive integer")
    if seed is not None and (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.bool_))
        or seed < 0
    ):
        raise ValueError("seed must be None or a nonnegative integer")

    rng = np.random.default_rng(seed)
    H = np.empty(size)
    H[0] = rng.normal(mu_h, q / np.sqrt(1 - phi**2))
    innovations = rng.standard_normal(size - 1)
    for t in range(1, size):
        H[t] = mu_h + phi * (H[t - 1] - mu_h) + q * innovations[t - 1]
    with np.errstate(over="raise", invalid="raise"):
        try:
            R = mu_r + np.exp(H / 2) * rng.standard_normal(size)
        except FloatingPointError as error:
            raise ValueError("SV parameters produce returns outside the finite numerical range") from error
    return R


def data_initialization(P, epsilon=1e-12):
    P = np.asarray(P, dtype=float)
    if P.ndim != 1 or P.size < 2 or not np.isfinite(P).all():
        raise ValueError("P must be a finite one-dimensional array with at least two prices")
    if not np.isscalar(epsilon) or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a positive finite number")

    R = np.diff(np.log(np.maximum(P, epsilon)))
    mu_r = float(np.mean(R))
    S = np.log(np.maximum((R - mu_r)**2, epsilon))
    return R, S, mu_r


def parameter_initialization(R, *, epsilon=1e-12, variance_floor=1e-6, persistence_margin=1e-3):
    R = np.asarray(R, dtype=float)
    if R.ndim != 1 or R.size < 3 or not np.isfinite(R).all():
        raise ValueError("R must be a finite one-dimensional array with at least three observations")
    if not np.isscalar(epsilon) or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a positive finite number")
    if not np.isscalar(variance_floor) or not np.isfinite(variance_floor) or variance_floor <= 0:
        raise ValueError("variance_floor must be a positive finite number")
    if not np.isscalar(persistence_margin) or not np.isfinite(persistence_margin) or not 0 < persistence_margin < 1:
        raise ValueError("persistence_margin must lie strictly between zero and one")
    if 1 - persistence_margin == 1:
        raise ValueError("persistence_margin is too small to keep phi strictly below one")

    mu_r = float(np.mean(R))
    S = np.log(np.maximum((R - mu_r)**2, epsilon))
    mean_S = float(np.mean(S))
    centered_S = S - mean_S
    c0 = np.dot(centered_S, centered_S) / R.size
    c1 = np.dot(centered_S[1:], centered_S[:-1]) / R.size

    mu_h = mean_S + np.euler_gamma + np.log(2)
    variance_H = max(c0 - np.pi**2 / 2, variance_floor)
    phi = np.clip(c1 / variance_H, -1 + persistence_margin, 1 - persistence_margin)
    q = np.sqrt((1 - phi**2) * variance_H)
    return np.array([mu_r, mu_h, phi, q], dtype=float)


def forecast_result(samples, origins):
    samples = np.asarray(samples, dtype=float)
    origins = np.asarray(origins)
    if samples.ndim != 3 or 0 in samples.shape or not np.isfinite(samples).all():
        raise ValueError("samples must be a finite nonempty (n_samples, n_origins, k) array")
    if (origins.shape != (samples.shape[1],) or not np.issubdtype(origins.dtype, np.integer)
            or np.any(origins < 0) or np.any(np.diff(origins) <= 0)):
        raise ValueError("origins must be strictly increasing nonnegative integer indices")
    targets = origins[:, None] + np.arange(1, samples.shape[2] + 1)
    return {"samples": samples, "origins": origins.copy(), "targets": targets}


def crps_score(predictions, R, start=0, end=None, *, horizon=None):
    R = np.asarray(R, dtype=float)
    samples = np.asarray(predictions["samples"], dtype=float)
    origins = np.asarray(predictions["origins"])
    targets = np.asarray(predictions["targets"])
    if R.ndim != 1 or R.size == 0:
        raise ValueError("R must be a nonempty one-dimensional observation array")
    if samples.ndim != 3 or 0 in samples.shape:
        raise ValueError("samples must have shape (n_samples, n_origins, k)")
    if (origins.shape != (samples.shape[1],) or not np.issubdtype(origins.dtype, np.integer)
            or np.any(origins < 0) or np.any(np.diff(origins) <= 0)):
        raise ValueError("invalid forecast origin indices")
    expected = origins[:, None] + np.arange(1, samples.shape[2] + 1)
    if targets.shape != expected.shape or not np.array_equal(targets, expected):
        raise ValueError("targets must equal origins plus forecast leads 1,...,k")
    end = R.size - 1 if end is None else end
    if any(not isinstance(t, (int, np.integer)) or isinstance(t, (bool, np.bool_)) for t in (start, end)):
        raise ValueError("start and end must be integer target indices")
    if not 0 <= start <= end < R.size:
        raise ValueError("require 0 <= start <= end < len(R)")
    if horizon is not None and (not isinstance(horizon, (int, np.integer))
                                or isinstance(horizon, (bool, np.bool_)) or not 1 <= horizon <= samples.shape[2]):
        raise ValueError("horizon must lie between 1 and k")
    scores = np.full(samples.shape[2], np.nan)
    n_samples = samples.shape[0]
    i = np.arange(1, n_samples, dtype=float)
    weights = i * (n_samples - i)
    steps = range(samples.shape[2]) if horizon is None else (horizon - 1,)
    for step in steps:
        mask = (targets[:, step] >= start) & (targets[:, step] <= end)
        if not np.any(mask):
            continue
        values = samples[:, mask, step]
        observed = R[targets[mask, step]]
        if not np.isfinite(values).all() or not np.isfinite(observed).all():
            raise ValueError("scored predictions and observations must be finite")
        values = np.sort(values, axis=0)
        first = np.mean(np.abs(values - observed), axis=0)
        second = np.sum(weights[:, None] * np.diff(values, axis=0), axis=0) / n_samples**2
        scores[step] = np.mean(first - second)
    return scores if horizon is None else float(scores[horizon - 1])


def ar_1_parameter_initialization(R):
    R = np.asarray(R, dtype=float)
    if R.ndim != 1 or R.size < 4 or not np.isfinite(R).all():
        raise ValueError("R must be a finite one-dimensional training array with at least four observations")

    X = np.column_stack((np.ones(R.size - 1), R[:-1]))
    coefficient, _, rank, _ = np.linalg.lstsq(X, R[1:], rcond=None)
    if rank != 2:
        raise ValueError("training observations do not identify an AR(1) model with intercept")
    c, phi = coefficient
    residual = R[1:] - X @ coefficient
    sigma2 = np.dot(residual, residual) / (R.size - 3)
    return np.array([c, phi, sigma2], dtype=float)


def _prediction_arguments(R, n_samples, k, forecast_start, seed):
    R = np.asarray(R, dtype=float)
    if R.ndim != 1 or R.size == 0 or not np.isfinite(R).all():
        raise ValueError("R must be a finite nonempty one-dimensional array")
    for name, value in (("n_samples", n_samples), ("k", k)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (not isinstance(forecast_start, (int, np.integer)) or isinstance(forecast_start, (bool, np.bool_))
            or not 0 <= forecast_start < R.size):
        raise ValueError("forecast_start must be a valid observation index")
    if seed is not None and (not isinstance(seed, (int, np.integer))
                             or isinstance(seed, (bool, np.bool_)) or seed < 0):
        raise ValueError("seed must be None or a nonnegative integer")
    return R, np.arange(forecast_start, R.size), np.random.SeedSequence(seed).entropy


def ar_1_prediction(R, n_samples, c, phi, sigma2, k=1, *, seed=None, forecast_start=0):
    R, origins, entropy = _prediction_arguments(R, n_samples, k, forecast_start, seed)
    if not all(np.isscalar(v) and np.isfinite(v) for v in (c, phi, sigma2)) or sigma2 < 0:
        raise ValueError("AR parameters must be finite and sigma2 must be nonnegative")
    predictions = np.empty((n_samples, origins.size, k))
    for j, t in enumerate(origins):
        rng = np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=(5, int(t))))
        paths = np.full(n_samples, R[t])
        for step in range(k):
            paths = c + phi * paths + np.sqrt(sigma2) * rng.normal(size=n_samples)
            predictions[:, j, step] = paths
    return forecast_result(predictions, origins)


def random_positive_prediction(R, n_samples, upper, k=1, *, seed=None, forecast_start=0):
    R, origins, entropy = _prediction_arguments(R, n_samples, k, forecast_start, seed)
    if not np.isscalar(upper) or not np.isfinite(upper) or upper <= 0:
        raise ValueError("upper must be positive and finite")
    predictions = np.empty((n_samples, origins.size, k))
    for j, t in enumerate(origins):
        rng = np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=(6, int(t))))
        predictions[:, j, :] = upper * (1 - rng.random((k, n_samples)).T)
    return forecast_result(predictions, origins)


def save_prediction_html(R, predictions, ar_predictions, scores, output_path, *, start=0, M=None,
                         seed=None, update_name="", random_predictions=None, random_upper=None,
                         identity_scores=None, dataset_name="", resampling_predictions=None,
                         resampling_scores=None, kernel_predictions=None, kernel_scores=None,
                         horizon=1, path_limit=20):
    from plotly.offline import get_plotlyjs

    R = np.asarray(R, dtype=float)
    if R.ndim != 1 or R.size == 0 or not np.isfinite(R).all() or not predictions:
        raise ValueError("need finite observations and at least one forecast ensemble")
    sizes = sorted(predictions)
    M = sizes[-1] if M is None else M
    if M not in predictions:
        raise ValueError("M must be one of the computed ensemble sizes")
    reference = predictions[M]
    samples = np.asarray(reference["samples"])
    origins = np.asarray(reference["origins"])
    targets = np.asarray(reference["targets"])
    n_samples, n_origins, k = samples.shape
    forecast_result(samples, origins)
    if not np.array_equal(targets, origins[:, None] + np.arange(1, k+1)):
        raise ValueError("invalid target indices")
    if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, (bool, np.bool_)) or not 1 <= horizon <= k:
        raise ValueError("horizon must lie between 1 and k")
    if path_limit is not None and (not isinstance(path_limit, (int, np.integer))
                                   or isinstance(path_limit, (bool, np.bool_)) or path_limit < 1):
        raise ValueError("path_limit must be None or a positive integer")
    display_count = n_samples if path_limit is None else min(n_samples, path_limit)
    if not isinstance(start, (int, np.integer)) or isinstance(start, (bool, np.bool_)) or not 0 <= start < R.size:
        raise ValueError("start must be a valid score target index")

    def encode(result):
        values = np.asarray(result["samples"], dtype=float)
        if (values.shape != samples.shape or not np.array_equal(result["origins"], origins)
                or not np.array_equal(result["targets"], targets) or not np.isfinite(values).all()):
            raise ValueError("all forecasts must share sample counts, origins and target indices")
        display = np.asarray(values[:display_count].transpose(0, 2, 1), dtype="<f4", order="C")
        if not np.isfinite(display).all():
            raise ValueError("predictions exceed the supported plotting range")
        return base64.b64encode(display.tobytes()).decode("ascii")

    def score_vector(values):
        values = np.asarray(values, dtype=float)
        if values.shape != (k,):
            raise ValueError("each score must have one entry per forecast lead")
        return [float(v) if np.isfinite(v) else None for v in values]

    def family(values, family_scores):
        if values is None:
            return None, None
        if family_scores is None or set(values) != set(sizes):
            raise ValueError("forecast families must cover all ensemble sizes")
        return ({str(size): encode(values[size]) for size in sizes},
                {str(size): score_vector(family_scores[size]) for size in sizes})

    encoded = {str(size): encode(predictions[size]) for size in sizes}
    selected_scores = {str(size): score_vector(scores[size]) for size in sizes}
    selected_scores["AR1"] = score_vector(scores["AR1"])
    resampling_encoded, resampling_selected = family(resampling_predictions, resampling_scores)
    kernel_encoded, kernel_selected = family(kernel_predictions, kernel_scores)
    identity_selected = None if identity_scores is None else {str(size): score_vector(identity_scores[size]) for size in sizes}
    random_encoded = None if random_predictions is None else encode(random_predictions)
    if random_predictions is not None:
        selected_scores["RandomPositive"] = score_vector(scores["RandomPositive"])
    rng = np.random.default_rng(seed)
    payload = {
        "schema": "rolling-origin-v1",
        "start": int(origins[0]),
        "length": int(n_origins),
        "origins": origins.tolist(),
        "horizon_count": int(k),
        "initial_horizon": int(horizon),
        "sample_count": int(n_samples),
        "display_count": int(display_count),
        "score_start": int(start),
        "score_counts": ((targets >= start) & (targets < R.size)).sum(axis=0).tolist(),
        "ensemble_sizes": [int(size) for size in sizes],
        "initial_M": int(M),
        "initial_enkf_path": int(rng.integers(display_count)) + 1,
        "initial_ar_path": int(rng.integers(display_count)) + 1,
        "initial_random_path": int(rng.integers(display_count)) + 1,
        "initial_resampling_path": int(rng.integers(display_count)) + 1,
        "initial_kernel_path": int(rng.integers(display_count)) + 1,
        "update_name": str(update_name),
        "dataset_name": str(dataset_name),
        "observed": R.tolist(),
        "scores": selected_scores,
        "identity_scores": identity_selected,
        "resampling": resampling_encoded,
        "resampling_scores": resampling_selected,
        "kernel": kernel_encoded,
        "kernel_scores": kernel_selected,
        "enkf": encoded,
        "ar1": encode(ar_predictions),
        "random_positive": random_encoded,
        "random_upper": float(random_upper) if random_upper is not None else None,
    }
    template = Path(__file__).with_name("forecast_viewer_template.html").read_text(encoding="utf-8")
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    html = template.replace("__SV_PLOTLY_RUNTIME__", get_plotlyjs()).replace("__SV_FORECAST_DATA__", data)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
