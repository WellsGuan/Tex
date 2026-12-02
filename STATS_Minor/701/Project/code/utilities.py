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


def crps_score(predictions, R, start=0, end=None):
    predictions = np.asarray(predictions, dtype=float)
    R = np.asarray(R, dtype=float)
    if predictions.ndim != 2 or 0 in predictions.shape:
        raise ValueError("predictions must be a nonempty (k, T) array")
    if R.ndim != 1 or R.size == 0:
        raise ValueError("R must be a nonempty one-dimensional observation array")

    k, T = predictions.shape
    end = T - 1 if end is None else end
    if any(not isinstance(t, (int, np.integer)) or isinstance(t, (bool, np.bool_)) for t in (start, end)):
        raise ValueError("start and end must be integer time indices")
    if not 0 <= start <= end < min(T, R.size):
        raise ValueError("require 0 <= start <= end within both time arrays")

    samples = predictions[:, start:end + 1]
    observed = R[start:end + 1]
    if not np.isfinite(samples).all() or not np.isfinite(observed).all():
        raise ValueError("selected predictions and observations must be finite")

    samples = np.sort(samples, axis=0)
    first_term = np.mean(np.abs(samples - observed), axis=0)
    i = np.arange(1, k, dtype=float)
    weights = i * (k - i)
    second_term = np.sum(weights[:, None] * np.diff(samples, axis=0), axis=0) / k**2
    return float(np.mean(first_term - second_term))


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


def ar_1_prediction(R, k, c, phi, sigma2, *, seed=None):
    R = np.asarray(R, dtype=float)
    if R.ndim != 1 or R.size < 2 or not np.isfinite(R).all():
        raise ValueError("R must be a finite one-dimensional array with at least two observations")
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)) or k < 1:
        raise ValueError("k must be a positive integer")
    if not all(np.isscalar(value) and np.isfinite(value) for value in (c, phi, sigma2)):
        raise ValueError("c, phi, and sigma2 must be finite numbers")
    if sigma2 < 0:
        raise ValueError("sigma2 must be nonnegative")

    predictions = np.full((k, R.size), np.nan)
    rng = np.random.default_rng(seed)
    predictions[:, 1:] = rng.normal(c + phi * R[:-1], np.sqrt(sigma2), size=(k, R.size - 1))
    return predictions


def random_positive_prediction(R, k, upper, *, seed=None):
    R = np.asarray(R, dtype=float)
    if R.ndim != 1 or R.size == 0 or not np.isfinite(R).all():
        raise ValueError("R must be a finite nonempty one-dimensional array")
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)) or k < 1:
        raise ValueError("k must be a positive integer")
    if not np.isscalar(upper) or not np.isfinite(upper) or upper <= 0:
        raise ValueError("upper must be a positive finite number")
    rng = np.random.default_rng(seed)
    return upper * (1 - rng.random((k, R.size)))


def save_prediction_html(R, predictions, ar_predictions, scores, output_path, *, start=0, M=None, seed=None, update_name="", random_predictions=None, random_upper=None, identity_scores=None, dataset_name="", resampling_predictions=None, resampling_scores=None, kernel_predictions=None, kernel_scores=None):
    from plotly.offline import get_plotlyjs

    R = np.asarray(R, dtype=float)
    ar_predictions = np.asarray(ar_predictions, dtype=float)
    if R.ndim != 1 or R.size == 0:
        raise ValueError("R must be a nonempty one-dimensional array")
    if not isinstance(start, (int, np.integer)) or isinstance(start, (bool, np.bool_)) or not 0 <= start < R.size:
        raise ValueError("start must be a valid integer time index")
    if ar_predictions.ndim != 2 or ar_predictions.shape[0] == 0 or ar_predictions.shape[1] != R.size:
        raise ValueError("ar_predictions must have shape (k, len(R))")
    if not predictions:
        raise ValueError("at least one EnKF ensemble size is required")
    if not np.isfinite(R[start:]).all() or not np.isfinite(ar_predictions[:, start:]).all():
        raise ValueError("selected observations and AR(1) predictions must be finite")

    encoded = {}
    for size, values in sorted(predictions.items()):
        values = np.asarray(values, dtype=float)
        if values.shape != ar_predictions.shape or not np.isfinite(values[:, start:]).all():
            raise ValueError("EnKF predictions must match the finite selected AR(1) prediction shape")
        display_values = np.asarray(values[:, start:], dtype="<f4", order="C")
        if not np.isfinite(display_values).all():
            raise ValueError("predictions exceed the supported plotting range")
        encoded[str(size)] = base64.b64encode(display_values.tobytes()).decode("ascii")

    sizes = sorted(predictions)
    M = sizes[-1] if M is None else M
    if M not in predictions:
        raise ValueError("M must be one of the computed ensemble sizes")
    selected_scores = {str(size): float(scores[size]) for size in sizes}
    selected_scores["AR1"] = float(scores["AR1"])
    identity_selected = None if identity_scores is None else {str(size): float(identity_scores[size]) for size in sizes}
    if identity_selected is not None and not all(np.isfinite(value) for value in identity_selected.values()):
        raise ValueError("identity CRPS scores must be finite")
    def encode_method(method_predictions, method_scores, name):
        if method_predictions is None:
            return None, None
        if method_scores is None or set(method_predictions) != set(sizes):
            raise ValueError(f"{name} predictions and scores must cover all ensemble sizes")
        method_encoded = {}
        method_selected = {str(size): float(method_scores[size]) for size in sizes}
        if not all(np.isfinite(value) for value in method_selected.values()):
            raise ValueError(f"{name} CRPS scores must be finite")
        for size in sizes:
            values = np.asarray(method_predictions[size], dtype=float)
            if values.shape != ar_predictions.shape or not np.isfinite(values[:, start:]).all():
                raise ValueError(f"{name} predictions must match the finite selected prediction shape")
            display_values = np.asarray(values[:, start:], dtype="<f4", order="C")
            if not np.isfinite(display_values).all():
                raise ValueError(f"{name} predictions exceed the supported plotting range")
            method_encoded[str(size)] = base64.b64encode(display_values.tobytes()).decode("ascii")
        return method_encoded, method_selected

    resampling_encoded, resampling_selected = encode_method(resampling_predictions, resampling_scores, "resampling")
    kernel_encoded, kernel_selected = encode_method(kernel_predictions, kernel_scores, "kernel")
    random_encoded = None
    if random_predictions is not None:
        random_predictions = np.asarray(random_predictions, dtype=float)
        if random_predictions.shape != ar_predictions.shape or not np.isfinite(random_predictions[:, start:]).all():
            raise ValueError("random predictions must match the finite selected prediction shape")
        random_display = np.asarray(random_predictions[:, start:], dtype="<f4", order="C")
        if not np.isfinite(random_display).all():
            raise ValueError("random predictions exceed the supported plotting range")
        random_encoded = base64.b64encode(random_display.tobytes()).decode("ascii")
        selected_scores["RandomPositive"] = float(scores["RandomPositive"])
        if random_upper is not None and (not np.isfinite(random_upper) or random_upper <= 0):
            raise ValueError("random_upper must be positive and finite")
    if not all(np.isfinite(value) for value in selected_scores.values()):
        raise ValueError("CRPS scores must be finite")
    rng = np.random.default_rng(seed)
    k = ar_predictions.shape[0]
    ar_display = np.asarray(ar_predictions[:, start:], dtype="<f4", order="C")
    if not np.isfinite(ar_display).all():
        raise ValueError("AR(1) predictions exceed the supported plotting range")
    payload = {
        "start": int(start),
        "length": int(R.size - start),
        "sample_count": int(k),
        "ensemble_sizes": [int(size) for size in sizes],
        "initial_M": int(M),
        "initial_enkf_path": int(rng.integers(k)) + 1,
        "initial_ar_path": int(rng.integers(k)) + 1,
        "initial_random_path": int(rng.integers(k)) + 1,
        "initial_resampling_path": int(rng.integers(k)) + 1,
        "initial_kernel_path": int(rng.integers(k)) + 1,
        "update_name": str(update_name),
        "dataset_name": str(dataset_name),
        "observed": R[start:].tolist(),
        "scores": selected_scores,
        "identity_scores": identity_selected,
        "resampling": resampling_encoded,
        "resampling_scores": resampling_selected,
        "kernel": kernel_encoded,
        "kernel_scores": kernel_selected,
        "enkf": encoded,
        "ar1": base64.b64encode(ar_display.tobytes()).decode("ascii"),
        "random_positive": random_encoded,
        "random_upper": float(random_upper) if random_upper is not None else None,
    }
    template_path = Path(__file__).with_name("forecast_viewer_template.html")
    template = template_path.read_text(encoding="utf-8")
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    html = template.replace("__SV_PLOTLY_RUNTIME__", get_plotlyjs()).replace("__SV_FORECAST_DATA__", data)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
