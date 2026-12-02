from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AR1Fit:
    intercept: float
    phi: float
    innovation_scale: float


def fit_ar1(training_values):
    values = np.asarray(training_values, dtype=float)
    if values.ndim != 1 or values.size < 4 or not np.isfinite(values).all():
        raise ValueError("need at least four finite training observations")
    design = np.column_stack((np.ones(values.size - 1), values[:-1]))
    coefficients, _, rank, _ = np.linalg.lstsq(design, values[1:], rcond=None)
    if rank != 2:
        raise ValueError("training series does not identify an AR(1) with intercept")
    residual = values[1:] - design @ coefficients
    scale = np.sqrt(np.sum(residual**2) / (values.size - 3))
    return AR1Fit(float(coefficients[0]), float(coefficients[1]), float(scale))


def ar1_forecast(fit, last_value, horizon, n_samples, rng):
    if horizon < 1 or n_samples < 1 or not np.isfinite(last_value):
        raise ValueError("invalid horizon, sample count, or last observation")
    means = np.empty(horizon)
    paths = np.empty((n_samples, horizon))
    current_mean = float(last_value)
    current_samples = np.full(n_samples, last_value, dtype=float)
    for step in range(horizon):
        current_mean = fit.intercept + fit.phi * current_mean
        current_samples = fit.intercept + fit.phi * current_samples + fit.innovation_scale * rng.normal(size=n_samples)
        means[step] = current_mean
        paths[:, step] = current_samples
    return means, paths


def persistence_forecast(last_value, horizon):
    if horizon < 1 or not np.isfinite(last_value):
        raise ValueError("invalid horizon or last observation")
    return np.full(horizon, last_value, dtype=float)
