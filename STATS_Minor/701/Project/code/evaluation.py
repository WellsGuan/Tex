import numpy as np


def rmse(observed, predicted):
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if observed.shape != predicted.shape or observed.size == 0:
        raise ValueError("observations and forecasts must have the same nonempty shape")
    if not np.isfinite(observed).all() or not np.isfinite(predicted).all():
        raise ValueError("observations and forecasts must be finite")
    return float(np.sqrt(np.mean((observed - predicted)**2)))


def crps_ensemble(observed, samples):
    samples = np.sort(np.asarray(samples, dtype=float))
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all() or not np.isfinite(observed):
        raise ValueError("need a finite observation and a finite one-dimensional ensemble")
    n = samples.size
    coefficients = 2 * np.arange(1, n + 1) - n - 1
    return float(np.mean(np.abs(samples - observed)) - np.dot(coefficients, samples) / n**2)


def loss_var(return_samples, alpha=0.05):
    samples = np.asarray(return_samples, dtype=float)
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all() or not 0 < alpha < 1:
        raise ValueError("need finite return samples and alpha in (0, 1)")
    return float(-np.quantile(samples, alpha))
