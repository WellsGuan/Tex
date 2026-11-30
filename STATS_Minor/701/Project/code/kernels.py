import numpy as np
from scipy.special import expit


def logistic_pdf(values, scale=1.0):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")
    z = np.abs(np.asarray(values, dtype=float) / scale)
    return np.exp(-z) / (scale * (1 + np.exp(-z))**2)


def logistic_cdf(values, scale=1.0):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")
    return expit(np.asarray(values, dtype=float) / scale)


def logistic_quantile(probabilities, scale=1.0):
    probabilities = np.asarray(probabilities, dtype=float)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")
    if not np.isfinite(probabilities).all() or np.any((probabilities <= 0) | (probabilities >= 1)):
        raise ValueError("probabilities must lie strictly between zero and one")
    return scale * (np.log(probabilities) - np.log1p(-probabilities))


def mixture_pdf(values, centers, scale, weights=None):
    centers = np.asarray(centers, dtype=float)
    if centers.ndim != 1 or centers.size == 0 or not np.isfinite(centers).all():
        raise ValueError("centers must be a finite nonempty one-dimensional array")
    weights = np.ones(centers.size) / centers.size if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != centers.shape or not np.isfinite(weights).all() or np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError("weights must be nonnegative and sum to one")
    values = np.asarray(values, dtype=float)
    density = np.zeros_like(values)
    for center, weight in zip(centers, weights):
        density += weight * logistic_pdf(values - center, scale)
    return density
