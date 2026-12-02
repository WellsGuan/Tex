from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from utilities import initialize_ensemble, propagate_states


def identity_update(forecast_particles, observed_return, *, params, rng):
    return forecast_particles


def squared_return_update(forecast_particles, observed_return, *, params, rng, damping=1.0):
    raise NotImplementedError("Implement the squared-return gain and particle correction here")


def log_squared_return_update(forecast_particles, observed_return, *, params, rng, damping=1.0):
    raise NotImplementedError("Implement the log-squared-return gain and particle correction here")


def resampling_update(forecast_particles, observed_return, *, params, rng):
    raise NotImplementedError("Implement observation weights and resample the forecast particles here")


UPDATE_FUNCTIONS = {
    "identity_update": identity_update,
    "squared_return_update": squared_return_update,
    "log_squared_return_update": log_squared_return_update,
    "resampling_update": resampling_update,
}


def enkf(
    observed_returns,
    params,
    ensemble_size=128,
    *,
    update_fn=identity_update,
    update_kwargs=None,
    initial_particles=None,
    rng=None,
    store_particles=False,
):
    observed_returns = np.asarray(observed_returns, dtype=float)
    if observed_returns.ndim != 1 or observed_returns.size == 0 or not np.isfinite(observed_returns).all():
        raise ValueError("observed_returns must be a finite nonempty one-dimensional array")
    if not isinstance(ensemble_size, (int, np.integer)) or isinstance(ensemble_size, bool) or ensemble_size < 2:
        raise ValueError("ensemble_size must be an integer of at least two")
    if isinstance(update_fn, str):
        if update_fn not in UPDATE_FUNCTIONS:
            raise ValueError(f"unknown update function: {update_fn}")
        update_fn = UPDATE_FUNCTIONS[update_fn]
    if not callable(update_fn):
        raise TypeError("update_fn must be a function or a registered function name")
    options = {} if update_kwargs is None else dict(update_kwargs)
    reserved = {"forecast_particles", "observed_return", "params", "rng"}
    if reserved.intersection(options):
        raise ValueError("update_kwargs cannot replace the standard update arguments")
    rng = np.random.default_rng(rng)
    if initial_particles is None:
        particles = initialize_ensemble(params, ensemble_size, rng)
    else:
        particles = np.asarray(initial_particles, dtype=float).copy()
        if particles.shape != (ensemble_size,) or not np.isfinite(particles).all():
            raise ValueError("initial_particles must contain ensemble_size finite values")
    means = np.empty(observed_returns.size)
    variances = np.empty(observed_returns.size)
    history = np.empty((observed_returns.size, ensemble_size)) if store_particles else None
    for t, observed_return in enumerate(observed_returns):
        forecast_particles = propagate_states(particles, params, rng)
        updated = update_fn(
            forecast_particles,
            float(observed_return),
            params=params,
            rng=rng,
            **options,
        )
        particles = np.asarray(updated, dtype=float).copy()
        if particles.shape != (ensemble_size,) or not np.isfinite(particles).all():
            raise ValueError("update_fn must return a finite array of shape (ensemble_size,)")
        means[t] = particles.mean()
        variances[t] = particles.var(ddof=1)
        if history is not None:
            history[t] = particles
    return {
        "mean": means,
        "variance": variances,
        "particles": particles,
        "particle_history": history,
    }


def gaussian_replacement_filter(observed_returns, params, *, initial_mean=None, initial_variance=None):
    raise NotImplementedError("Implement the Gaussian replacement prediction and update recursions here")


def bootstrap_filter(observed_returns, params, ensemble_size=128, *, initial_particles=None, rng=None, store_particles=False):
    return enkf(
        observed_returns,
        params,
        ensemble_size,
        update_fn=resampling_update,
        initial_particles=initial_particles,
        rng=rng,
        store_particles=store_particles,
    )


def kernel_transport_filter(observed_returns, params, ensemble_size=128, *, kernel=None, scale=0.02, initial_particles=None, rng=None, store_particles=False):
    raise NotImplementedError("Implement the retained kernel distribution and generalized-inverse update here")


def forecast_paths(posterior_samples, params, horizon, rng):
    states = np.asarray(posterior_samples, dtype=float).copy()
    if horizon < 1 or states.ndim != 1 or states.size == 0 or not np.isfinite(states).all():
        raise ValueError("require a positive horizon and finite posterior samples")
    latent = np.empty((states.size, horizon))
    returns = np.empty_like(latent)
    for step in range(horizon):
        states = propagate_states(states, params, rng)
        latent[:, step] = states
        returns[:, step] = params.mu_r + np.exp(states / 2) * rng.normal(size=states.size)
    return latent, returns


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
