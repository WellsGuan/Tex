import numpy as np

from utilities.models import propagate_states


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
