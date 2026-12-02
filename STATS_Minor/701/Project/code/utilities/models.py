import numpy as np


def simulate_sv(params, n_steps, rng):
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    state = rng.normal(params.mu_h, params.q / np.sqrt(1 - params.phi**2))
    latent = np.empty(n_steps)
    returns = np.empty(n_steps)
    for t in range(n_steps):
        state = params.mu_h + params.phi * (state - params.mu_h) + params.q * rng.normal()
        latent[t] = state
        returns[t] = params.mu_r + np.exp(state / 2) * rng.normal()
    return latent, returns


def propagate_states(states, params, rng):
    states = np.asarray(states, dtype=float)
    if states.ndim != 1 or states.size == 0 or not np.isfinite(states).all():
        raise ValueError("states must be a finite nonempty one-dimensional array")
    return params.mu_h + params.phi * (states - params.mu_h) + params.q * rng.normal(size=states.size)


def transformed_returns(returns, mu_r):
    centered = np.asarray(returns, dtype=float) - mu_r
    if not np.isfinite(centered).all() or np.any(centered == 0):
        raise ValueError("log-squared returns require finite nonzero centered returns")
    return 2 * np.log(np.abs(centered))


def simulate_observations(states, params, rng):
    states = np.asarray(states, dtype=float)
    if states.ndim != 1 or states.size == 0 or not np.isfinite(states).all():
        raise ValueError("states must be a finite nonempty one-dimensional array")
    return params.mu_r + np.exp(states / 2) * rng.normal(size=states.size)
