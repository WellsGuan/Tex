import numpy as np

from utilities.models import propagate_states
from utilities.parameters import initialize_ensemble

from .update_identity import identity_update
from .update_log_squared import log_squared_return_update
from .update_resampling import resampling_update
from .update_squared import squared_return_update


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
