from .enkf import enkf
from .update_resampling import resampling_update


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
