import matplotlib.pyplot as plt
import numpy as np


def draw_setup(returns, latent=None, dates=None):
    returns = np.asarray(returns)
    x = np.arange(1, returns.size + 1) if dates is None else dates
    rows = 2 if latent is not None else 1
    fig, axes = plt.subplots(rows, 1, figsize=(10, 3 * rows), sharex=True, squeeze=False)
    axes[0, 0].plot(x, returns, linewidth=0.7)
    axes[0, 0].set_ylabel("Log return")
    if latent is not None:
        axes[1, 0].plot(x, latent, linewidth=0.9)
        axes[1, 0].set_ylabel("Simulated log variance")
    axes[-1, 0].set_xlabel("Observation date" if dates is not None else "Simulation time")
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig, axes


def draw_filter(returns, means, variances, latent=None, dates=None):
    returns = np.asarray(returns, dtype=float)
    means = np.asarray(means, dtype=float)
    variances = np.asarray(variances, dtype=float)
    if returns.ndim != 1 or returns.size == 0 or means.shape != returns.shape or variances.shape != returns.shape:
        raise ValueError("returns, means, and variances must have the same nonempty one-dimensional shape")
    if not np.isfinite(returns).all() or not np.isfinite(means).all() or not np.isfinite(variances).all() or np.any(variances < 0):
        raise ValueError("values must be finite and variances must be nonnegative")
    x = np.arange(1, returns.size + 1) if dates is None else np.asarray(dates)
    if x.shape != returns.shape:
        raise ValueError("dates must have the same shape as returns")
    if latent is not None:
        latent = np.asarray(latent, dtype=float)
        if latent.shape != returns.shape or not np.isfinite(latent).all():
            raise ValueError("latent must have the same shape as returns and be finite")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(x, returns, linewidth=0.7)
    axes[0].set_ylabel("Log return")
    axes[1].plot(x, means, label="Ensemble mean", linewidth=0.9)
    spread = 2 * np.sqrt(variances)
    axes[1].fill_between(x, means - spread, means + spread, alpha=0.2, label="Mean +/- 2 SD")
    if latent is not None:
        axes[1].plot(x, latent, linewidth=0.8, label="Simulated latent state")
    axes[1].set_ylabel("Log variance")
    axes[1].set_xlabel("Observation date" if dates is not None else "Simulation time")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig, axes
