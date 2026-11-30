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
