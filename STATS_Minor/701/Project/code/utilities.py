import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIGURE_DIR = ROOT / "png"
RESULT_DIR = ROOT / "results"


@dataclass(frozen=True)
class SVParameters:
    mu_r: float = 0.0
    mu_h: float = -9.0
    phi: float = 0.97
    q: float = 0.2

    def __post_init__(self):
        if not np.isfinite([self.mu_r, self.mu_h, self.phi, self.q]).all():
            raise ValueError("SV parameters must be finite")
        if abs(self.phi) >= 1 or self.q <= 0:
            raise ValueError("require abs(phi) < 1 and q > 0")


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 70101
    n_steps: int = 512
    ensemble_sizes: tuple = (64, 128, 256)
    forecast_horizons: tuple = (1, 5, 10)
    forecast_samples: int = 500
    kernel_scale: float = 0.02
    test_fraction: float = 0.2


def initialize_parameters(training_returns, variance_floor=1e-6, persistence_margin=1e-3):
    raise NotImplementedError("Implement the training-only moment initialization in Chapter 4")


def initialize_ensemble(params, ensemble_size, rng):
    if not isinstance(ensemble_size, (int, np.integer)) or isinstance(ensemble_size, bool) or ensemble_size < 2:
        raise ValueError("ensemble_size must be an integer of at least two")
    scale = params.q / np.sqrt(1 - params.phi**2)
    return rng.normal(params.mu_h, scale, size=ensemble_size)


def load_fred_prices(path, value_column="DEXUSUK"):
    dates, prices = [], []
    missing = 0
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"observation_date", value_column}.issubset(reader.fieldnames or []):
            raise ValueError("expected observation_date and the requested value column")
        for row in reader:
            date = row["observation_date"]
            value = row[value_column].strip()
            if value in {"", ".", "NA"}:
                missing += 1
                continue
            price = float(value)
            if not np.isfinite(price) or price <= 0:
                raise ValueError(f"invalid positive price at {date}")
            dates.append(date)
            prices.append(price)
    dates = np.asarray(dates, dtype="datetime64[D]")
    prices = np.asarray(prices, dtype=float)
    if prices.size < 2 or np.any(np.diff(dates).astype(int) <= 0):
        raise ValueError("need at least two prices at strictly increasing dates")
    return dates, prices, {"missing_rows_removed": missing}


def prices_to_returns(dates, prices):
    dates = np.asarray(dates, dtype="datetime64[D]")
    prices = np.asarray(prices, dtype=float)
    if dates.ndim != 1 or prices.ndim != 1 or dates.size != prices.size:
        raise ValueError("dates and prices must be one-dimensional arrays of equal length")
    if prices.size < 2 or np.any(prices <= 0) or not np.isfinite(prices).all():
        raise ValueError("need finite positive prices")
    gaps = np.diff(dates).astype(int)
    if np.any(gaps <= 0):
        raise ValueError("dates must be strictly increasing")
    return dates[1:], np.diff(np.log(prices)), gaps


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
