from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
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
