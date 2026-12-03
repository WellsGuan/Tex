from abc import ABC, abstractmethod
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.special import erf

from utilities import forecast_result


class EnsembleUpdate(ABC):
    def reset(self, *, seed=None):
        return self

    def __call__(self, data, M=None):
        data = np.asarray(data, dtype=float)
        if data.ndim != 1 or data.size < 2 or not np.isfinite(data).all():
            raise ValueError("data must contain finite forecast particles followed by one observation")
        M = data.size - 1 if M is None else M
        if not isinstance(M, (int, np.integer)) or isinstance(M, (bool, np.bool_)) or M < 1:
            raise ValueError("M must be a positive integer")
        if data.shape != (M + 1,):
            raise ValueError("data must have shape (M + 1,)")

        updated = np.asarray(self._update(data.copy()), dtype=float)
        if updated.shape != (M,) or not np.isfinite(updated).all():
            raise ValueError("an update must return a finite array of shape (M,)")
        return updated.copy()

    @abstractmethod
    def _update(self, data):
        raise NotImplementedError("Implement the update using data[:-1] and data[-1]")


class OptimalAffineUpdate(EnsembleUpdate):
    def __init__(self, mu_r=0.0, *, observation="log_squared", epsilon=1e-12, seed=None):
        if not np.isscalar(mu_r) or not np.isfinite(mu_r):
            raise ValueError("mu_r must be a finite number")
        if observation not in {"squared", "log_squared", "log_squared_gaussian"}:
            raise ValueError("unknown affine observation model")
        if not np.isscalar(epsilon) or not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be a positive finite number")
        if seed is not None and (
            not isinstance(seed, (int, np.integer))
            or isinstance(seed, (bool, np.bool_))
            or seed < 0
        ):
            raise ValueError("seed must be None or a nonnegative integer")
        self.mu_r = float(mu_r)
        self.observation = observation
        self.epsilon = float(epsilon)
        self.seed = seed
        self.reset()

    def reset(self, *, seed=None):
        update_seed = self.seed if self.seed is not None else seed
        self.rng = np.random.default_rng(np.random.SeedSequence(update_seed, spawn_key=(1,)))
        return self

    def _update(self, data):
        H = data[:-1]
        if H.size < 2 or np.ptp(H) == 0:
            return H
        centered_return = data[-1] - self.mu_r
        Z = self.rng.standard_normal(H.size)
        if self.observation == "squared":
            y = centered_return**2
            Y = np.exp(H) * Z**2
        else:
            y = 2 * np.log(max(abs(centered_return), np.sqrt(self.epsilon)))
            if self.observation == "log_squared":
                Y = H + 2 * np.log(np.maximum(np.abs(Z), np.finfo(float).tiny))
            else:
                Y = H - np.euler_gamma - np.log(2) + np.pi / np.sqrt(2) * Z
        H_centered = H - H.mean()
        Y_centered = Y - Y.mean()
        denominator = np.dot(Y_centered, Y_centered)
        if denominator == 0:
            return H
        gain = np.dot(H_centered, Y_centered) / denominator
        return H + gain * (y - Y)


class ResamplingUpdate(EnsembleUpdate):
    def __init__(self, mu_r=0.0, *, epsilon=1e-12, seed=None):
        if not np.isscalar(mu_r) or not np.isfinite(mu_r):
            raise ValueError("mu_r must be a finite number")
        if not np.isscalar(epsilon) or not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be a positive finite number")
        if seed is not None and (
            not isinstance(seed, (int, np.integer))
            or isinstance(seed, (bool, np.bool_))
            or seed < 0
        ):
            raise ValueError("seed must be None or a nonnegative integer")
        self.mu_r = float(mu_r)
        self.epsilon = float(epsilon)
        self.seed = seed
        self.reset()

    def reset(self, *, seed=None):
        update_seed = self.seed if self.seed is not None else seed
        self.rng = np.random.default_rng(np.random.SeedSequence(update_seed, spawn_key=(2,)))
        return self

    def _update(self, data):
        h = np.sort(data[:-1])
        if h.size == 1 or np.ptp(h) == 0:
            return h
        y = 2 * np.log(max(abs(data[-1] - self.mu_r), np.sqrt(self.epsilon)))
        with np.errstate(over="ignore"):
            log_weights = -0.5 * h - 0.5 * np.exp(y - h)
        if not np.isfinite(log_weights).any():
            raise ValueError("observation likelihoods exceed the supported numerical range")
        weights = np.exp(log_weights - np.max(log_weights))
        weights /= weights.sum()
        cumulative = np.cumsum(weights[::-1])
        cumulative /= cumulative[-1]
        Z = self.rng.standard_normal(h.size)
        v = np.clip(erf(np.abs(Z) / np.sqrt(2)), np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
        j = np.searchsorted(cumulative, v, side="left")
        return h[h.size - 1 - j]


class GeneralizedInverseUpdate(EnsembleUpdate):
    def _update(self, data):
        raise NotImplementedError("Implement the conditional-noise generalized-inverse update here")


class RegularizedKernelUpdate(EnsembleUpdate):
    def __init__(self, mu_r=0.0, q=1.0, *, bandwidth=None, grid_size=129,
                 tail_log_drop=32.0, epsilon=1e-12, seed=None):
        if not all(np.isscalar(v) and np.isfinite(v) for v in (mu_r, q, tail_log_drop, epsilon)):
            raise ValueError("kernel parameters must be finite numbers")
        if q <= 0 or epsilon <= 0 or tail_log_drop < 16:
            raise ValueError("require q > 0, epsilon > 0 and tail_log_drop >= 16")
        if bandwidth is not None and (not np.isscalar(bandwidth) or not np.isfinite(bandwidth) or bandwidth <= 0):
            raise ValueError("bandwidth must be None or a positive finite number")
        if (not isinstance(grid_size, (int, np.integer)) or isinstance(grid_size, (bool, np.bool_))
                or grid_size < 33 or grid_size % 2 == 0):
            raise ValueError("grid_size must be an odd integer of at least 33")
        if seed is not None and (not isinstance(seed, (int, np.integer))
                                 or isinstance(seed, (bool, np.bool_)) or seed < 0):
            raise ValueError("seed must be None or a nonnegative integer")
        self.mu_r = float(mu_r)
        self.q = float(q)
        self.bandwidth = bandwidth
        self.grid_size = int(grid_size)
        self.tail_log_drop = float(tail_log_drop)
        self.epsilon = float(epsilon)
        fractions = np.linspace(-1, 1, self.grid_size)
        self._fractions = fractions * np.abs(fractions)
        self.seed = seed
        self.reset()

    def reset(self, *, seed=None):
        update_seed = self.seed if self.seed is not None else seed
        self.rng = np.random.default_rng(np.random.SeedSequence(update_seed, spawn_key=(3,)))
        return self

    @staticmethod
    def _log_density(points, centers, bandwidth, y):
        z = (points - centers) / bandwidth
        with np.errstate(over="ignore"):
            return -np.logaddexp(0, z) - np.logaddexp(0, -z) - points / 2 - np.exp(y - points) / 2

    def _posterior_representation(self, h, y):
        bandwidth = self.bandwidth
        if bandwidth is None:
            bandwidth = 3 * self.q * np.sqrt(2 * np.pi) / (2 * np.pi**2 * h.size)
        centers, counts = np.unique(h, return_counts=True)
        lower = np.minimum(centers, y)
        upper = np.maximum(centers, y)
        for _ in range(48):
            middle = lower + (upper - lower) / 2
            derivative = np.expm1(np.minimum(y - middle, 700)) / 2 - np.tanh((middle - centers) / (2 * bandwidth)) / bandwidth
            lower = np.where(derivative > 0, middle, lower)
            upper = np.where(derivative > 0, upper, middle)
            if np.all(upper - lower <= 1e-7 * bandwidth + 1e-12):
                break
        modes = lower + (upper - lower) / 2
        peaks = self._log_density(modes, centers, bandwidth, y)
        left_width = np.full(centers.size, min(bandwidth, 2.0))
        right_width = left_width.copy()
        for _ in range(64):
            expand_left = self._log_density(modes - left_width, centers, bandwidth, y) > peaks - self.tail_log_drop
            expand_right = self._log_density(modes + right_width, centers, bandwidth, y) > peaks - self.tail_log_drop
            if not np.any(expand_left | expand_right):
                break
            left_width *= np.where(expand_left, 2, 1)
            right_width *= np.where(expand_right, 2, 1)
        else:
            raise ValueError("could not bracket the regularized posterior tails")
        widths = np.where(self._fractions < 0, left_width[:, None], right_width[:, None])
        knots = modes[:, None] + widths * self._fractions
        log_density = self._log_density(knots, centers[:, None], bandwidth, y) + np.log(counts[:, None])
        maximum = np.max(log_density)
        if not np.isfinite(maximum) or np.any(np.diff(knots, axis=1) <= 0):
            raise ValueError("kernel grid exceeds the supported numerical range")
        density = np.exp(log_density - maximum)
        widths = np.diff(knots, axis=1)
        middle = knots[:, :-1] + widths / 2
        log_middle = self._log_density(middle, centers[:, None], bandwidth, y) + np.log(counts[:, None])
        middle_density = np.exp(log_middle - maximum)
        average = (density[:, :-1] + 4 * middle_density + density[:, 1:]) / 6
        trapezoid = (density[:, :-1] + density[:, 1:]) / 2
        correction = np.divide(average, trapezoid, out=np.zeros_like(average), where=trapezoid > 0)
        left = density[:, :-1] * correction
        right = density[:, 1:] * correction
        slopes = (right - left) / widths
        jumps = np.pad(left, ((0, 0), (0, 1))) - np.pad(right, ((0, 0), (1, 0)))
        slope_jumps = np.diff(np.pad(slopes, ((0, 0), (1, 1))), axis=1)
        order = np.argsort(knots.ravel())
        x, starts = np.unique(knots.ravel()[order], return_index=True)
        jumps = np.add.reduceat(jumps.ravel()[order].astype(np.longdouble), starts)
        slope_jumps = np.add.reduceat(slope_jumps.ravel()[order].astype(np.longdouble), starts)
        centered = x.astype(np.longdouble) - np.median(x)
        slope = np.cumsum(slope_jumps, dtype=np.longdouble)[:-1]
        levels = (np.cumsum(jumps, dtype=np.longdouble)
                  + centered * np.cumsum(slope_jumps, dtype=np.longdouble)
                  - np.cumsum(centered * slope_jumps, dtype=np.longdouble))[:-1]
        cell_left = np.maximum(levels, 0)
        cell_right = np.maximum(levels + slope * np.diff(x), 0)
        mass = (cell_left + cell_right) * np.diff(x) / 2
        cumulative = np.concatenate(([0], np.cumsum(mass, dtype=np.longdouble)))
        if not np.isfinite(cumulative[-1]) or cumulative[-1] <= 0:
            raise ValueError("regularized posterior has no numerically resolved mass")
        cumulative = np.asarray(cumulative / cumulative[-1], dtype=float)
        cumulative[-1] = 1.0
        return x, cumulative, cell_left, cell_right

    def _posterior_cdf(self, h, y):
        x, cumulative, _, _ = self._posterior_representation(h, y)
        return x, cumulative

    @staticmethod
    def _inverse_cdf(x, cumulative, cell_left, cell_right, probability):
        right = np.clip(np.searchsorted(cumulative, probability, side="left"), 1, x.size - 1)
        left = right - 1
        fraction = np.clip((probability - cumulative[left]) / (cumulative[right] - cumulative[left]), 0, 1)
        total = cell_left[left] + cell_right[left]
        a = np.asarray(cell_left[left] / total, dtype=float)
        b = np.asarray(cell_right[left] / total, dtype=float)
        denominator = a + np.sqrt(np.maximum(a * a + (b - a) * fraction, 0))
        position = np.divide(fraction, denominator, out=np.zeros_like(fraction), where=denominator > 0)
        return x[left] + np.clip(position, 0, 1) * (x[right] - x[left])

    def _update(self, data):
        h = data[:-1]
        y = 2 * np.log(max(abs(data[-1] - self.mu_r), np.sqrt(self.epsilon)))
        x, cumulative, cell_left, cell_right = self._posterior_representation(h, y)
        Z = self.rng.standard_normal(h.size)
        v = np.clip(erf(np.abs(Z) / np.sqrt(2)), np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
        probability = np.clip(1 - v, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
        return self._inverse_cdf(x, cumulative, cell_left, cell_right, probability)


optimal_affine_update = OptimalAffineUpdate()
resampling_update = ResamplingUpdate()
generalized_inverse_update = GeneralizedInverseUpdate()


def filter_ensemble(parameter, R, M=256, update_fn=None, *, seed=None, forecast_start=0, cache_dir=None):
    parameter = np.asarray(parameter, dtype=float)
    R = np.asarray(R, dtype=float)
    if parameter.shape != (4,) or not np.isfinite(parameter).all():
        raise ValueError("parameter must be a finite array [mu_r, mu_h, phi, q]")
    mu_r, mu_h, phi, q = parameter
    if abs(phi) >= 1 or q <= 0:
        raise ValueError("require abs(phi) < 1 and q > 0")
    if R.ndim != 1 or R.size == 0 or not np.isfinite(R).all():
        raise ValueError("R must be a finite nonempty one-dimensional observation array")
    if not isinstance(M, (int, np.integer)) or isinstance(M, (bool, np.bool_)) or M < 1:
        raise ValueError("M must be a positive integer")
    if (not isinstance(forecast_start, (int, np.integer)) or isinstance(forecast_start, (bool, np.bool_))
            or not 0 <= forecast_start < R.size):
        raise ValueError("forecast_start must be a valid observation index")
    if update_fn is None:
        update_fn = OptimalAffineUpdate(mu_r=mu_r)
    if not callable(update_fn):
        raise TypeError("update_fn must be a callable update object or function")
    if seed is not None and (not isinstance(seed, (int, np.integer))
                             or isinstance(seed, (bool, np.bool_)) or seed < 0):
        raise ValueError("seed must be None or a nonnegative integer")
    origins = np.arange(forecast_start, R.size)
    cache_path = None
    builtins = (OptimalAffineUpdate, ResamplingUpdate, RegularizedKernelUpdate)
    if cache_dir is not None and seed is not None and type(update_fn) in builtins:
        settings = {name: getattr(update_fn, name) for name in
                    ("mu_r", "q", "observation", "epsilon", "seed", "bandwidth", "grid_size", "tail_log_drop")
                    if hasattr(update_fn, name)}
        settings = {key: value.item() if isinstance(value, np.generic) else value for key, value in settings.items()}
        metadata = {"version": 1, "parameter": parameter.tolist(), "M": int(M), "seed": int(seed),
                    "forecast_start": int(forecast_start), "size": int(R.size),
                    "observations": hashlib.sha256(R.astype("<f8").tobytes()).hexdigest(),
                    "update": type(update_fn).__name__, "settings": settings,
                    "implementation": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        metadata = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
        key = hashlib.sha256(metadata.encode()).hexdigest()
        cache_path = Path(cache_dir) / f"{key}.npz"
        if cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as cached:
                states = cached["states"]
                if (str(cached["metadata"].item()) != metadata or states.shape != (origins.size, M)
                        or not np.isfinite(states).all()):
                    raise ValueError("invalid filtering cache; remove that cache file and recompute")
            return {"states": states, "origins": origins, "cache_hit": True}
    if isinstance(update_fn, EnsembleUpdate):
        update_fn.reset(seed=seed)
    rng = np.random.default_rng(seed)
    H = rng.normal(mu_h, q / np.sqrt(1 - phi**2), size=M)
    states = np.empty((origins.size, M))
    for t, observed_return in enumerate(R):
        H_forecast = mu_h + phi * (H - mu_h) + q * rng.normal(size=M)
        H = np.asarray(update_fn(np.append(H_forecast, observed_return)), dtype=float)
        if H.shape != (M,) or not np.isfinite(H).all():
            raise ValueError("update_fn must return a finite array of shape (M,)")
        H = H.copy()
        if t >= forecast_start:
            states[t-forecast_start] = H
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=cache_path.parent, suffix=".npz", delete=False) as stream:
                temporary = Path(stream.name)
                np.savez_compressed(stream, states=states, metadata=np.array(metadata))
            temporary.replace(cache_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return {"states": states, "origins": origins, "cache_hit": False}


def forecast_from_ensemble(parameter, filtered, n_samples=100, k=1, *, seed=None):
    parameter = np.asarray(parameter, dtype=float)
    if parameter.shape != (4,) or not np.isfinite(parameter).all():
        raise ValueError("parameter must be a finite array [mu_r, mu_h, phi, q]")
    mu_r, mu_h, phi, q = parameter
    if abs(phi) >= 1 or q <= 0:
        raise ValueError("require abs(phi) < 1 and q > 0")
    for name, value in (("n_samples", n_samples), ("k", k)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if seed is not None and (not isinstance(seed, (int, np.integer))
                             or isinstance(seed, (bool, np.bool_)) or seed < 0):
        raise ValueError("seed must be None or a nonnegative integer")
    states = np.asarray(filtered["states"], dtype=float)
    origins = np.asarray(filtered["origins"])
    if (states.ndim != 2 or 0 in states.shape or not np.isfinite(states).all()
            or origins.shape != (states.shape[0],) or not np.issubdtype(origins.dtype, np.integer)
            or np.any(origins < 0) or np.any(np.diff(origins) <= 0)):
        raise ValueError("filtered states must have one finite ensemble for each increasing origin")
    entropy = np.random.SeedSequence(seed).entropy
    predictions = np.empty((n_samples, origins.size, k))
    for j, t in enumerate(origins):
        rng = np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=(4, int(t))))
        paths = rng.choice(states[j], size=n_samples, replace=True)
        for step in range(k):
            paths = mu_h + phi * (paths - mu_h) + q * rng.normal(size=n_samples)
            predictions[:, j, step] = mu_r + np.exp(paths / 2) * rng.normal(size=n_samples)
    return forecast_result(predictions, origins)


def enkf(parameter, R, n_samples=100, k=1, M=256, update_fn=None, *, seed=None, forecast_start=0, cache_dir=None):
    for name, value in (("n_samples", n_samples), ("k", k)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    filtered = filter_ensemble(parameter, R, M=M, update_fn=update_fn, seed=seed,
                               forecast_start=forecast_start, cache_dir=cache_dir)
    result = forecast_from_ensemble(parameter, filtered, n_samples=n_samples, k=k, seed=seed)
    result["filter_cache_hit"] = filtered["cache_hit"]
    return result
