from dataclasses import dataclass, field


@dataclass
class FilterState:
    mean: float
    variance: float
    particles: object = None
    weights: object = None
    kernel: dict = field(default_factory=dict)


class SequentialFilter:
    def __init__(self, params, ensemble_size, rng):
        if ensemble_size < 2:
            raise ValueError("ensemble_size must be at least two")
        self.params = params
        self.ensemble_size = ensemble_size
        self.rng = rng
        self.state = None

    def update(self, observed_return):
        raise NotImplementedError("Implement one prediction and observation update")


class GaussianReplacementFilter(SequentialFilter):
    def update(self, observed_return):
        raise NotImplementedError("Implement Chapter 2 Gaussian replacement recursions")


class EnKFFilter(SequentialFilter):
    def update(self, observed_return):
        raise NotImplementedError("Implement Chapter 2 squared-return EnKF update")


class BootstrapFilter(SequentialFilter):
    def update(self, observed_return):
        raise NotImplementedError("Implement propagation, likelihood weights, and resampling")


class KernelTransportFilter(SequentialFilter):
    def update(self, observed_return):
        raise NotImplementedError("Implement Chapter 3 retained kernels and inverse-noise-CDF sampling")


FILTERS = {
    "gaussian_replacement": GaussianReplacementFilter,
    "enkf": EnKFFilter,
    "bootstrap": BootstrapFilter,
    "kernel_transport": KernelTransportFilter,
}
