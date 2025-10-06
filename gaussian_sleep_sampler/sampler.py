"""Multimodal Gaussian sampler with automatic weight normalization."""

import math
import random


class GaussianComponent:
    """A component in a Gaussian mixture model."""

    def __init__(
        self,
        name: str,
        mean: float,
        std: float,
        weight: float = 1.0,
        lower_bound: float | None = None,
        upper_bound: float | None = None,
    ) -> None:
        if std <= 0:
            raise ValueError("Standard deviation must be positive")
        if weight <= 0:
            raise ValueError("Weight must be positive")
        if (
            lower_bound is not None
            and upper_bound is not None
            and lower_bound >= upper_bound
        ):
            raise ValueError("Lower bound must be less than upper bound")

        self.name = name
        self.mean = mean
        self.std = std
        self.weight = weight
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound

    def __repr__(self) -> str:
        """String representation of the component."""
        bounds_str = ""
        if self.lower_bound is not None or self.upper_bound is not None:
            bounds_str = f", bounds=[{self.lower_bound}, {self.upper_bound}]"
        return (
            f"GaussianComponent(name='{self.name}', mean={self.mean}, "
            f"std={self.std}, weight={self.weight}{bounds_str})"
        )


class GaussianSampler:
    """Multimodal Gaussian sampler with automatic weight normalization."""

    def __init__(
        self,
        mean: float | None = None,
        std: float | None = None,
        weight: float = 1.0,
        lower_bound: float | None = None,
        upper_bound: float | None = None,
        max_attempts: int = 1000,
    ) -> None:
        self.max_attempts = max_attempts
        self.components: dict[str, GaussianComponent] = {}
        self._normalized_weights: dict[str, float] = {}

        if mean is not None or std is not None:
            if mean is None or std is None:
                raise ValueError("Both mean and std must be provided together")
            self.add_component("default", mean, std, weight, lower_bound, upper_bound)

    def add_component(
        self,
        name: str,
        mean: float,
        std: float,
        weight: float = 1.0,
        lower_bound: float | None = None,
        upper_bound: float | None = None,
    ) -> None:
        """Add a component to the mixture."""
        if name in self.components:
            raise ValueError(f"Component '{name}' already exists")
        component = GaussianComponent(name, mean, std, weight, lower_bound, upper_bound)
        self.components[name] = component
        self._normalize_weights()

    def remove_component(self, name: str) -> None:
        """Remove a component from the mixture."""
        if name not in self.components:
            raise ValueError(f"Component '{name}' does not exist")
        del self.components[name]
        self._normalize_weights()

    def list_components(self) -> list[str]:
        """Get all component names."""
        return list(self.components.keys())

    def get_component_info(self, name: str) -> dict[str, float | None]:
        """Get component information."""
        if name not in self.components:
            raise KeyError(f"Component '{name}' not found")
        component = self.components[name]
        return {
            "mean": component.mean,
            "std": component.std,
            "weight": component.weight,
            "normalized_weight": self._normalized_weights.get(name, 0.0),
            "lower_bound": component.lower_bound,
            "upper_bound": component.upper_bound,
        }

    def get_mixture_info(self) -> dict[str, dict[str, float | None]]:
        """Get information for all components."""
        return {name: self.get_component_info(name) for name in self.components}

    def _normalize_weights(self) -> None:
        """Normalize component weights to sum to 1."""
        if not self.components:
            self._normalized_weights = {}
            return
        total_weight = sum(comp.weight for comp in self.components.values())
        if total_weight == 0:
            raise ValueError("Total weight of all components cannot be zero")
        self._normalized_weights = {
            name: comp.weight / total_weight for name, comp in self.components.items()
        }

    def _box_muller_sample(self, mean: float, std: float) -> float:
        """Generate Gaussian sample using Box-Muller transform."""
        u1, u2 = random.random(), random.random()
        while u1 == 0:  # Avoid log(0)
            u1 = random.random()
        z0 = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return mean + std * z0

    def _select_component(self) -> GaussianComponent:
        """Select component by normalized weights via inverse transform sampling."""
        if not self.components:
            raise ValueError("No components available for sampling")
        rand = random.random()
        cumulative_weight = 0.0
        for name, weight in self._normalized_weights.items():
            cumulative_weight += weight
            if rand <= cumulative_weight:
                return self.components[name]
        return list(self.components.values())[-1]

    def _sample_bounded(self, component: GaussianComponent) -> float:
        """Sample from component with bounds using rejection sampling."""
        for _ in range(self.max_attempts):
            sample = self._box_muller_sample(component.mean, component.std)
            if (component.lower_bound is None or sample >= component.lower_bound) and (
                component.upper_bound is None or sample <= component.upper_bound
            ):
                return sample
        raise RuntimeError(
            f"Could not generate sample within bounds [{component.lower_bound}, {component.upper_bound}] "
            f"for '{component.name}' after {self.max_attempts} attempts"
        )

    def sample(self) -> float:
        """Sample from the mixture distribution."""
        return self._sample_bounded(self._select_component())

    def sample_from_component(self, name: str) -> float:
        """Sample from a specific component."""
        if name not in self.components:
            raise ValueError(f"Component '{name}' does not exist")
        return self._sample_bounded(self.components[name])

    def sample_multiple(self, n: int) -> list[float]:
        """Sample n values from the mixture."""
        if n <= 0:
            raise ValueError("Number of samples must be positive")
        return [self.sample() for _ in range(n)]

    def sample_multiple_from_component(self, name: str, n: int) -> list[float]:
        """Sample n values from a specific component."""
        if n <= 0:
            raise ValueError("Number of samples must be positive")
        return [self.sample_from_component(name) for _ in range(n)]

    def get_component_samples(self, n: int) -> dict[str, int]:
        """Get expected sample counts per component for n samples."""
        if n <= 0:
            raise ValueError("Number of samples must be positive")
        counts = {
            name: int(round(n * weight))
            for name, weight in self._normalized_weights.items()
        }
        # Adjust for rounding to ensure total equals n
        total = sum(counts.values())
        if total != n:
            max_component = max(self._normalized_weights.items(), key=lambda x: x[1])[0]
            counts[max_component] += n - total
        return counts

    def __repr__(self) -> str:
        """String representation."""
        components_str = ", ".join(
            f"{name}({weight:.3f})" for name, weight in self._normalized_weights.items()
        )
        return f"GaussianSampler(components={len(self.components)}, weights=[{components_str}], max_attempts={self.max_attempts})"
