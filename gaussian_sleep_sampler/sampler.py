"""
Multimodal Gaussian distribution sampler with configurable bounds.

This module provides the GaussianSampler class for sampling from a mixture of
Gaussian distributions with normalized weights and optional bounds using only
native Python functions.
"""

import math
import random


class GaussianComponent:
    """
    Represents a single component in a Gaussian mixture model.

    Attributes:
        name (str): Name/identifier for this component
        mean (float): The mean of the distribution
        std (float): The standard deviation of the distribution
        weight (float): The weight of this component in the mixture (0-1)
        lower_bound (float | None): Lower bound for sampling
        upper_bound (float | None): Upper bound for sampling
    """

    def __init__(
        self,
        name: str,
        mean: float,
        std: float,
        weight: float = 1.0,
        lower_bound: float | None = None,
        upper_bound: float | None = None,
    ) -> None:
        """
        Initialize a Gaussian mixture component.

        Args:
            name: Name/identifier for this component
            mean: Mean of the distribution
            std: Standard deviation of the distribution (must be positive)
            weight: Weight of this component in the mixture (must be positive)
            lower_bound: Optional lower bound for sampling
            upper_bound: Optional upper bound for sampling

        Raises:
            ValueError: If std <= 0, weight <= 0, or bounds are invalid
        """
        if std <= 0:
            raise ValueError("Standard deviation must be positive")

        if weight <= 0:
            raise ValueError("Weight must be positive")

        if lower_bound is not None and upper_bound is not None:
            if lower_bound >= upper_bound:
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
    """
    A multimodal Gaussian sampler with configurable bounds.

    This class allows sampling from a mixture of Gaussian distributions where
    each component has its own mean, standard deviation, weight, and optional bounds.
    The weights are automatically normalized to sum to 1.
    Uses only native Python functions (random and math modules).
    """

    def __init__(
        self,
        mean: float | None = None,
        std: float | None = None,
        weight: float = 1.0,
        lower_bound: float | None = None,
        upper_bound: float | None = None,
        max_attempts: int = 1000,
    ) -> None:
        """
        Initialize the multimodal Gaussian sampler.

        Args:
            mean: Mean for the initial component (if provided)
            std: Standard deviation for the initial component (if provided)
            weight: Weight for the initial component
            lower_bound: Lower bound for the initial component
            upper_bound: Upper bound for the initial component
            max_attempts: Maximum attempts for bounded sampling

        Raises:
            ValueError: If only one of mean/std is provided or if bounds are invalid
        """
        self.max_attempts = max_attempts
        self.components: dict[str, GaussianComponent] = {}
        self._normalized_weights: dict[str, float] = {}

        # Set up initial component if parameters are provided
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
        """
        Add a named component to the multimodal sampler.

        Args:
            name: Name of the component
            mean: Mean of the Gaussian component
            std: Standard deviation of the component
            weight: Weight of this component in the mixture (will be normalized)
            lower_bound: Optional lower bound for this component
            upper_bound: Optional upper bound for this component

        Raises:
            ValueError: If std <= 0, weight <= 0, or bounds are invalid
        """
        component = GaussianComponent(name, mean, std, weight, lower_bound, upper_bound)
        self.components[name] = component
        self._normalize_weights()

    def remove_component(self, name: str) -> None:
        """
        Remove a named component from the sampler.

        Args:
            name: Name of the component to remove

        Raises:
            KeyError: If the component name doesn't exist
        """
        if name not in self.components:
            raise KeyError(f"Component '{name}' not found")
        del self.components[name]
        self._normalize_weights()

    def list_components(self) -> list[str]:
        """
        Get a list of all component names.

        Returns:
            List of component names
        """
        return list(self.components.keys())

    def get_component_info(self, name: str) -> dict[str, float | None]:
        """
        Get information about a named component.

        Args:
            name: Name of the component

        Returns:
            Dictionary with component parameters

        Raises:
            KeyError: If the component name doesn't exist
        """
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
        """
        Get information about all components in the mixture.

        Returns:
            Dictionary mapping component names to their parameters
        """
        return {name: self.get_component_info(name) for name in self.components}

    def _normalize_weights(self) -> None:
        """
        Normalize the weights of all components to sum to 1.
        """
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
        """
        Generate a sample from a Gaussian distribution using Box-Muller transform.

        This method uses the Box-Muller transformation to convert uniform
        random numbers into Gaussian distributed numbers using only native
        Python functions.

        Args:
            mean: Mean of the distribution
            std: Standard deviation of the distribution

        Returns:
            A single sample from the Gaussian distribution
        """
        # Box-Muller transformation
        u1 = random.random()
        u2 = random.random()

        # Ensure u1 is not zero to avoid log(0)
        while u1 == 0:
            u1 = random.random()

        # Box-Muller formula
        z0 = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

        # Scale and shift to desired distribution
        return mean + std * z0

    def _select_component(self) -> GaussianComponent:
        """
        Select a component based on normalized weights using inverse transform sampling.

        Returns:
            The selected Gaussian component

        Raises:
            ValueError: If no components are available
        """
        if not self.components:
            raise ValueError("No components available for sampling")

        # Generate random number between 0 and 1
        rand = random.random()

        # Use inverse transform sampling to select component
        cumulative_weight = 0.0
        for name, weight in self._normalized_weights.items():
            cumulative_weight += weight
            if rand <= cumulative_weight:
                return self.components[name]

        # Fallback (should not happen with proper normalization)
        return list(self.components.values())[-1]

    def _sample_bounded(self, component: GaussianComponent) -> float:
        """
        Sample from a component with optional bounds using rejection sampling.

        Args:
            component: The component to sample from

        Returns:
            A sample within the specified bounds

        Raises:
            RuntimeError: If max_attempts is exceeded without finding a valid sample
        """
        for _ in range(self.max_attempts):
            sample = self._box_muller_sample(component.mean, component.std)

            # Check bounds
            if component.lower_bound is not None and sample < component.lower_bound:
                continue
            if component.upper_bound is not None and sample > component.upper_bound:
                continue

            return sample

        # If we get here, we couldn't find a sample within bounds
        bounds_str = f"[{component.lower_bound}, {component.upper_bound}]"
        raise RuntimeError(
            f"Could not generate sample within bounds {bounds_str} "
            f"for component '{component.name}' after {self.max_attempts} attempts. "
            f"Consider relaxing bounds or increasing max_attempts."
        )

    def sample(self) -> float:
        """
        Sample a single value from the multimodal distribution.

        Selects a component based on normalized weights and samples from it.

        Returns:
            A sampled value from the mixture distribution

        Raises:
            ValueError: If no components are available
        """
        component = self._select_component()
        return self._sample_bounded(component)

    def sample_from_component(self, name: str) -> float:
        """
        Sample a single value from a specific named component.

        Args:
            name: Name of the component to sample from

        Returns:
            A sampled value from the specified component

        Raises:
            KeyError: If the component name doesn't exist
        """
        if name not in self.components:
            raise KeyError(f"Component '{name}' not found")

        return self._sample_bounded(self.components[name])

    def sample_multiple(self, n: int) -> list[float]:
        """
        Sample multiple values from the multimodal distribution.

        Args:
            n: Number of samples to generate

        Returns:
            List of sampled values from the mixture distribution

        Raises:
            ValueError: If n <= 0 or no components available
        """
        if n <= 0:
            raise ValueError("Number of samples must be positive")

        return [self.sample() for _ in range(n)]

    def sample_multiple_from_component(self, name: str, n: int) -> list[float]:
        """
        Sample multiple values from a specific component.

        Args:
            name: Name of the component to sample from
            n: Number of samples to generate

        Returns:
            List of sampled values from the specified component

        Raises:
            ValueError: If n <= 0
            KeyError: If the component name doesn't exist
        """
        if n <= 0:
            raise ValueError("Number of samples must be positive")

        return [self.sample_from_component(name) for _ in range(n)]

    def get_component_samples(self, n: int) -> dict[str, int]:
        """
        Get the number of samples that would come from each component
        when sampling n times from the mixture.

        Args:
            n: Total number of samples

        Returns:
            Dictionary mapping component names to expected sample counts
        """
        if n <= 0:
            raise ValueError("Number of samples must be positive")

        counts = {}
        for name, weight in self._normalized_weights.items():
            counts[name] = int(round(n * weight))

        # Adjust for rounding errors to ensure total equals n
        total = sum(counts.values())
        if total != n:
            diff = n - total
            # Add or subtract from the component with highest weight
            max_component = max(self._normalized_weights.items(), key=lambda x: x[1])[0]
            counts[max_component] += diff

        return counts

    def __repr__(self) -> str:
        """String representation of the sampler."""
        components_info = []
        for name, weight in self._normalized_weights.items():
            components_info.append(f"{name}({weight:.3f})")

        components_str = ", ".join(components_info) if components_info else "none"

        return (
            f"GaussianSampler(components={len(self.components)}, "
            f"weights=[{components_str}], max_attempts={self.max_attempts})"
        )
