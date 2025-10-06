"""
Gaussian distribution sampler with configurable bounds.

This module provides the GaussianSampler class for sampling from one or more
Gaussian distributions with optional upper and lower bounds using only native
Python functions.
"""

import math
import random
from typing import Dict, List, Optional, Union


class GaussianDistribution:
    """
    Represents a single Gaussian distribution with optional bounds.
    
    Attributes:
        mean (float): The mean of the distribution
        std (float): The standard deviation of the distribution
        lower_bound (Optional[float]): Lower bound for sampling
        upper_bound (Optional[float]): Upper bound for sampling
    """
    
    def __init__(
        self,
        mean: float,
        std: float,
        lower_bound: Optional[float] = None,
        upper_bound: Optional[float] = None,
    ) -> None:
        """
        Initialize a Gaussian distribution.
        
        Args:
            mean: Mean of the distribution
            std: Standard deviation of the distribution (must be positive)
            lower_bound: Optional lower bound for sampling
            upper_bound: Optional upper bound for sampling
            
        Raises:
            ValueError: If std <= 0 or bounds are invalid
        """
        if std <= 0:
            raise ValueError("Standard deviation must be positive")
        
        if lower_bound is not None and upper_bound is not None:
            if lower_bound >= upper_bound:
                raise ValueError("Lower bound must be less than upper bound")
        
        self.mean = mean
        self.std = std
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
    
    def __repr__(self) -> str:
        """String representation of the distribution."""
        bounds_str = ""
        if self.lower_bound is not None or self.upper_bound is not None:
            bounds_str = f", bounds=[{self.lower_bound}, {self.upper_bound}]"
        return f"GaussianDistribution(mean={self.mean}, std={self.std}{bounds_str})"


class GaussianSampler:
    """
    A sampler for Gaussian distributions with configurable bounds.
    
    This class allows sampling from one or more named Gaussian distributions,
    each with their own mean, standard deviation, and optional bounds.
    Uses only native Python functions (random and math modules).
    """
    
    def __init__(
        self,
        mean: Optional[float] = None,
        std: Optional[float] = None,
        lower_bound: Optional[float] = None,
        upper_bound: Optional[float] = None,
        max_attempts: int = 1000,
    ) -> None:
        """
        Initialize the Gaussian sampler.
        
        Args:
            mean: Mean for the default distribution (if provided)
            std: Standard deviation for the default distribution (if provided)
            lower_bound: Lower bound for the default distribution
            upper_bound: Upper bound for the default distribution
            max_attempts: Maximum attempts for bounded sampling
            
        Raises:
            ValueError: If only one of mean/std is provided or if bounds are invalid
        """
        self.max_attempts = max_attempts
        self.distributions: Dict[str, GaussianDistribution] = {}
        self._default_distribution: Optional[GaussianDistribution] = None
        
        # Set up default distribution if parameters are provided
        if mean is not None or std is not None:
            if mean is None or std is None:
                raise ValueError("Both mean and std must be provided together")
            self._default_distribution = GaussianDistribution(
                mean, std, lower_bound, upper_bound
            )
    
    def add_distribution(
        self,
        name: str,
        mean: float,
        std: float,
        lower_bound: Optional[float] = None,
        upper_bound: Optional[float] = None,
    ) -> None:
        """
        Add a named distribution to the sampler.
        
        Args:
            name: Name of the distribution
            mean: Mean of the distribution
            std: Standard deviation of the distribution
            lower_bound: Optional lower bound for this distribution
            upper_bound: Optional upper bound for this distribution
            
        Raises:
            ValueError: If std <= 0 or bounds are invalid
        """
        distribution = GaussianDistribution(mean, std, lower_bound, upper_bound)
        self.distributions[name] = distribution
    
    def remove_distribution(self, name: str) -> None:
        """
        Remove a named distribution from the sampler.
        
        Args:
            name: Name of the distribution to remove
            
        Raises:
            KeyError: If the distribution name doesn't exist
        """
        if name not in self.distributions:
            raise KeyError(f"Distribution '{name}' not found")
        del self.distributions[name]
    
    def list_distributions(self) -> List[str]:
        """
        Get a list of all distribution names.
        
        Returns:
            List of distribution names
        """
        return list(self.distributions.keys())
    
    def get_distribution_info(self, name: str) -> Dict[str, Union[float, None]]:
        """
        Get information about a named distribution.
        
        Args:
            name: Name of the distribution
            
        Returns:
            Dictionary with distribution parameters
            
        Raises:
            KeyError: If the distribution name doesn't exist
        """
        if name not in self.distributions:
            raise KeyError(f"Distribution '{name}' not found")
        
        dist = self.distributions[name]
        return {
            "mean": dist.mean,
            "std": dist.std,
            "lower_bound": dist.lower_bound,
            "upper_bound": dist.upper_bound,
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
    
    def _sample_bounded(self, distribution: GaussianDistribution) -> float:
        """
        Sample from a distribution with optional bounds using rejection sampling.
        
        Args:
            distribution: The distribution to sample from
            
        Returns:
            A sample within the specified bounds
            
        Raises:
            RuntimeError: If max_attempts is exceeded without finding a valid sample
        """
        for _ in range(self.max_attempts):
            sample = self._box_muller_sample(distribution.mean, distribution.std)
            
            # Check bounds
            if distribution.lower_bound is not None and sample < distribution.lower_bound:
                continue
            if distribution.upper_bound is not None and sample > distribution.upper_bound:
                continue
            
            return sample
        
        # If we get here, we couldn't find a sample within bounds
        bounds_str = f"[{distribution.lower_bound}, {distribution.upper_bound}]"
        raise RuntimeError(
            f"Could not generate sample within bounds {bounds_str} "
            f"after {self.max_attempts} attempts. "
            f"Consider relaxing bounds or increasing max_attempts."
        )
    
    def sample(self) -> float:
        """
        Sample a single value from the default distribution.
        
        Returns:
            A sampled value from the default distribution
            
        Raises:
            ValueError: If no default distribution has been configured
        """
        if self._default_distribution is None:
            raise ValueError(
                "No default distribution configured. "
                "Either provide mean/std in constructor or use sample_from() with a named distribution."
            )
        
        return self._sample_bounded(self._default_distribution)
    
    def sample_from(self, name: str) -> float:
        """
        Sample a single value from a named distribution.
        
        Args:
            name: Name of the distribution to sample from
            
        Returns:
            A sampled value from the specified distribution
            
        Raises:
            KeyError: If the distribution name doesn't exist
        """
        if name not in self.distributions:
            raise KeyError(f"Distribution '{name}' not found")
        
        return self._sample_bounded(self.distributions[name])
    
    def sample_multiple(self, n: int) -> List[float]:
        """
        Sample multiple values from the default distribution.
        
        Args:
            n: Number of samples to generate
            
        Returns:
            List of sampled values
            
        Raises:
            ValueError: If n <= 0 or no default distribution configured
        """
        if n <= 0:
            raise ValueError("Number of samples must be positive")
        
        return [self.sample() for _ in range(n)]
    
    def sample_multiple_from(self, name: str, n: int) -> List[float]:
        """
        Sample multiple values from a named distribution.
        
        Args:
            name: Name of the distribution to sample from
            n: Number of samples to generate
            
        Returns:
            List of sampled values
            
        Raises:
            ValueError: If n <= 0
            KeyError: If the distribution name doesn't exist
        """
        if n <= 0:
            raise ValueError("Number of samples must be positive")
        
        return [self.sample_from(name) for _ in range(n)]
    
    def sample_all(self) -> Dict[str, float]:
        """
        Sample one value from each named distribution.
        
        Returns:
            Dictionary mapping distribution names to sampled values
        """
        return {name: self.sample_from(name) for name in self.distributions}
    
    def sample_all_multiple(self, n: int) -> Dict[str, List[float]]:
        """
        Sample multiple values from each named distribution.
        
        Args:
            n: Number of samples per distribution
            
        Returns:
            Dictionary mapping distribution names to lists of sampled values
            
        Raises:
            ValueError: If n <= 0
        """
        if n <= 0:
            raise ValueError("Number of samples must be positive")
        
        return {name: self.sample_multiple_from(name, n) for name in self.distributions}
    
    def __repr__(self) -> str:
        """String representation of the sampler."""
        default_str = ""
        if self._default_distribution:
            default_str = f", default={self._default_distribution}"
        
        return (
            f"GaussianSampler(distributions={len(self.distributions)}"
            f"{default_str}, max_attempts={self.max_attempts})"
        )
