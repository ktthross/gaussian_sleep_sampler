"""
Tests for the Gaussian Sleep Sampler package.
"""

import math
import pytest
from typing import List

from gaussian_sleep_sampler import GaussianSampler
from gaussian_sleep_sampler.sampler import GaussianDistribution


class TestGaussianDistribution:
    """Test the GaussianDistribution class."""
    
    def test_valid_initialization(self) -> None:
        """Test valid distribution initialization."""
        dist = GaussianDistribution(mean=0.0, std=1.0)
        assert dist.mean == 0.0
        assert dist.std == 1.0
        assert dist.lower_bound is None
        assert dist.upper_bound is None
    
    def test_initialization_with_bounds(self) -> None:
        """Test distribution initialization with bounds."""
        dist = GaussianDistribution(
            mean=5.0, std=2.0, lower_bound=0.0, upper_bound=10.0
        )
        assert dist.mean == 5.0
        assert dist.std == 2.0
        assert dist.lower_bound == 0.0
        assert dist.upper_bound == 10.0
    
    def test_invalid_std(self) -> None:
        """Test that negative or zero std raises ValueError."""
        with pytest.raises(ValueError, match="Standard deviation must be positive"):
            GaussianDistribution(mean=0.0, std=0.0)
        
        with pytest.raises(ValueError, match="Standard deviation must be positive"):
            GaussianDistribution(mean=0.0, std=-1.0)
    
    def test_invalid_bounds(self) -> None:
        """Test that invalid bounds raise ValueError."""
        with pytest.raises(ValueError, match="Lower bound must be less than upper bound"):
            GaussianDistribution(mean=0.0, std=1.0, lower_bound=5.0, upper_bound=2.0)
        
        with pytest.raises(ValueError, match="Lower bound must be less than upper bound"):
            GaussianDistribution(mean=0.0, std=1.0, lower_bound=5.0, upper_bound=5.0)
    
    def test_repr(self) -> None:
        """Test string representation."""
        dist1 = GaussianDistribution(mean=0.0, std=1.0)
        assert "GaussianDistribution(mean=0.0, std=1.0)" in repr(dist1)
        
        dist2 = GaussianDistribution(mean=2.5, std=0.5, lower_bound=1.0, upper_bound=4.0)
        repr_str = repr(dist2)
        assert "mean=2.5" in repr_str
        assert "std=0.5" in repr_str
        assert "bounds=[1.0, 4.0]" in repr_str


class TestGaussianSampler:
    """Test the GaussianSampler class."""
    
    def test_empty_initialization(self) -> None:
        """Test initialization without parameters."""
        sampler = GaussianSampler()
        assert sampler._default_distribution is None
        assert len(sampler.distributions) == 0
        assert sampler.max_attempts == 1000
    
    def test_initialization_with_default(self) -> None:
        """Test initialization with default distribution."""
        sampler = GaussianSampler(mean=2.0, std=1.5, lower_bound=-1.0, upper_bound=5.0)
        assert sampler._default_distribution is not None
        assert sampler._default_distribution.mean == 2.0
        assert sampler._default_distribution.std == 1.5
        assert sampler._default_distribution.lower_bound == -1.0
        assert sampler._default_distribution.upper_bound == 5.0
    
    def test_partial_default_parameters_error(self) -> None:
        """Test that providing only mean or only std raises error."""
        with pytest.raises(ValueError, match="Both mean and std must be provided together"):
            GaussianSampler(mean=1.0)
        
        with pytest.raises(ValueError, match="Both mean and std must be provided together"):
            GaussianSampler(std=1.0)
    
    def test_add_distribution(self) -> None:
        """Test adding named distributions."""
        sampler = GaussianSampler()
        sampler.add_distribution("test", mean=1.0, std=0.5)
        
        assert "test" in sampler.distributions
        dist = sampler.distributions["test"]
        assert dist.mean == 1.0
        assert dist.std == 0.5
        assert dist.lower_bound is None
        assert dist.upper_bound is None
    
    def test_add_distribution_with_bounds(self) -> None:
        """Test adding distributions with bounds."""
        sampler = GaussianSampler()
        sampler.add_distribution(
            "bounded", mean=3.0, std=1.0, lower_bound=1.0, upper_bound=5.0
        )
        
        dist = sampler.distributions["bounded"]
        assert dist.lower_bound == 1.0
        assert dist.upper_bound == 5.0
    
    def test_remove_distribution(self) -> None:
        """Test removing distributions."""
        sampler = GaussianSampler()
        sampler.add_distribution("temp", mean=0.0, std=1.0)
        assert "temp" in sampler.distributions
        
        sampler.remove_distribution("temp")
        assert "temp" not in sampler.distributions
    
    def test_remove_nonexistent_distribution(self) -> None:
        """Test removing non-existent distribution raises KeyError."""
        sampler = GaussianSampler()
        with pytest.raises(KeyError, match="Distribution 'nonexistent' not found"):
            sampler.remove_distribution("nonexistent")
    
    def test_list_distributions(self) -> None:
        """Test listing distribution names."""
        sampler = GaussianSampler()
        assert sampler.list_distributions() == []
        
        sampler.add_distribution("dist1", mean=0.0, std=1.0)
        sampler.add_distribution("dist2", mean=1.0, std=2.0)
        
        names = sampler.list_distributions()
        assert len(names) == 2
        assert "dist1" in names
        assert "dist2" in names
    
    def test_get_distribution_info(self) -> None:
        """Test getting distribution information."""
        sampler = GaussianSampler()
        sampler.add_distribution(
            "info_test", mean=2.5, std=1.2, lower_bound=0.0, upper_bound=5.0
        )
        
        info = sampler.get_distribution_info("info_test")
        assert info["mean"] == 2.5
        assert info["std"] == 1.2
        assert info["lower_bound"] == 0.0
        assert info["upper_bound"] == 5.0
    
    def test_get_nonexistent_distribution_info(self) -> None:
        """Test getting info for non-existent distribution raises KeyError."""
        sampler = GaussianSampler()
        with pytest.raises(KeyError, match="Distribution 'missing' not found"):
            sampler.get_distribution_info("missing")
    
    def test_sample_without_default(self) -> None:
        """Test sampling without default distribution raises error."""
        sampler = GaussianSampler()
        with pytest.raises(ValueError, match="No default distribution configured"):
            sampler.sample()
    
    def test_sample_with_default(self) -> None:
        """Test sampling with default distribution."""
        sampler = GaussianSampler(mean=0.0, std=1.0)
        
        # Sample multiple times to test consistency
        samples = [sampler.sample() for _ in range(100)]
        assert len(samples) == 100
        assert all(isinstance(s, float) for s in samples)
    
    def test_sample_from(self) -> None:
        """Test sampling from named distribution."""
        sampler = GaussianSampler()
        sampler.add_distribution("test", mean=5.0, std=2.0)
        
        samples = [sampler.sample_from("test") for _ in range(50)]
        assert len(samples) == 50
        assert all(isinstance(s, float) for s in samples)
    
    def test_sample_from_nonexistent(self) -> None:
        """Test sampling from non-existent distribution raises KeyError."""
        sampler = GaussianSampler()
        with pytest.raises(KeyError, match="Distribution 'missing' not found"):
            sampler.sample_from("missing")
    
    def test_sample_multiple(self) -> None:
        """Test sampling multiple values from default distribution."""
        sampler = GaussianSampler(mean=1.0, std=0.5)
        samples = sampler.sample_multiple(10)
        
        assert len(samples) == 10
        assert all(isinstance(s, float) for s in samples)
    
    def test_sample_multiple_invalid_n(self) -> None:
        """Test that invalid n for sample_multiple raises ValueError."""
        sampler = GaussianSampler(mean=0.0, std=1.0)
        
        with pytest.raises(ValueError, match="Number of samples must be positive"):
            sampler.sample_multiple(0)
        
        with pytest.raises(ValueError, match="Number of samples must be positive"):
            sampler.sample_multiple(-5)
    
    def test_sample_multiple_from(self) -> None:
        """Test sampling multiple values from named distribution."""
        sampler = GaussianSampler()
        sampler.add_distribution("multi_test", mean=2.0, std=1.0)
        
        samples = sampler.sample_multiple_from("multi_test", 15)
        assert len(samples) == 15
        assert all(isinstance(s, float) for s in samples)
    
    def test_sample_all(self) -> None:
        """Test sampling from all distributions."""
        sampler = GaussianSampler()
        sampler.add_distribution("dist1", mean=0.0, std=1.0)
        sampler.add_distribution("dist2", mean=5.0, std=2.0)
        
        samples = sampler.sample_all()
        assert len(samples) == 2
        assert "dist1" in samples
        assert "dist2" in samples
        assert isinstance(samples["dist1"], float)
        assert isinstance(samples["dist2"], float)
    
    def test_sample_all_multiple(self) -> None:
        """Test sampling multiple values from all distributions."""
        sampler = GaussianSampler()
        sampler.add_distribution("a", mean=1.0, std=0.5)
        sampler.add_distribution("b", mean=2.0, std=1.0)
        
        samples = sampler.sample_all_multiple(5)
        assert len(samples) == 2
        assert len(samples["a"]) == 5
        assert len(samples["b"]) == 5
    
    def test_bounded_sampling_within_bounds(self) -> None:
        """Test that bounded sampling respects bounds."""
        sampler = GaussianSampler(
            mean=5.0, std=1.0, lower_bound=3.0, upper_bound=7.0
        )
        
        # Sample many times to ensure bounds are respected
        samples = sampler.sample_multiple(100)
        assert all(3.0 <= s <= 7.0 for s in samples)
    
    def test_bounded_sampling_tight_bounds(self) -> None:
        """Test bounded sampling with very tight bounds."""
        sampler = GaussianSampler(
            mean=0.0, std=10.0, lower_bound=-0.1, upper_bound=0.1, max_attempts=10000
        )
        
        # Should still work even with tight bounds (may take more attempts)
        sample = sampler.sample()
        assert -0.1 <= sample <= 0.1
    
    def test_impossible_bounds_raises_error(self) -> None:
        """Test that impossible bounds eventually raise RuntimeError."""
        # Mean=0, std=0.01, but bounds are far from mean - very unlikely to sample within
        sampler = GaussianSampler(
            mean=0.0, std=0.001, lower_bound=100.0, upper_bound=101.0, max_attempts=10
        )
        
        with pytest.raises(RuntimeError, match="Could not generate sample within bounds"):
            sampler.sample()
    
    def test_box_muller_sample_statistics(self) -> None:
        """Test Box-Muller sampling produces approximately correct statistics."""
        sampler = GaussianSampler()
        mean, std = 3.0, 1.5
        
        # Generate a large sample
        samples = [sampler._box_muller_sample(mean, std) for _ in range(10000)]
        
        # Check sample statistics (with reasonable tolerance)
        sample_mean = sum(samples) / len(samples)
        sample_var = sum((x - sample_mean) ** 2 for x in samples) / (len(samples) - 1)
        sample_std = math.sqrt(sample_var)
        
        assert abs(sample_mean - mean) < 0.1
        assert abs(sample_std - std) < 0.1
    
    def test_repr(self) -> None:
        """Test string representation of sampler."""
        sampler = GaussianSampler()
        repr_str = repr(sampler)
        assert "GaussianSampler" in repr_str
        assert "distributions=0" in repr_str
        assert "max_attempts=1000" in repr_str
        
        sampler_with_default = GaussianSampler(mean=1.0, std=2.0)
        repr_with_default = repr(sampler_with_default)
        assert "default=" in repr_with_default


class TestIntegration:
    """Integration tests for the complete package."""
    
    def test_sleep_duration_example(self) -> None:
        """Test a realistic sleep duration sampling scenario."""
        sleep_sampler = GaussianSampler()
        
        # Add different sleep patterns
        sleep_sampler.add_distribution(
            "weekend", mean=9.0, std=1.0, lower_bound=7.0, upper_bound=12.0
        )
        sleep_sampler.add_distribution(
            "weekday", mean=7.5, std=0.5, lower_bound=6.0, upper_bound=9.0
        )
        sleep_sampler.add_distribution(
            "nap", mean=0.5, std=0.2, lower_bound=0.1, upper_bound=2.0
        )
        
        # Sample from each
        weekend_sleep = sleep_sampler.sample_from("weekend")
        weekday_sleep = sleep_sampler.sample_from("weekday")
        nap_duration = sleep_sampler.sample_from("nap")
        
        # Check bounds are respected
        assert 7.0 <= weekend_sleep <= 12.0
        assert 6.0 <= weekday_sleep <= 9.0
        assert 0.1 <= nap_duration <= 2.0
        
        # Sample all at once
        all_sleep = sleep_sampler.sample_all()
        assert len(all_sleep) == 3
        assert "weekend" in all_sleep
        assert "weekday" in all_sleep
        assert "nap" in all_sleep
    
    def test_multiple_samplers(self) -> None:
        """Test using multiple independent samplers."""
        temp_sampler = GaussianSampler(mean=20.0, std=5.0, lower_bound=10.0, upper_bound=30.0)
        humidity_sampler = GaussianSampler(mean=50.0, std=10.0, lower_bound=30.0, upper_bound=70.0)
        
        # Sample environmental data
        temperatures = temp_sampler.sample_multiple(24)  # 24 hours
        humidities = humidity_sampler.sample_multiple(24)
        
        assert len(temperatures) == 24
        assert len(humidities) == 24
        assert all(10.0 <= t <= 30.0 for t in temperatures)
        assert all(30.0 <= h <= 70.0 for h in humidities)
    
    def test_dynamic_distribution_management(self) -> None:
        """Test adding and removing distributions dynamically."""
        sampler = GaussianSampler()
        
        # Start empty
        assert len(sampler.list_distributions()) == 0
        
        # Add some distributions
        sampler.add_distribution("temp1", mean=1.0, std=0.1)
        sampler.add_distribution("temp2", mean=2.0, std=0.2)
        assert len(sampler.list_distributions()) == 2
        
        # Sample from them
        samples1 = sampler.sample_all()
        assert len(samples1) == 2
        
        # Remove one and add another
        sampler.remove_distribution("temp1")
        sampler.add_distribution("temp3", mean=3.0, std=0.3)
        
        # Should still work
        samples2 = sampler.sample_all()
        assert len(samples2) == 2
        assert "temp2" in samples2
        assert "temp3" in samples2
        assert "temp1" not in samples2
