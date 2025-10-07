"""
Tests for the Gaussian Sleep Sampler package.
"""


import pytest

from gaussian_sleep_sampler import GaussianComponent, GaussianSampler


class TestGaussianComponent:
    """Test the GaussianComponent class."""

    def test_valid_initialization(self) -> None:
        """Test valid component initialization."""
        component = GaussianComponent(name="test", mean=0.0, std=1.0, weight=1.0)
        assert component.name == "test"
        assert component.mean == 0.0
        assert component.std == 1.0
        assert component.weight == 1.0
        assert component.lower_bound is None
        assert component.upper_bound is None

    def test_initialization_with_bounds(self) -> None:
        """Test component initialization with bounds."""
        component = GaussianComponent(
            name="bounded",
            mean=5.0,
            std=2.0,
            weight=0.5,
            lower_bound=0.0,
            upper_bound=10.0,
        )
        assert component.name == "bounded"
        assert component.mean == 5.0
        assert component.std == 2.0
        assert component.weight == 0.5
        assert component.lower_bound == 0.0
        assert component.upper_bound == 10.0

    def test_invalid_std(self) -> None:
        """Test that invalid standard deviation raises ValueError."""
        with pytest.raises(ValueError, match="Standard deviation must be positive"):
            GaussianComponent(name="test", mean=0.0, std=0.0, weight=1.0)

        with pytest.raises(ValueError, match="Standard deviation must be positive"):
            GaussianComponent(name="test", mean=0.0, std=-1.0, weight=1.0)

    def test_invalid_weight(self) -> None:
        """Test that invalid weight raises ValueError."""
        with pytest.raises(ValueError, match="Weight must be positive"):
            GaussianComponent(name="test", mean=0.0, std=1.0, weight=0.0)

        with pytest.raises(ValueError, match="Weight must be positive"):
            GaussianComponent(name="test", mean=0.0, std=1.0, weight=-1.0)

    def test_invalid_bounds(self) -> None:
        """Test that invalid bounds raise ValueError."""
        with pytest.raises(
            ValueError, match="Lower bound must be less than upper bound"
        ):
            GaussianComponent(
                name="test",
                mean=0.0,
                std=1.0,
                weight=1.0,
                lower_bound=5.0,
                upper_bound=2.0,
            )

        with pytest.raises(
            ValueError, match="Lower bound must be less than upper bound"
        ):
            GaussianComponent(
                name="test",
                mean=0.0,
                std=1.0,
                weight=1.0,
                lower_bound=5.0,
                upper_bound=5.0,
            )


class TestGaussianSampler:
    """Test the GaussianSampler class."""

    def test_empty_sampler_initialization(self) -> None:
        """Test creating an empty sampler."""
        sampler = GaussianSampler()
        assert len(sampler.components) == 0

    def test_add_component(self) -> None:
        """Test adding components to the sampler."""
        sampler = GaussianSampler()
        component = GaussianComponent("test", mean=0.0, std=1.0, weight=1.0)
        sampler.add_component(component)

        assert "test" in sampler.components
        stored_component = sampler.components["test"]
        assert stored_component.mean == 0.0
        assert stored_component.std == 1.0
        assert stored_component.weight == 1.0

    def test_sample_from_component(self) -> None:
        """Test sampling from a specific component."""
        sampler = GaussianSampler()
        component = GaussianComponent("test", mean=0.0, std=1.0, weight=1.0)
        sampler.add_component(component)

        sample = sampler.sample_from_component("test")
        assert isinstance(sample, float)

    def test_sample_multiple_from_component(self) -> None:
        """Test sampling multiple values from a specific component."""
        sampler = GaussianSampler()
        component = GaussianComponent("test", mean=0.0, std=1.0, weight=1.0)
        sampler.add_component(component)

        samples = sampler.sample_multiple_from_component("test", 5)
        assert len(samples) == 5
        assert all(isinstance(x, float) for x in samples)

    def test_sample_mixture(self) -> None:
        """Test sampling from the mixture."""
        sampler = GaussianSampler()
        comp1 = GaussianComponent("comp1", mean=0.0, std=1.0, weight=1.0)
        comp2 = GaussianComponent("comp2", mean=10.0, std=1.0, weight=1.0)
        sampler.add_component(comp1)
        sampler.add_component(comp2)

        sample = sampler.sample()
        assert isinstance(sample, float)

    def test_sample_multiple_mixture(self) -> None:
        """Test sampling multiple values from the mixture."""
        sampler = GaussianSampler()
        comp1 = GaussianComponent("comp1", mean=0.0, std=1.0, weight=1.0)
        comp2 = GaussianComponent("comp2", mean=10.0, std=1.0, weight=1.0)
        sampler.add_component(comp1)
        sampler.add_component(comp2)

        samples = sampler.sample_multiple(10)
        assert len(samples) == 10
        assert all(isinstance(x, float) for x in samples)

    def test_weight_normalization(self) -> None:
        """Test that weights are properly normalized."""
        sampler = GaussianSampler()
        comp1 = GaussianComponent("comp1", mean=0.0, std=1.0, weight=2.0)
        comp2 = GaussianComponent("comp2", mean=5.0, std=1.0, weight=8.0)
        sampler.add_component(comp1)
        sampler.add_component(comp2)

        info = sampler.get_mixture_info()
        # Weights should be normalized: 2/(2+8)=0.2, 8/(2+8)=0.8
        comp1_weight = info["comp1"]["normalized_weight"]
        comp2_weight = info["comp2"]["normalized_weight"]
        assert comp1_weight is not None and abs(comp1_weight - 0.2) < 1e-10
        assert comp2_weight is not None and abs(comp2_weight - 0.8) < 1e-10
