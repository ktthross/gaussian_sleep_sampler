"""
Tests for the plotting module (when dependencies are available).
"""

import pytest

from gaussian_sleep_sampler import GaussianComponent, GaussianSampler

# Test if plotting dependencies are available
try:
    import matplotlib.pyplot as plt
    import numpy as np
    from gaussian_sleep_sampler.plotting import plot_distribution, plot_component_comparison
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False


@pytest.mark.skipif(not PLOTTING_AVAILABLE, reason="Plotting dependencies not available")
class TestPlotting:
    """Test the plotting functionality when dependencies are available."""

    def test_plot_distribution_single_component(self) -> None:
        """Test plotting a single component distribution."""
        sampler = GaussianSampler()
        component = GaussianComponent("test", mean=0.0, std=1.0, weight=1.0)
        sampler.add_component(component)
        
        # Test basic plotting - should not raise an exception
        fig = plot_distribution(sampler, n_samples=100, n_points=50)
        assert fig is not None
        plt.close(fig)

    def test_plot_distribution_multimodal(self) -> None:
        """Test plotting a multimodal distribution."""
        sampler = GaussianSampler()
        comp1 = GaussianComponent("comp1", mean=0.0, std=1.0, weight=0.6)
        comp2 = GaussianComponent("comp2", mean=5.0, std=1.5, weight=0.4)
        sampler.add_component(comp1)
        sampler.add_component(comp2)
        
        # Test multimodal plotting
        fig = plot_distribution(sampler, n_samples=200, show_components=True)
        assert fig is not None
        plt.close(fig)

    def test_plot_distribution_with_bounds(self) -> None:
        """Test plotting with bounded components."""
        sampler = GaussianSampler()
        component = GaussianComponent("bounded", mean=5.0, std=1.0, weight=1.0,
                                    lower_bound=2.0, upper_bound=8.0)
        sampler.add_component(component)
        
        fig = plot_distribution(sampler, n_samples=100)
        assert fig is not None
        plt.close(fig)

    def test_plot_component_comparison(self) -> None:
        """Test plotting component comparison."""
        sampler = GaussianSampler()
        comp1 = GaussianComponent("comp1", mean=2.0, std=0.5, weight=0.7)
        comp2 = GaussianComponent("comp2", mean=6.0, std=1.0, weight=0.3)
        sampler.add_component(comp1)
        sampler.add_component(comp2)
        
        fig = plot_component_comparison(sampler, n_samples_per_component=100)
        assert fig is not None
        plt.close(fig)

    def test_plot_distribution_custom_parameters(self) -> None:
        """Test plotting with custom parameters."""
        sampler = GaussianSampler()
        component = GaussianComponent("test", mean=10.0, std=2.0, weight=1.0)
        sampler.add_component(component)
        
        fig = plot_distribution(
            sampler,
            x_range=(0, 20),
            n_points=100,
            n_samples=50,
            figsize=(8, 6),
            show_components=False,
            show_samples=True,
            bins=20,
            alpha=0.5
        )
        assert fig is not None
        plt.close(fig)

    def test_empty_sampler_raises_error(self) -> None:
        """Test that plotting an empty sampler raises an error."""
        sampler = GaussianSampler()
        
        with pytest.raises(ValueError, match="Sampler has no components to plot"):
            plot_distribution(sampler)
        
        with pytest.raises(ValueError, match="Sampler has no components to plot"):
            plot_component_comparison(sampler)

    def test_plot_without_samples(self) -> None:
        """Test plotting without showing samples."""
        sampler = GaussianSampler()
        component = GaussianComponent("test", mean=0.0, std=1.0, weight=1.0)
        sampler.add_component(component)
        
        fig = plot_distribution(sampler, show_samples=False, n_points=50)
        assert fig is not None
        plt.close(fig)


# Test that import gracefully handles missing dependencies
def test_plotting_import_fallback() -> None:
    """Test that the main package imports work even without plotting dependencies."""
    # This test will always pass since we're importing from the main package
    from gaussian_sleep_sampler import GaussianSampler, GaussianComponent
    
    sampler = GaussianSampler()
    component = GaussianComponent("test", mean=0.0, std=1.0, weight=1.0)
    sampler.add_component(component)
    
    # Basic functionality should work regardless of plotting dependencies
    sample = sampler.sample()
    assert isinstance(sample, float)