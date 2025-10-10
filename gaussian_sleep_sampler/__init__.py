"""
Gaussian Sleep Sampler

A Python package for sampling from Gaussian distributions with configurable bounds.
"""

from .sampler import GaussianComponent, GaussianSampler

# Try to import plotting utilities (optional dependency)
try:
    from .plotting import plot_distribution, plot_component_comparison
    _PLOTTING_AVAILABLE = True
except ImportError:
    _PLOTTING_AVAILABLE = False
    plot_distribution = None
    plot_component_comparison = None

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

__all__ = ["GaussianSampler", "GaussianComponent"]

# Add plotting functions to __all__ if available
if _PLOTTING_AVAILABLE:
    __all__.extend(["plot_distribution", "plot_component_comparison"])
