"""
Plotting utilities for Gaussian Sleep Sampler.

This module provides functions to visualize the probability distributions
and sample histograms of GaussianSampler objects.
"""

import math
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from .sampler import GaussianSampler


def plot_distribution(
    sampler: GaussianSampler,
    x_range: Optional[Tuple[float, float]] = None,
    n_points: int = 1000,
    n_samples: int = 10000,
    figsize: Tuple[float, float] = (12, 8),
    show_components: bool = True,
    show_samples: bool = True,
    bins: int = 50,
    alpha: float = 0.7,
) -> plt.Figure:
    """
    Plot the probability distribution and sample histogram of a GaussianSampler.
    
    Parameters:
    -----------
    sampler : GaussianSampler
        The sampler to plot
    x_range : tuple of float, optional
        The range (min, max) for the x-axis. If None, automatically determined
    n_points : int
        Number of points to use for the theoretical distribution curve
    n_samples : int
        Number of samples to generate for the histogram
    figsize : tuple of float
        Figure size (width, height) in inches
    show_components : bool
        Whether to show individual component distributions
    show_samples : bool
        Whether to show the sample histogram
    bins : int
        Number of bins for the histogram
    alpha : float
        Transparency for the histogram bars
        
    Returns:
    --------
    matplotlib.figure.Figure
        The matplotlib figure object
    """
    if not sampler.components:
        raise ValueError("Sampler has no components to plot")
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=figsize)
    
    # Determine x-range if not provided
    if x_range is None:
        # Get bounds from all components
        all_bounds = []
        for comp in sampler.components.values():
            if comp.lower_bound is not None:
                all_bounds.append(comp.lower_bound)
            else:
                all_bounds.append(comp.mean - 4 * comp.std)
            
            if comp.upper_bound is not None:
                all_bounds.append(comp.upper_bound)
            else:
                all_bounds.append(comp.mean + 4 * comp.std)
        
        x_min, x_max = min(all_bounds), max(all_bounds)
        # Add some padding
        padding = (x_max - x_min) * 0.1
        x_range = (x_min - padding, x_max + padding)
    
    x = np.linspace(x_range[0], x_range[1], n_points)
    
    # Calculate theoretical mixture distribution
    mixture_pdf = np.zeros(n_points)
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(sampler.components)))
    
    for i, (name, comp) in enumerate(sampler.components.items()):
        # Calculate component PDF
        component_pdf = _gaussian_pdf(x, comp.mean, comp.std)
        
        # Apply bounds (set PDF to 0 outside bounds)
        if comp.lower_bound is not None:
            component_pdf[x < comp.lower_bound] = 0
        if comp.upper_bound is not None:
            component_pdf[x > comp.upper_bound] = 0
        
        # Normalize for bounds (approximate)
        if comp.lower_bound is not None or comp.upper_bound is not None:
            norm_factor = np.trapz(component_pdf, x)
            if norm_factor > 0:
                component_pdf /= norm_factor
        
        # Weight by normalized component weight
        normalized_weight = sampler._normalized_weights[name]
        weighted_component_pdf = component_pdf * normalized_weight
        
        # Add to mixture
        mixture_pdf += weighted_component_pdf
        
        # Plot individual component if requested
        if show_components:
            ax.plot(x, weighted_component_pdf, '--', color=colors[i], 
                   label=f'{name} (weight={normalized_weight:.3f})', linewidth=1.5)
    
    # Plot mixture distribution
    ax.plot(x, mixture_pdf, 'k-', linewidth=2.5, label='Mixture Distribution')
    
    # Generate and plot samples if requested
    if show_samples:
        try:
            samples = sampler.sample_multiple(n_samples)
            ax.hist(samples, bins=bins, density=True, alpha=alpha, 
                   color='lightblue', edgecolor='black', linewidth=0.5,
                   label=f'Samples (n={n_samples})')
        except RuntimeError as e:
            print(f"Warning: Could not generate samples for histogram: {e}")
    
    # Formatting
    ax.set_xlabel('Value', fontsize=12)
    ax.set_ylabel('Probability Density', fontsize=12)
    ax.set_title(f'Gaussian Mixture Distribution\n{len(sampler.components)} components', 
                fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(x_range)
    
    # Add component info as text
    info_text = []
    for name, comp in sampler.components.items():
        bounds_str = ""
        if comp.lower_bound is not None or comp.upper_bound is not None:
            bounds_str = f", bounds=[{comp.lower_bound}, {comp.upper_bound}]"
        info_text.append(f"{name}: μ={comp.mean:.2f}, σ={comp.std:.2f}{bounds_str}")
    
    ax.text(0.02, 0.98, '\n'.join(info_text), transform=ax.transAxes, 
           fontsize=9, verticalalignment='top', 
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    return fig


def plot_component_comparison(
    sampler: GaussianSampler,
    n_samples_per_component: int = 1000,
    figsize: Tuple[float, float] = (12, 6),
    bins: int = 30,
) -> plt.Figure:
    """
    Plot histograms of samples from each component separately.
    
    Parameters:
    -----------
    sampler : GaussianSampler
        The sampler to plot
    n_samples_per_component : int
        Number of samples to generate from each component
    figsize : tuple of float
        Figure size (width, height) in inches
    bins : int
        Number of bins for each histogram
        
    Returns:
    --------
    matplotlib.figure.Figure
        The matplotlib figure object
    """
    if not sampler.components:
        raise ValueError("Sampler has no components to plot")
    
    n_components = len(sampler.components)
    n_cols = min(3, n_components)
    n_rows = math.ceil(n_components / n_cols)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    
    colors = plt.cm.Set3(np.linspace(0, 1, n_components))
    
    for i, (name, comp) in enumerate(sampler.components.items()):
        row, col = divmod(i, n_cols)
        ax = axes[row, col]
        
        try:
            # Sample from individual component
            samples = sampler.sample_multiple_from_component(name, n_samples_per_component)
            
            # Plot histogram
            ax.hist(samples, bins=bins, density=True, alpha=0.7, 
                   color=colors[i], edgecolor='black', linewidth=0.5)
            
            # Add theoretical curve
            x_min, x_max = min(samples), max(samples)
            x_range = x_max - x_min
            x = np.linspace(x_min - 0.1 * x_range, x_max + 0.1 * x_range, 200)
            
            pdf = _gaussian_pdf(x, comp.mean, comp.std)
            
            # Apply bounds
            if comp.lower_bound is not None:
                pdf[x < comp.lower_bound] = 0
            if comp.upper_bound is not None:
                pdf[x > comp.upper_bound] = 0
            
            # Normalize
            if comp.lower_bound is not None or comp.upper_bound is not None:
                norm_factor = np.trapz(pdf, x)
                if norm_factor > 0:
                    pdf /= norm_factor
            
            ax.plot(x, pdf, 'r-', linewidth=2, label='Theoretical')
            
            # Formatting
            bounds_str = ""
            if comp.lower_bound is not None or comp.upper_bound is not None:
                bounds_str = f"\nbounds=[{comp.lower_bound}, {comp.upper_bound}]"
            
            ax.set_title(f'{name}\nμ={comp.mean:.2f}, σ={comp.std:.2f}, w={comp.weight:.2f}{bounds_str}', 
                        fontsize=10)
            ax.set_xlabel('Value', fontsize=9)
            ax.set_ylabel('Density', fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
            
        except RuntimeError as e:
            ax.text(0.5, 0.5, f'Error sampling\nfrom {name}:\n{str(e)}', 
                   transform=ax.transAxes, ha='center', va='center',
                   bbox=dict(boxstyle='round', facecolor='red', alpha=0.1))
            ax.set_title(f'{name} (Error)', fontsize=10)
    
    # Hide unused subplots
    for i in range(n_components, n_rows * n_cols):
        row, col = divmod(i, n_cols)
        axes[row, col].set_visible(False)
    
    plt.suptitle(f'Individual Component Distributions ({n_samples_per_component} samples each)', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def _gaussian_pdf(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    """Calculate Gaussian probability density function."""
    return (1 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mean) / std) ** 2)