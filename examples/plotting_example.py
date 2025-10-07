#!/usr/bin/env python3
"""
Example demonstrating the plotting utilities for Gaussian Sleep Sampler.

This example shows how to visualize multimodal distributions using the
plotting functions provided in the gaussian_sleep_sampler package.

To run this example, you need to install the plotting dependencies:
    pip install "gaussian-sleep-sampler[plotting]"
    
or install matplotlib and numpy directly:
    pip install matplotlib numpy
"""

from gaussian_sleep_sampler import GaussianSampler, GaussianComponent

try:
    from gaussian_sleep_sampler import plot_distribution, plot_component_comparison
    import matplotlib.pyplot as plt
    PLOTTING_AVAILABLE = True
except ImportError as e:
    print(f"Plotting dependencies not available: {e}")
    print("Install with: pip install matplotlib numpy")
    PLOTTING_AVAILABLE = False


def plot_sleep_patterns() -> None:
    """Demonstrate plotting sleep pattern distributions."""
    if not PLOTTING_AVAILABLE:
        print("Skipping sleep patterns plot - plotting dependencies not available")
        return
    
    print("=== Plotting Sleep Patterns ===")
    
    # Create a realistic sleep pattern sampler
    sleep_sampler = GaussianSampler()
    
    # Add different sleep types with population percentages
    sleep_sampler.add_component(
        GaussianComponent("short_sleeper", mean=6.0, std=0.4, weight=0.25, 
                         lower_bound=4.5, upper_bound=7.0)
    )
    sleep_sampler.add_component(
        GaussianComponent("normal_sleeper", mean=7.5, std=0.5, weight=0.60,
                         lower_bound=6.0, upper_bound=9.0)
    )
    sleep_sampler.add_component(
        GaussianComponent("long_sleeper", mean=9.0, std=0.6, weight=0.15,
                         lower_bound=8.0, upper_bound=11.0)
    )
    
    print(f"Created sleep sampler with {len(sleep_sampler.components)} components")
    
    # Plot the distribution
    fig1 = plot_distribution(
        sleep_sampler,
        n_samples=5000,
        show_components=True,
        show_samples=True,
        figsize=(14, 8)
    )
    fig1.suptitle("Sleep Duration Distribution in Population", fontsize=16, fontweight='bold')
    
    # Plot individual components
    fig2 = plot_component_comparison(
        sleep_sampler,
        n_samples_per_component=2000,
        figsize=(15, 5)
    )
    
    plt.show()
    print("Sleep pattern plots displayed!")


def plot_response_times() -> None:
    """Demonstrate plotting bimodal response time distribution."""
    if not PLOTTING_AVAILABLE:
        print("Skipping response times plot - plotting dependencies not available")
        return
    
    print("\n=== Plotting Response Times ===")
    
    # Create a bimodal response time sampler
    response_sampler = GaussianSampler()
    
    # Fast vs slow response times
    response_sampler.add_component(
        GaussianComponent("fast_response", mean=0.3, std=0.08, weight=0.7,
                         lower_bound=0.1, upper_bound=0.6)
    )
    response_sampler.add_component(
        GaussianComponent("slow_response", mean=1.2, std=0.3, weight=0.3,
                         lower_bound=0.6, upper_bound=2.5)
    )
    
    print(f"Created response time sampler with {len(response_sampler.components)} components")
    
    # Plot with custom settings
    fig = plot_distribution(
        response_sampler,
        x_range=(0, 3),
        n_samples=8000,
        bins=60,
        figsize=(12, 6),
        alpha=0.6
    )
    fig.suptitle("Response Time Distribution (Fast vs Slow Users)", fontsize=16, fontweight='bold')
    
    plt.show()
    print("Response time plot displayed!")


def plot_simple_gaussian() -> None:
    """Demonstrate plotting a simple single-component Gaussian."""
    if not PLOTTING_AVAILABLE:
        print("Skipping simple Gaussian plot - plotting dependencies not available")
        return
    
    print("\n=== Plotting Simple Gaussian ===")
    
    # Create a simple single-component sampler
    simple_sampler = GaussianSampler()
    simple_sampler.add_component(
        GaussianComponent("normal", mean=10.0, std=2.0, weight=1.0,
                         lower_bound=0.0, upper_bound=20.0)
    )
    
    print("Created simple Gaussian sampler")
    
    # Plot with minimal components shown
    fig = plot_distribution(
        simple_sampler,
        n_samples=3000,
        show_components=False,  # Don't show individual components for single component
        bins=40,
        figsize=(10, 6)
    )
    fig.suptitle("Bounded Gaussian Distribution", fontsize=16, fontweight='bold')
    
    plt.show()
    print("Simple Gaussian plot displayed!")


def demonstrate_error_conditions() -> None:
    """Demonstrate how plotting handles edge cases."""
    if not PLOTTING_AVAILABLE:
        print("Skipping error conditions demo - plotting dependencies not available")
        return
    
    print("\n=== Demonstrating Edge Cases ===")
    
    # Create a sampler with tight bounds that might cause sampling issues
    challenging_sampler = GaussianSampler()
    challenging_sampler.add_component(
        GaussianComponent("very_tight", mean=5.0, std=2.0, weight=0.5,
                         lower_bound=4.9, upper_bound=5.1)  # Very tight bounds
    )
    challenging_sampler.add_component(
        GaussianComponent("normal_range", mean=10.0, std=1.0, weight=0.5,
                         lower_bound=7.0, upper_bound=13.0)
    )
    
    try:
        fig = plot_distribution(
            challenging_sampler,
            n_samples=1000,  # Fewer samples to avoid long wait times
            figsize=(12, 6)
        )
        fig.suptitle("Distribution with Challenging Bounds", fontsize=16, fontweight='bold')
        plt.show()
        print("Successfully plotted challenging distribution!")
    except Exception as e:
        print(f"Encountered expected challenge: {e}")


if __name__ == "__main__":
    print("Gaussian Sleep Sampler - Plotting Examples")
    print("=" * 50)
    
    if not PLOTTING_AVAILABLE:
        print("\nPlotting functionality requires matplotlib and numpy.")
        print("Install with: pip install matplotlib numpy")
        print("Or install with optional dependencies: pip install 'gaussian-sleep-sampler[plotting]'")
    else:
        plot_sleep_patterns()
        plot_response_times() 
        plot_simple_gaussian()
        demonstrate_error_conditions()
        
        print("\n" + "=" * 50)
        print("All plotting examples completed!")
        print("Close the plot windows to exit.")