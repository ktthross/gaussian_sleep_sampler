#!/usr/bin/env python3
"""
Example demonstrating multimodal Gaussian sampling.
"""

from gaussian_sleep_sampler import GaussianSampler, GaussianComponent


def basic_multimodal_example() -> None:
    """Demonstrate basic multimodal sampling."""
    print("=== Basic Multimodal Sampling ===")

    # Create a multimodal sampler with two components
    sampler = GaussianSampler()

    # Add components: 30% weight around 2.0, 70% weight around 8.0
    sampler.add_component(GaussianComponent("low", mean=2.0, std=0.5, weight=0.3))
    sampler.add_component(GaussianComponent("high", mean=8.0, std=1.0, weight=0.7))

    print(f"Sampler: {sampler}")

    # Show mixture information
    mixture_info = sampler.get_mixture_info()
    print("\nMixture components:")
    for name, info in mixture_info.items():
        print(
            f"  {name}: mean={info['mean']}, std={info['std']}, "
            f"weight={info['weight']}, normalized={info['normalized_weight']:.3f}"
        )

    # Generate samples
    samples = sampler.sample_multiple(10)
    print(f"\nSample values: {[round(x, 2) for x in samples]}")


def sleep_pattern_multimodal() -> None:
    """Model sleep patterns as multimodal distribution."""
    print("\n=== Sleep Pattern Multimodal Example ===")

    # Create sleep duration sampler
    # 40% short sleepers (6-7h), 50% normal (7-8h), 10% long sleepers (8-10h)
    sleep_sampler = GaussianSampler()

    sleep_sampler.add_component(
        GaussianComponent("short_sleeper", mean=6.5, std=0.3, weight=0.4, lower_bound=5.5, upper_bound=7.0)
    )
    sleep_sampler.add_component(
        GaussianComponent("normal_sleeper", mean=7.5, std=0.4, weight=0.5, lower_bound=6.5, upper_bound=8.5)
    )
    sleep_sampler.add_component(
        GaussianComponent("long_sleeper", mean=9.0, std=0.5, weight=0.1, lower_bound=8.0, upper_bound=10.5)
    )

    print(f"Sleep sampler: {sleep_sampler}")

    # Simulate a week of sleep
    print("\nSimulated sleep durations:")
    for day in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]:
        duration = sleep_sampler.sample()
        print(f"  {day}: {duration:.1f} hours")

    # Show expected distribution over 100 people
    expected_counts = sleep_sampler.get_component_samples(100)
    print(f"\nExpected distribution per 100 people: {expected_counts}")


def bimodal_with_bounds() -> None:
    """Demonstrate bimodal distribution with bounds."""
    print("\n=== Bimodal Distribution with Bounds ===")

    # Create a bimodal distribution representing "fast" vs "slow" response times
    response_sampler = GaussianSampler()

    # 60% fast responses around 0.5 seconds, 40% slow around 2.0 seconds
    response_sampler.add_component(
        GaussianComponent("fast", mean=0.5, std=0.1, weight=0.6, lower_bound=0.2, upper_bound=0.8)
    )
    response_sampler.add_component(
        GaussianComponent("slow", mean=2.0, std=0.3, weight=0.4, lower_bound=1.2, upper_bound=3.0)
    )

    print(f"Response time sampler: {response_sampler}")

    # Generate response times
    response_times = response_sampler.sample_multiple(20)
    print(f"\nResponse times (seconds): {[round(x, 2) for x in response_times]}")

    # Sample from individual components
    print("\nSampling from individual components:")
    fast_samples = response_sampler.sample_multiple_from_component("fast", 5)
    slow_samples = response_sampler.sample_multiple_from_component("slow", 5)

    print(f"Fast component: {[round(x, 2) for x in fast_samples]}")
    print(f"Slow component: {[round(x, 2) for x in slow_samples]}")


if __name__ == "__main__":
    print("Multimodal Gaussian Sampler Examples")
    print("=" * 50)

    basic_multimodal_example()
    sleep_pattern_multimodal()
    bimodal_with_bounds()

    print("\n" + "=" * 50)
    print("Examples completed successfully!")
