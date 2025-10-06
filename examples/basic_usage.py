#!/usr/bin/env python3
"""Basic usage examples for gaussian_sleep_sampler."""

from gaussian_sleep_sampler import GaussianSampler


def basic_example() -> None:
    """Single component sampling."""
    print("=== Basic Example ===")

    sampler = GaussianSampler(mean=2.5, std=0.8, lower_bound=1.0, upper_bound=4.0)
    print(f"Sampler: {sampler}")

    samples = sampler.sample_multiple(5)
    print(f"Samples: {[round(x, 2) for x in samples]}")


def multimodal_example() -> None:
    """Multimodal sampling."""
    print("\n=== Multimodal Example ===")

    sampler = GaussianSampler()
    sampler.add_component(
        "short", mean=6.5, std=0.5, weight=0.3, lower_bound=5.0, upper_bound=7.5
    )
    sampler.add_component(
        "normal", mean=8.0, std=0.8, weight=0.5, lower_bound=6.5, upper_bound=9.5
    )
    sampler.add_component(
        "long", mean=9.5, std=0.6, weight=0.2, lower_bound=8.0, upper_bound=11.0
    )

    print(f"Components: {sampler.list_components()}")
    samples = sampler.sample_multiple(10)
    print(f"Sleep hours: {[round(x, 1) for x in samples]}")


def component_sampling() -> None:
    """Sample from specific components."""
    print("\n=== Component Sampling ===")

    sampler = GaussianSampler()
    sampler.add_component(
        "fast", mean=0.5, std=0.1, weight=0.7, lower_bound=0.2, upper_bound=0.8
    )
    sampler.add_component(
        "slow", mean=2.0, std=0.4, weight=0.3, lower_bound=1.0, upper_bound=3.0
    )

    fast_samples = sampler.sample_multiple_from_component("fast", 3)
    slow_samples = sampler.sample_multiple_from_component("slow", 3)

    print(f"Fast: {[round(x, 2) for x in fast_samples]}")
    print(f"Slow: {[round(x, 2) for x in slow_samples]}")


if __name__ == "__main__":
    basic_example()
    multimodal_example()
    component_sampling()
    print("\nDone!")
