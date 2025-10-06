#!/usr/bin/env python3
"""
Example usage of the Gaussian Sleep Sampler package.

This script demonstrates various features of the package including:
- Basic sampling from a single distribution
- Multi-distribution sampling with bounds
- Real-world use cases like sleep pattern modeling
"""

from gaussian_sleep_sampler import GaussianSampler


def basic_example() -> None:
    """Demonstrate basic sampling functionality."""
    print("=== Basic Sampling Example ===")

    # Create a simple sampler with bounds
    sampler = GaussianSampler(mean=2.5, std=0.8, lower_bound=1.0, upper_bound=4.0)

    print(f"Sampler: {sampler}")
    print("\nSampling 10 values:")
    for i in range(10):
        value = sampler.sample()
        print(f"  Sample {i + 1}: {value:.3f}")

    # Sample multiple at once
    batch = sampler.sample_multiple(5)
    print(f"\nBatch of 5 samples: {[round(x, 3) for x in batch]}")


def sleep_pattern_example() -> None:
    """Demonstrate modeling different sleep patterns."""
    print("\n=== Sleep Pattern Modeling Example ===")

    # Create sampler for different sleep scenarios
    sleep_sampler = GaussianSampler()

    # Add different sleep duration distributions
    sleep_sampler.add_distribution(
        "weekend", mean=9.0, std=1.0, lower_bound=7.0, upper_bound=12.0
    )
    sleep_sampler.add_distribution(
        "weekday", mean=7.5, std=0.5, lower_bound=6.0, upper_bound=9.0
    )
    sleep_sampler.add_distribution(
        "nap", mean=0.5, std=0.2, lower_bound=0.1, upper_bound=2.0
    )

    print(f"Sleep sampler has distributions: {sleep_sampler.list_distributions()}")

    # Simulate a week of sleep
    print("\nSimulating one week of sleep:")

    # Weekend (2 days)
    for day in ["Saturday", "Sunday"]:
        sleep_hours = sleep_sampler.sample_from("weekend")
        print(f"  {day}: {sleep_hours:.1f} hours")

    # Weekdays (5 days)
    for day in ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]:
        sleep_hours = sleep_sampler.sample_from("weekday")
        nap_hours = sleep_sampler.sample_from("nap")
        total = sleep_hours + nap_hours
        print(
            f"  {day}: {sleep_hours:.1f}h + {nap_hours:.1f}h nap = {total:.1f}h total"
        )

    # Sample all distributions at once
    all_samples = sleep_sampler.sample_all()
    print(f"\nSingle sample from each distribution: {all_samples}")


def environmental_monitoring_example() -> None:
    """Demonstrate environmental sensor simulation."""
    print("\n=== Environmental Monitoring Example ===")

    # Create separate samplers for different measurements
    temp_sampler = GaussianSampler(
        mean=22.0, std=3.0, lower_bound=15.0, upper_bound=30.0
    )

    humidity_sampler = GaussianSampler(
        mean=50.0, std=8.0, lower_bound=30.0, upper_bound=80.0
    )

    # Simulate 24 hours of measurements
    print("Simulating 24 hours of environmental data:")
    print("Hour | Temperature (°C) | Humidity (%)")
    print("-" * 40)

    for hour in range(0, 24, 4):  # Every 4 hours
        temp = temp_sampler.sample()
        humidity = humidity_sampler.sample()
        print(f"{hour:4d} | {temp:13.1f} | {humidity:10.1f}")


def statistics_demonstration() -> None:
    """Show statistical properties of the sampling."""
    print("\n=== Statistical Properties Demo ===")

    sampler = GaussianSampler(mean=100.0, std=15.0)

    # Generate large sample
    n_samples = 10000
    samples = sampler.sample_multiple(n_samples)

    # Calculate statistics
    mean = sum(samples) / len(samples)
    variance = sum((x - mean) ** 2 for x in samples) / (len(samples) - 1)
    std_dev = variance**0.5

    print(f"Generated {n_samples} samples")
    print("Target: mean=100.0, std=15.0")
    print(f"Actual: mean={mean:.2f}, std={std_dev:.2f}")
    print(f"Min value: {min(samples):.2f}")
    print(f"Max value: {max(samples):.2f}")


def bounded_sampling_demo() -> None:
    """Demonstrate the effect of bounds on sampling."""
    print("\n=== Bounded Sampling Demo ===")

    # Same distribution with different bounds
    configs: list[dict[str, str | tuple[float | None, float | None]]] = [
        {"name": "unbounded", "bounds": (None, None)},
        {"name": "loose bounds", "bounds": (-5.0, 5.0)},
        {"name": "tight bounds", "bounds": (-1.0, 1.0)},
        {"name": "shifted bounds", "bounds": (2.0, 4.0)},
    ]

    for config in configs:
        bounds = config["bounds"]
        assert isinstance(bounds, tuple)
        sampler = GaussianSampler(
            mean=0.0,
            std=2.0,
            lower_bound=bounds[0],
            upper_bound=bounds[1],
        )

        samples = sampler.sample_multiple(1000)
        mean_val = sum(samples) / len(samples)
        min_val = min(samples)
        max_val = max(samples)

        name = config["name"]
        assert isinstance(name, str)
        print(
            f"{name:15s}: mean={mean_val:6.2f}, "
            f"range=[{min_val:6.2f}, {max_val:6.2f}]"
        )


def dynamic_distribution_demo() -> None:
    """Show dynamic addition/removal of distributions."""
    print("\n=== Dynamic Distribution Management Demo ===")

    sampler = GaussianSampler()

    print("Starting with empty sampler")
    print(f"Distributions: {sampler.list_distributions()}")

    # Add distributions dynamically
    sampler.add_distribution("morning", mean=7.0, std=0.5)
    sampler.add_distribution("afternoon", mean=12.0, std=1.0)
    sampler.add_distribution("evening", mean=19.0, std=1.5)

    print(f"After adding 3 distributions: {sampler.list_distributions()}")

    # Sample from all
    samples = sampler.sample_all()
    print(f"Samples: {samples}")

    # Remove one and add another
    sampler.remove_distribution("afternoon")
    sampler.add_distribution("night", mean=23.0, std=0.8)

    print(f"After modification: {sampler.list_distributions()}")

    # Show distribution info
    for name in sampler.list_distributions():
        info = sampler.get_distribution_info(name)
        mean_val = info["mean"]
        std_val = info["std"]
        print(f"  {name}: mean={mean_val}, std={std_val}")


if __name__ == "__main__":
    """Run all examples."""
    print("Gaussian Sleep Sampler - Example Usage")
    print("=" * 50)

    basic_example()
    sleep_pattern_example()
    environmental_monitoring_example()
    statistics_demonstration()
    bounded_sampling_demo()
    dynamic_distribution_demo()

    print("\n" + "=" * 50)
    print("Examples completed successfully!")
