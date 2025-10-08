# Gaussian Sleep Sampler

A Python package for sampling from multimodal Gaussian distributions with configurable bounds and normalized weights using only native Python functions.

## Features

- **Multimodal sampling**: Sample from mixtures of Gaussian distributions
- **Normalized weights**: Component weights automatically normalized to sum to 1
- **Configurable parameters**: Mean, standard deviation, and weight for each component
- **Bounded sampling**: Hard upper and lower bounds with rejection sampling
- **Pure Python**: No external dependencies, uses only native Python functions
- **Type hints**: Full type annotation support for Python 3.10+
- **Comprehensive API**: Easy component management and mixture analysis

## Installation

```bash
pip install gaussian-sleep-sampler
```

### Optional Dependencies

For plotting functionality, install with plotting dependencies:

```bash
pip install "gaussian-sleep-sampler[plotting]"
```

For development (testing, linting, type checking), install with dev dependencies:

```bash
pip install "gaussian-sleep-sampler[dev]"
```

For both plotting and development dependencies:

```bash
pip install "gaussian-sleep-sampler[dev,plotting]"
```

For local development (editable install):

```bash
pip install -e ".[dev,plotting]"
```

Or install the plotting dependencies separately:

```bash
pip install matplotlib numpy
```

## Quick Start

```python
from gaussian_sleep_sampler import GaussianSampler, GaussianComponent

# Create a multimodal sampler
sampler = GaussianSampler()

# Add components with different weights (automatically normalized)
sampler.add_component(GaussianComponent("low", mean=2.0, std=0.5, weight=0.3))
sampler.add_component(GaussianComponent("high", mean=8.0, std=1.0, weight=0.7))

# Sample from the mixture (selects components based on normalized weights)
value = sampler.sample()
print(f"Sampled value: {value}")

# Sample multiple values from the mixture
values = sampler.sample_multiple(10)
print(f"Sampled values: {values}")

# Sample from a specific component
low_value = sampler.sample_from_component("low")
high_value = sampler.sample_from_component("high")

# Get mixture information
mixture_info = sampler.get_mixture_info()
print(f"Mixture components: {mixture_info}")
```

## API Reference

### GaussianComponent

A dataclass representing a component in a Gaussian mixture model.

#### Constructor

```python
GaussianComponent(name, mean, std, weight=1.0, lower_bound=None, upper_bound=None)
```

**Parameters:**
- `name` (str): Name of the component
- `mean` (float): Mean of the Gaussian component
- `std` (float): Standard deviation of the component (must be positive)
- `weight` (float): Weight of this component (must be positive, default: 1.0)
- `lower_bound` (float, optional): Lower bound for this component
- `upper_bound` (float, optional): Upper bound for this component

### GaussianSampler

The main class for multimodal Gaussian sampling.

#### GaussianSampler Constructor

```python
GaussianSampler(gaussian_distribution=None, max_attempts=1000)
```

**Parameters:**
- `gaussian_distribution` (GaussianComponent | list[GaussianComponent], optional): Initial component(s) to add to the sampler
- `max_attempts` (int): Maximum attempts for bounded sampling (default: 1000)

#### Methods

##### `add_component(component)`

Add a GaussianComponent to the multimodal sampler.

**Parameters:**
- `component` (GaussianComponent): The GaussianComponent to add to the sampler

##### `sample()`

Sample a single value from the multimodal distribution.

**Returns:** `float` - A sampled value from the mixture

##### `sample_from_component(name)`

Sample a single value from a specific component.

**Parameters:**
- `name` (str): Name of the component to sample from

**Returns:** `float` - A sampled value from the specified component

##### `sample_multiple(n)`

Sample multiple values from the multimodal distribution.

**Parameters:**
- `n` (int): Number of values to sample

**Returns:** `list[float]` - List of sampled values from the mixture

##### `get_mixture_info()`

Get information about all components in the mixture.

**Returns:** `dict[str, dict[str, float | None]]` - Component information with normalized weights

##### `get_component_samples(n)`

Get expected number of samples from each component.

**Parameters:**
- `n` (int): Total number of samples

**Returns:** `dict[str, int]` - Expected sample count per component

## Plotting Functions (Optional)

These functions are available when matplotlib and numpy are installed.

### `plot_distribution(sampler, ...)`

Plot the probability distribution and sample histogram of a GaussianSampler.

**Parameters:**
- `sampler` (GaussianSampler): The sampler to plot
- `x_range` (tuple, optional): The range (min, max) for the x-axis
- `n_points` (int): Number of points for the theoretical curve (default: 1000)
- `n_samples` (int): Number of samples for the histogram (default: 10000)
- `figsize` (tuple): Figure size (width, height) in inches (default: (12, 8))
- `show_components` (bool): Whether to show individual components (default: True)
- `show_samples` (bool): Whether to show the sample histogram (default: True)
- `bins` (int): Number of bins for the histogram (default: 50)
- `alpha` (float): Transparency for histogram bars (default: 0.7)

**Returns:** `matplotlib.figure.Figure` - The matplotlib figure object

### `plot_component_comparison(sampler, ...)`

Plot histograms of samples from each component separately.

**Parameters:**
- `sampler` (GaussianSampler): The sampler to plot
- `n_samples_per_component` (int): Number of samples per component (default: 1000)
- `figsize` (tuple): Figure size (width, height) in inches (default: (12, 6))
- `bins` (int): Number of bins for each histogram (default: 30)

**Returns:** `matplotlib.figure.Figure` - The matplotlib figure object

## Examples

### Basic Multimodal Sampling

```python
from gaussian_sleep_sampler import GaussianSampler, GaussianComponent

# Create a bimodal sampler (two peaks)
sampler = GaussianSampler()
sampler.add_component(GaussianComponent("low", mean=2.0, std=0.5, weight=0.3))   # 30% of samples
sampler.add_component(GaussianComponent("high", mean=8.0, std=1.0, weight=0.7))  # 70% of samples

# Sample from the mixture
samples = sampler.sample_multiple(10)
print(f"Samples: {samples}")

# Check normalized weights
info = sampler.get_mixture_info()
for name, data in info.items():
    print(f"{name}: normalized_weight={data['normalized_weight']:.3f}")
```

### Sleep Pattern Modeling

```python
from gaussian_sleep_sampler import GaussianSampler, GaussianComponent

# Model population sleep patterns as multimodal distribution
sleep_sampler = GaussianSampler()

# Add different sleep types with population percentages
sleep_sampler.add_component(GaussianComponent("short_sleeper", mean=6.5, std=0.3, weight=0.4,
                                             lower_bound=5.5, upper_bound=7.0))
sleep_sampler.add_component(GaussianComponent("normal_sleeper", mean=7.5, std=0.4, weight=0.5,
                                             lower_bound=6.5, upper_bound=8.5))
sleep_sampler.add_component(GaussianComponent("long_sleeper", mean=9.0, std=0.5, weight=0.1,
                                             lower_bound=8.0, upper_bound=10.5))

# Sample sleep durations
for day in ["Mon", "Tue", "Wed", "Thu", "Fri"]:
    duration = sleep_sampler.sample()
    print(f"{day}: {duration:.1f} hours")

# Show expected distribution
counts = sleep_sampler.get_component_samples(100)
print(f"Per 100 people: {counts}")
```

### Plotting (Optional)

If you have matplotlib and numpy installed, you can visualize your distributions:

```python
from gaussian_sleep_sampler import GaussianSampler, GaussianComponent, plot_distribution

# Create a multimodal sampler
sampler = GaussianSampler()
sampler.add_component(GaussianComponent("mode1", mean=2.0, std=0.5, weight=0.3))
sampler.add_component(GaussianComponent("mode2", mean=6.0, std=0.8, weight=0.7))

# Plot the distribution with samples and theoretical curves
fig = plot_distribution(sampler, n_samples=5000, show_components=True)
plt.show()

# Plot individual component comparisons
from gaussian_sleep_sampler import plot_component_comparison
fig2 = plot_component_comparison(sampler, n_samples_per_component=2000)
plt.show()
```## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## Development

This package uses modern Python development practices with automatic formatting and linting.

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/gaussian-sleep-sampler.git
cd gaussian-sleep-sampler

# Install in development mode with dev dependencies
pip install -e ".[dev]"

# Install pre-commit hooks for automatic formatting/linting
pre-commit install
```

### Tools

- **Ruff**: Used for both linting and formatting (replaces black + flake8)
- **MyPy**: Type checking
- **Pre-commit**: Automatic code quality checks on commit

### Usage

```bash
# Run tests
pytest

# Run the example
python examples/basic_usage.py

# Manual formatting/linting (automatically run on commit)
ruff format .
ruff check --fix .
```

The pre-commit hooks will automatically format and lint your code when you commit. If you're using VS Code, the provided settings will format and fix issues on save.
