# Gaussian Sleep Sampler

A Python package for sampling from Gaussian distributions with configurable bounds using only native Python functions.

## Features

- Sample from one or more Gaussian distributions
- Configurable mean and standard deviation for each distribution
- Hard upper and lower bounds on sampling
- Pure Python implementation (no external dependencies)
- Type hints and comprehensive documentation
- Full test coverage

## Installation

```bash
pip install gaussian-sleep-sampler
```

## Quick Start

```python
from gaussian_sleep_sampler import GaussianSampler

# Create a sampler with a single distribution
sampler = GaussianSampler(mean=0.0, std=1.0, lower_bound=-2.0, upper_bound=2.0)

# Sample a single value
value = sampler.sample()
print(f"Sampled value: {value}")

# Sample multiple values
values = sampler.sample_multiple(10)
print(f"Sampled values: {values}")

# Create a multi-distribution sampler
multi_sampler = GaussianSampler()
multi_sampler.add_distribution("fast", mean=1.0, std=0.5, lower_bound=0.5, upper_bound=2.0)
multi_sampler.add_distribution("slow", mean=5.0, std=1.0, lower_bound=3.0, upper_bound=8.0)

# Sample from a specific distribution
fast_value = multi_sampler.sample_from("fast")
slow_value = multi_sampler.sample_from("slow")

# Sample from all distributions
all_values = multi_sampler.sample_all()
```

## API Reference

### GaussianSampler

The main class for sampling from Gaussian distributions.

#### Constructor

```python
GaussianSampler(mean=None, std=None, lower_bound=None, upper_bound=None, max_attempts=1000)
```

**Parameters:**
- `mean` (float, optional): Mean of the default distribution
- `std` (float, optional): Standard deviation of the default distribution
- `lower_bound` (float, optional): Lower bound for sampling
- `upper_bound` (float, optional): Upper bound for sampling
- `max_attempts` (int): Maximum attempts for bounded sampling (default: 1000)

#### Methods

##### `add_distribution(name, mean, std, lower_bound=None, upper_bound=None)`

Add a named distribution to the sampler.

**Parameters:**
- `name` (str): Name of the distribution
- `mean` (float): Mean of the distribution
- `std` (float): Standard deviation of the distribution
- `lower_bound` (float, optional): Lower bound for this distribution
- `upper_bound` (float, optional): Upper bound for this distribution

##### `sample()`

Sample a single value from the default distribution.

**Returns:** `float` - A sampled value

##### `sample_from(name)`

Sample a single value from a named distribution.

**Parameters:**
- `name` (str): Name of the distribution to sample from

**Returns:** `float` - A sampled value

##### `sample_multiple(n)`

Sample multiple values from the default distribution.

**Parameters:**
- `n` (int): Number of values to sample

**Returns:** `list[float]` - List of sampled values

##### `sample_all()`

Sample one value from each distribution.

**Returns:** `dict[str, float]` - Dictionary mapping distribution names to sampled values

## Examples

### Basic Usage

```python
from gaussian_sleep_sampler import GaussianSampler

# Simple sampler with bounds
sampler = GaussianSampler(mean=2.5, std=0.8, lower_bound=1.0, upper_bound=4.0)

# Generate some samples
for i in range(5):
    value = sampler.sample()
    print(f"Sample {i+1}: {value:.2f}")
```

### Multiple Distributions

```python
from gaussian_sleep_sampler import GaussianSampler

# Create sampler for different sleep patterns
sleep_sampler = GaussianSampler()

# Add different sleep duration distributions
sleep_sampler.add_distribution("weekend", mean=9.0, std=1.0, lower_bound=7.0, upper_bound=12.0)
sleep_sampler.add_distribution("weekday", mean=7.5, std=0.5, lower_bound=6.0, upper_bound=9.0)
sleep_sampler.add_distribution("nap", mean=0.5, std=0.2, lower_bound=0.1, upper_bound=2.0)

# Sample from each
weekend_sleep = sleep_sampler.sample_from("weekend")
weekday_sleep = sleep_sampler.sample_from("weekday")
nap_duration = sleep_sampler.sample_from("nap")

print(f"Weekend sleep: {weekend_sleep:.1f} hours")
print(f"Weekday sleep: {weekday_sleep:.1f} hours")
print(f"Nap duration: {nap_duration:.1f} hours")
```

## License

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
