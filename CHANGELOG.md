# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2025-10-06

### Added
- Initial release of Gaussian Sleep Sampler
- `GaussianSampler` class for sampling from Gaussian distributions
- Support for multiple named distributions with individual parameters
- Configurable upper and lower bounds for sampling using rejection sampling
- Pure Python implementation using Box-Muller transformation
- Comprehensive type hints throughout the codebase
- Full test suite with pytest
- Documentation and examples
- Development tooling (black, flake8, mypy, pre-commit)
- CI/CD pipeline with GitHub Actions
- PEP 621 compliant package configuration

### Features
- Sample from single or multiple Gaussian distributions
- Configure mean and standard deviation for each distribution
- Set hard upper and lower bounds on sampling
- Batch sampling capabilities
- Dynamic distribution management (add/remove distributions)
- Statistical validation of sampling accuracy
- Comprehensive error handling and validation

[Unreleased]: https://github.com/yourusername/gaussian-sleep-sampler/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/yourusername/gaussian-sleep-sampler/releases/tag/v0.1.0
