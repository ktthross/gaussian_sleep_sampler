.PHONY: help install install-dev test test-cov lint format type-check clean build upload docs pre-commit run-example

help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Install the package
	pip install .

install-dev:  ## Install the package in development mode with dev dependencies
	pip install -e ".[dev]"

test:  ## Run tests
	pytest tests/ -v

test-cov:  ## Run tests with coverage report
	pytest tests/ -v --cov=gaussian_sleep_sampler --cov-report=term-missing --cov-report=html

lint:  ## Run linting (flake8)
	flake8 gaussian_sleep_sampler tests examples --count --select=E9,F63,F7,F82 --show-source --statistics
	flake8 gaussian_sleep_sampler tests examples --count --exit-zero --max-complexity=10 --max-line-length=88 --statistics

format:  ## Format code with black
	black gaussian_sleep_sampler tests examples

format-check:  ## Check code formatting without modifying files
	black --check gaussian_sleep_sampler tests examples

type-check:  ## Run type checking with mypy
	mypy gaussian_sleep_sampler

clean:  ## Clean build artifacts
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf htmlcov/
	find . -type d -name __pycache__ -delete
	find . -type f -name "*.pyc" -delete

build:  ## Build distribution packages
	python -m build

upload:  ## Upload to PyPI (requires twine)
	twine upload dist/*

upload-test:  ## Upload to TestPyPI
	twine upload --repository testpypi dist/*

pre-commit:  ## Run pre-commit hooks
	pre-commit run --all-files

pre-commit-install:  ## Install pre-commit hooks
	pre-commit install

run-example:  ## Run the basic usage example
	python examples/basic_usage.py

check-all: format-check lint type-check test  ## Run all checks (format, lint, type-check, test)

dev-setup: install-dev pre-commit-install  ## Set up development environment

# Git shortcuts
git-tag:  ## Create and push a git tag (usage: make git-tag VERSION=x.y.z)
	git tag -a v$(VERSION) -m "Release version $(VERSION)"
	git push origin v$(VERSION)

release: clean build upload git-tag  ## Full release process (clean, build, upload, tag)
