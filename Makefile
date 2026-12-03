.PHONY: help install lint format format-check test coverage check clean

help: ## List available development commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "} {printf "%-16s %s\n", $$1, $$2}'

install: ## Install the package and development dependencies in the active environment
	python -m pip install -e ".[dev]"

lint: ## Run Ruff lint checks
	python -m ruff check .

format: ## Format Python files with Ruff
	python -m ruff format .

format-check: ## Check Ruff formatting without changing files
	python -m ruff format --check .

test: ## Run the smoke and unit test suite
	python -m pytest

coverage: ## Run tests and report package coverage
	python -m pytest --cov=scalable_routing --cov-report=term-missing

check: lint format-check test ## Run lint, formatting, and tests

clean: ## Remove safe development caches; preserve all research artifacts
	python -c "from pathlib import Path; import shutil; [shutil.rmtree(p, ignore_errors=True) for p in (Path('.pytest_cache'), Path('.ruff_cache'), Path('.mypy_cache'), Path('htmlcov'))]; [p.unlink(missing_ok=True) for p in (Path('.coverage'),)]; [shutil.rmtree(p, ignore_errors=True) for p in Path('.').rglob('__pycache__')]"
