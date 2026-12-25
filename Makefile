.DEFAULT_GOAL := help
.PHONY: help setup notebook test lint format typecheck ci

help: ## Show this list
	@awk 'BEGIN {FS = ":.*## "} /^[a-z-]+:.*## / {printf "  %-10s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install the locked dependencies
	uv sync --locked

notebook: ## Run the notebook from top to bottom, save its outputs and rewrite the charts
	uv run jupyter nbconvert --to notebook --execute --inplace adult_income_classification.ipynb

test: ## Run the tests
	uv run pytest

lint: ## Lint and check the formatting, notebook included
	uv run ruff check .
	uv run ruff format --check .

format: ## Fix what the linter can fix and reformat
	uv run ruff check --fix .
	uv run ruff format .

typecheck: ## Check the types
	uv run mypy

ci: lint typecheck test ## Everything the CI runs except the notebook
