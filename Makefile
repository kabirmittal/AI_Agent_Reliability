.PHONY: install dev test lint type fmt serve demo clean build

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests

type:
	mypy

fmt:
	ruff check --fix src tests
	ruff format src tests

# Seed demo data then launch the API + dashboard.
demo:
	python examples/generate_sample_data.py
	agent-auditor serve --db demo.db

serve:
	agent-auditor serve --db agent_auditor.db

build:
	python -m build

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -f *.db *.db-wal *.db-shm
