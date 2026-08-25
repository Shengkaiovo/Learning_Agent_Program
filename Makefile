CONDA_ENV ?= studypilot
PYTHON ?= conda run --no-capture-output -n $(CONDA_ENV) python

.PHONY: install test lint format typecheck check db-migrate health ingest index

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .

format:
	$(PYTHON) -m ruff format .

typecheck:
	$(PYTHON) -m mypy

check: test lint typecheck

db-migrate:
	$(PYTHON) -m studypilot db migrate

health:
	$(PYTHON) -m studypilot health

ingest:
	$(PYTHON) -m studypilot data ingest-postgres --target-documents 5000

index:
	$(PYTHON) -m studypilot data index-milvus --batch-size 64
