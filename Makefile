.PHONY: install test lint format typecheck check db-migrate health ingest index

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest

lint:
	python -m ruff check .

format:
	python -m ruff format .

typecheck:
	python -m mypy

check: test lint typecheck

db-migrate:
	python -m studypilot db migrate

health:
	python -m studypilot health

ingest:
	python -m studypilot data ingest-postgres --target-documents 5000

index:
	python -m studypilot data index-milvus --batch-size 64
