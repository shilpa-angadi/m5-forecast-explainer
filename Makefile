.PHONY: setup lint test eval backtest explain

setup:
	uv sync

lint: setup
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

test: setup
	uv run pytest

eval: setup
	uv run m5explain eval --check

backtest: setup
	uv run m5explain backtest

ITEM ?= HOUSEHOLD_1_002
STORE ?= CA_1
explain: setup
	uv run m5explain explain --item $(ITEM) --store $(STORE)
