# ROSClaw - Development Makefile

PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
SRC := src/rosclaw
TESTS := tests/

.PHONY: install test lint format clean help setup

help:
	@echo "ROSClaw - Development Commands"
	@echo ""
	@echo "  make install    Install package in editable mode with dev dependencies"
	@echo "  make setup      One-command developer setup (venv + install + firstboot + doctor)"
	@echo "  make test       Run the test suite"
	@echo "  make lint       Run ruff linter"
	@echo "  make format     Run ruff formatter"
	@echo "  make clean      Remove build artifacts"
	@echo "  make all        Run lint + test"

install:
	bash scripts/install.sh --dev

setup:
	bash scripts/dev_bootstrap.sh

test:
	$(PYTHON) -m pytest $(TESTS) -v

lint:
	$(PYTHON) -m ruff check $(SRC) $(TESTS)

format:
	$(PYTHON) -m ruff format $(SRC) $(TESTS)

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	rm -rf build/ dist/ .pytest_cache/ .mypy_cache/

all: lint test
