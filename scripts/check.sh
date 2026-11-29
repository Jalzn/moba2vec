#!/usr/bin/env bash
# Run formatting, lint, static typing (warnings fail as errors), and CPU unit tests.
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-.venv/bin/python}"
RUFF="${RUFF:-.venv/bin/ruff}"
MYPY="${MYPY:-.venv/bin/mypy}"
BASEDPYRIGHT="${BASEDPYRIGHT:-.venv/bin/basedpyright}"

echo "== ruff format --check"
"$RUFF" format --check src scripts tests
echo "== ruff check"
"$RUFF" check src scripts tests
echo "== mypy"
"$MYPY"
echo "== basedpyright --warnings"
"$BASEDPYRIGHT" --warnings
echo "== unit tests"
PYTHONPATH=src "$PYTHON" -m unittest discover -s tests -v
echo "All checks passed."
