#!/usr/bin/env bash
set -euo pipefail

# `--check` (CI) reports problems instead of fixing them
if [[ "${1:-}" == "--check" ]]; then
    ruff check .
    ruff format --check --diff .
else
    ruff check --fix .   # lint + import sorting
    ruff format .        # black-style formatting
fi

# mypy
mypy ab_bsf --ignore-missing-imports --no-strict-optional