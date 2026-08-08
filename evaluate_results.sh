#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO_DIR}/.venv/bin/python}"

unset PYTHONPATH
export PYTHONNOUSERSITE=1

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Python virtual environment is missing. Run ./setup.sh first." >&2
    exit 2
fi

exec "${PYTHON_BIN}" "${REPO_DIR}/test/evaluate_all_results.py" "$@"
