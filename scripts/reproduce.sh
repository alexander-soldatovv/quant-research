#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p sprints/s12/results
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q | tee sprints/s12/results/pytest.txt
.venv/bin/python scripts/run_s12.py
.venv/bin/python scripts/execute_notebooks.py
.venv/bin/python scripts/verify_outputs.py
