#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -e .git && -f history.bundle ]]; then
  git init -q
  git fetch -q history.bundle 'refs/tags/s14:refs/tags/s14'
  git reset --mixed -q s14
fi
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
export PYTHONPATH=src MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p sprints/s14/results
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q | tee sprints/s14/results/pytest.txt
.venv/bin/python scripts/run_s14.py develop
# This is explicit reproduction of a fixed protocol, not a second selection trial.
.venv/bin/python scripts/run_s14.py holdout --reproduce
.venv/bin/python scripts/verify_s14.py
.venv/bin/python scripts/build_s14_report.py
.venv/bin/python scripts/execute_s14_notebook.py
.venv/bin/python scripts/check_s14.py
