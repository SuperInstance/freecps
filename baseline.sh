#!/bin/bash
cd /home/proart/projects/freecps-1.2.0
python3 -c "import shutil; shutil.rmtree('/home/proart/projects/freecps-1.2.0/.venv', ignore_errors=True)"
python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip 2>&1 | tail -1
.venv/bin/pip install -q -e ".[dev]" 2>&1 | tail -3
echo "=== installed ==="
.venv/bin/python -c "import freecps, numpy, matplotlib; print('  freecps", freecps.__version__, " numpy", numpy.__version__)"
echo
echo "=== the baseline: pytest ==="
.venv/bin/python -m pytest -q 2>&1 | tail -4
echo
echo "=== the baseline: freecps check ==="
.venv/bin/freecps check 2>&1 | tail -10
echo
echo "=== the baseline: freecps selftest ==="
.venv/bin/freecps selftest 2>&1 | tail -5