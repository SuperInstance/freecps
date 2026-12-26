#!/bin/bash
cd /home/proart/projects/freecps-1.2.0
.venv/bin/pip show freecps 2>/dev/null | head -3
echo
echo "=== the baseline: pytest ==="
.venv/bin/python -m pytest -q 2>&1 | tail -4
echo
echo "=== the baseline: freecps check ==="
.venv/bin/freecps check 2>&1 | tail -10
echo
echo "=== the baseline: freecps selftest ==="
.venv/bin/freecps selftest 2>&1 | tail -5