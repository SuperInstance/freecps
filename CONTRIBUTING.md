# Contributing to freecps

## Setup

Python 3.10+ is required.

```bash
git clone https://github.com/SuperInstance/freecps.git
cd freecps
pip install -e ".[dev]"
```

## Before you push

CI (`ci.yml`) runs the test suite, `freecps selftest`, the aggregate
gate and the quickstart tour on Python 3.10–3.13 for every push and
pull request, alongside ruff and a package build. Run the three local
checks first:

```bash
python -m pytest -q            # the full test suite
python -m freecps check        # the workbench's own CI gate
python scripts/quickstart.py   # the ten-minute tour must stay green
```

All three must pass. The anchors are machine-exact (1e-16-class
residuals); a regression beyond 1e-9 means a broken invariant, not
numerical noise — investigate rather than widen a tolerance.

## Research-charter discipline

This repository is not only code: it carries a research state
(claims registry, open-problem catalog, iteration reports) governed
by `research/charter.md`. If your change touches any of that:

- Every claim carries one of the statuses `proved / verified /
  machine / conditional / conjectured / open` — never jump from
  `conjectured` to `proved` without a written proof or a verification
  record, and never silently demote a settled claim.
- Every figure quoted to four or more significant digits (12.34 has four,
  0.123 has three), and every number with three or more decimal places,
  must carry a source tag within 40 characters — `exact`, `anchor`,
  `(E10`, or `[UNVERIFIED]`; linter rule L7 enforces this mechanically.
- Unverifiable references are marked `[UNVERIFIED]` — see the
  `FreeStam` entry in `freecps/research/state/bibliography.json` for the pattern.
- Failed approaches stay recorded in the iteration appendix (R6);
  do not delete dead ends from the research state.

## Conventions

- Branch from `main`; keep the default branch releasable at all
  times.
- Runtime dependencies stay minimal: `numpy` + `matplotlib`
  (test extras live in the `dev` extra).
- New experiments return plain JSON-serializable dicts and register
  in `freecps/research/experiments.py` (see `docs/user-guide.md`
  §9 for the circular-import-safe path for external modules).
- Do not merge your own pull request.

## Reporting issues

Include the output of `python -m freecps selftest` and
`python -m freecps check`, the exact command that failed, and the
Python version.
