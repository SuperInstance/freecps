# Changelog

All notable changes to the freecps workbench. Dates are ISO 8601.
Versioning: MAJOR.MINOR.PATCH — research-engine state changes are
additionally tracked inside the app (claims registry versions, catalog
changelog).

## [1.2.0] — 2026-12-26

The workbench release: a worked example, typed results, machine-readable
output, and a schema gate on the program's own research state. Every
number the new example prints carries its claim status, and the three
independent computational routes are reported side by side rather than
averaged.

### Added — the K-agent consensus loop (the worked example)
- `freecps/examples/consensus_loop.py` — the worked example, also
  runnable as a script and reachable from the CLI as
  `freecps demo --example consensus`. It measures the per-agent
  Theorem-B budget, the decentralization gap with its 1/w floor, the
  exact pooling identity of the free heat flow
  (`S(w) ⊞ … ⊞ S(w) = S(K·w)`, checked through the cumulant route and
  the moment route), and the k-tuple budget — which stays labelled a
  **conjecture** for k ≥ 2 (catalog problem S1), as it is everywhere
  else in the program.
- The example reports the moment route, the word-basis route and the
  finite-N Monte-Carlo route next to each other and prints the largest
  disagreement between the routes that predict the same quantity. No
  route is averaged with another, and no residual is smoothed away.
- `figures/consensus_loop.png` — the budget algebra (with the
  conjectured curves named as conjectures) and the measured corridor of
  the fused law. `freecps plot --figure consensus` renders it.

### Added — typed results
- `freecps/results.py` — every public function now returns a result
  record: a dataclass that *is* a dict. `out["phi_star"]` keeps
  working unchanged, `out.phi_star` is new and type-checked, dict
  equality is unchanged, and `json.dumps` of a result gives the same
  document the 1.1.0 dict gave.
- Type annotations across the public surface, and a PEP 561
  `py.typed` marker, so the package ships its type information.

### Added — machine-readable output
- `--json` on `selftest`, `check`, `gap`, `theoremb`, `simulate` and
  `ksensors`, and on the new `demo` command. With `--json` the command
  prints one JSON document on stdout and nothing else; the exit code
  is unchanged, so the JSON forms drop into a script or a CI job
  without a second convention.

### Added — the research-state schema
- `freecps.guard.check_research_state` validates the *shape* of the
  shipped research state (the claims registry, the open-problem
  catalog and the bibliography) against a schema: S1 missing or
  unreadable file, S2 missing field, S3 wrong type, S4 empty required
  text, S5 a status outside its permitted set, S6 a duplicate id, S7
  an undeclared field, S8 a malformed date. It joins the aggregate
  gate as its eighth check, next to the bibliography and claims
  content rules.

### Changed — the simulation layer
- Every Monte-Carlo entry point now takes an **explicit seed** (default
  0) and draws from a local `numpy.random.Generator`; the global NumPy
  random state is never touched, and a repeated call with the same seed
  is bit-identical.
- `convergence_sweep()` measures the convergence of the Monte-Carlo
  route against the exact boxplus moments over a ladder of `N`: the
  runtime per trial and the least-squares slope of
  `log(max relative error)` against `log(N)`.
- The memory profile of the Haar/GUE ensemble improved: the explicit
  `N x N` diagonal matrix and its cubic product are gone, the
  accumulations happen in place, and the complex buffers are
  pre-allocated. The numbers are unchanged.
- `freecps/backend.py` settles the acceleration seam: a small backend
  protocol, a NumPy implementation, and lazily imported `jax`/`cupy`
  **stubs**. The stubs are honest — no accelerated kernel is
  implemented yet, the NumPy path is the reference, and a fallback is
  never silent. The optional `accel` and `accel-cuda` extras exist so
  the stubs' install message is truthful; the core dependencies are
  still only `numpy` and `matplotlib`.

### Fixed — the Phi* estimator at a small budget
- The E1 tail convention (the 8th-from-last partial sum) was applied
  to a partial-sum list that the Gram-Schmidt had already truncated.
  At the budgets w = 8e-4, 9e-4, 1e-3 and 1.5e-3 the softened
  two-point law is nearly atomic, the orthonormalisation degenerates
  after about ten directions, and the 8th-from-last entry sat on the
  free Cramer-Rao floor. The reported `Phi*` was therefore 0.999
  where the scale is 1/(2w) = 625 — **wrong by a factor of 500**, and
  not monotone in the budget.
- `freeprob.phi_star_estimate` now guards the convention: the trimmed
  value is used only when it agrees with the final partial sum to
  within 1e-2 relative. That threshold is measured, not guessed —
  the largest legitimate creep between the trimmed and the final
  partial sum is 1.8e-3 over the laws and budgets the program
  exercises, while the truncated runs sit at a relative distance of
  about 1. Otherwise the last partial sum — the plateaued estimate —
  is used.
- **Every published value is unchanged.** The guard fires only where
  the trimmed value and the plateau disagree by orders of magnitude.
  The estimate is now also independent of the series order D (it was
  not before, at those budgets).
- `phi_star_of_law` reports `degenerate` and `tail_convention_applied`,
  so a truncated run is visible instead of silent.

### Fixed — a false identity in the module header
- `freeprob`'s header listed `S(Bernoulli(p)) = 1/p` and
  `Bern(p) (x) Bern(q) = Bern(pq)` under "known anchors reproduced by
  the self-test". Neither is true, and no self-test asserted either:
  the S-transform of a Bernoulli law is `(1+z)/(p+z)` (only its
  constant term is 1/p), and the free multiplicative convolution of
  two Bernoulli laws is **not** a Bernoulli law. The header now states
  the corrected identities, and the module self-test prints the two
  moment vectors side by side so the claim is pinned.

### Honest boundaries — the anomalies this release found
- **The BLAS thread count moves the last digit.** The same seed with a
  different `OPENBLAS_NUM_THREADS` gives Monte-Carlo moments that
  differ by about one unit in the last place. Bit-identity holds for a
  fixed BLAS build and thread count, not across them. (On a 24-core
  box the default 24-thread OpenBLAS is pathological for these
  ensembles: one `N = 512` trial took 59 s at 24 threads against
  about 0.1 s at 4 threads. The timings quoted anywhere in this
  release are at 4 threads.)
- **The sign of zero.** The complex buffers are filled through
  `out.real` / `out.imag` rather than `re + 1j*im`; the two differ
  only when a Gaussian draw is exactly ±0.0. No exact zero was seen in
  10^8 `standard_normal` draws, so the risk is around 1e-9 per run —
  not zero.
- **The `N^(-1/2)` rate is a heuristic, not a result.** The sweep's
  fit is clean only at a substantial trial count, and it steepens past
  `-1/2` as the noise is averaged out.
- **The finite-N matrix product is NOT a second route for the
  multiplicative cascade.** The E8 prediction is confirmed exactly by
  an independent non-crossing free-moment route (m1 = 2.45,
  m2 = 10.59625), but the product of three independently
  Haar-conjugated free matrices overshoots it: m2 is +8.9% at N=128,
  +9.3% at N=256, +8.8% at N=512 and +8.8% at N=1024 — i.e. the
  excess does NOT shrink with N. Dropping the five largest
  eigenvalues still leaves +3.3% at N=256, so it is not a pure
  leading-outlier effect. The additive/boxplus cascade is fine (0.12%
  agreement). The multiplicative cascade therefore still has only ONE
  computational route; the matrix product is not a second one.
- **The moments-to-S inversion is ill-conditioned at high order.** The
  cascade S round trip degrades from 2.5e-13 at order 8 to 2.5e-2 at
  order 24. Only the well-conditioned orders are asserted.
- **The exit-code contract is two-valued.** `freecps check` and
  `freecps lint` exit 1 on findings but 2 on malformed input (an
  unreadable bibliography or claims registry, a missing file), with a
  one-line `error: ...` on stderr and no traceback. The sweep reports its own
  slope and its own `R^2` so a flat fit is visible.

### Fixed — the README on PyPI
- The README's figure and licence links were relative paths, so they
  did not resolve on the PyPI project page. They are now absolute
  URLs.

## [1.1.0] — 2026-12-26

The audited release. The package was reviewed by four agents, each
with disjoint file ownership and a different model; every defect
below has a regression test that fails without its fix. The suite
grew from 60 tests to 223, and the release adds the packaging, the
licence and the CI the fleet expects.

### Fixed — packaging
- **The research state did not ship.** The bibliography, the claims
  registry and the catalog lived in the repository root, so an
  installed wheel had no state at all: `freecps check` died with
  `FileNotFoundError: research/bibliography.json`. They now ship as
  package data (`freecps/research/state/`), and the gate works from
  an installed wheel: `freecps check` passes, `freecps claims` lists
  the 16 claims, and the report-lint check skips the reports that only
  a source checkout carries.
- `project.license` is now the SPDX expression `MIT` with
  `license-files`, so the build no longer warns about the
  deprecated TOML table; `[project.urls]` points at the repository.

### Fixed — control and simulation layer
- `dissipation_corridor` returned all-NaN rows for a NaN variance or
  a NaN width; `consensus_margins` answered `P(gain >= threshold) = 1`
  for a NaN threshold and crashed with `TypeError` on an empty stage
  list; `k_sensor_budget` silently truncated a fractional `k` and
  accepted an empty grid. All now raise `ValueError`.
- The Monte-Carlo layer accepted `trials = 0` (returning `[nan, nan]`),
  `trials = -1` (negative moments), and `trials = 1.9` (one trial
  divided by 1.9). Trial counts, dimensions and moment counts must now
  be exact integers; zero GUE variance stays valid.
- `spectral_moments` returned NaNs for an empty matrix, and
  `mp_moments_mc` used `M = 0` for `lam = 100`. Both are rejected now.

### Fixed — the numerical core
- Degree-0 series conversions and `chebyshev_phi_star(D=0)` wrote
  outside length-1 arrays and raised `IndexError`; `semicircle_cumulants`
  wrote `r[2]` for `D = 0` or `1`.
- A NaN in a series bypassed the reversion checks, a fixed-point
  iteration returned its last non-finite iterate, and moments with
  `m[0] != 1` were converted as if they were a probability law.
- `G_semicircle(0)` divided by zero and returned NaN instead of the
  Cauchy transform of the point mass; the Biane iteration returned its
  final iterate on divergence instead of reporting it; density
  estimation accepted zero or negative smoothing.
- `two_point_halfwidth(-2)` returned a negative support radius.
- An absolute `1e-12` cleanup of the score coefficients erased
  genuinely small coefficients (a semicircle of variance `1e13` had
  `H[1] = 0` instead of `1e-13`); the cleanup is now relative to
  the largest coefficient. An atomic law, which has no polynomial
  conjugate variable, now raises instead of reporting `Phi* = 0`.
- Word letters that are neither `x` nor `y` were read as semicircle
  letters (`tau_word("qq")` returned 1), and Theorem B was verified
  with a zero or negative channel width, which returned NaN residuals.
- **The S-transform silently zero-padded short moment lists.**
  `S[k] = chi[k+1] + chi[k]`, so `S[D]` needs the moments through
  `m[D+1]`; a shorter list was padded with zeros and the highest
  coefficient was wrong (Bernoulli(1/2) gave `S[1] = +2` instead of
  `-2`). It now rejects a moment list without the headroom, and
  every caller gives it one.

### Fixed — the guardrails
- `_mask` replaced newlines inside a masked span with spaces, which
  shifted the line number of every later finding: a genuine violation
  after a fenced code block was misclassified as a false positive.
  Masking now keeps the newlines.
- L6 split paragraphs on `

` only, so a CRLF document was one
  paragraph and an `[UNVERIFIED]` tag in another paragraph cleared a
  citation.
- B3 did not enforce that an all-letter mnemonic key carries
  `verified=false`, and L6 crashed on a malformed bibliography entry.
- L2 flagged overclaim words inside quotations, L5 let an unknown
  mnemonic citation through, and L3 matched claim ids as substrings
  (`dataX1` triggered the claim `X1`).
- **L7 did not implement charter R4.** The charter asks for a source tag
  on any figure quoted to 4+ significant digits; the rule caught every
  number with 3+ decimal places and missed `12.34` and `123.4`, which
  carry four significant digits. The rule now covers both, so it only
  ever gets stricter, and the charter and the CONTRIBUTING state the
  rule as it is actually enforced.

### Fixed — the command line
- A missing `--file`, `--bib` or `--registry` produced a traceback
  or, worse, a silent pass with an empty registry; the CLI now prints a
  one-line error and exits 2.
- `--D 0`, `--N 0`, `--w 0` and friends raised `ZeroDivisionError` or
  `IndexError`, and `--w -1` or `--maxdeg -1` passed vacuously.
- L3 was unreachable from the CLI: `lint --claims` never passed the
  registry to the linter, and `check --file` never passed the shipped
  one.
- The `--citations` list was not stripped, so a known key was
  reported as unknown.

### Documentation
- Every Python snippet and every shell command in the README, the
  CONTRIBUTING and the user guide was executed and every path checked:
  eleven defects fixed, including a user-guide snippet that raised
  NameError, guardrail examples pointing at a file that does not exist,
  and a claims example that saved over the shipped registry.

### Added
- `LICENSE` (MIT), `CONTRIBUTING.md`, and a `ruff.toml` with the
  fleet's rule set (pep8-naming excluded, with the reason written
  down: the quantities are named after the mathematics they carry and
  several are public keyword arguments).
- CI: ruff, the test suite on Python 3.10-3.13, the machine-exact
  anchors, the aggregate gate, the quickstart tour, and an sdist plus
  wheel build that `twine check --strict` accepts. The fleet's
  CI-bypass detector runs on every pull request.
- 163 new tests: the numerical core (26 functions, 39 cases), the
  control and simulation boundaries, the guardrails, the CLI and the
  research engine.

### Changed
- The research state moved into the package; the repository keeps the
  charter and the generated iteration reports.
- The README was restructured (concept, installation, quick start,
  architecture, status and honest boundaries, documentation, licence)
  and now states the honest boundaries explicitly.

## [1.0.0] — 2026-12-26

First stable release. A full pre-release audit (26 findings) was run
against 0.3.0 and every critical/major finding fixed.

### Fixed — from the pre-release audit
- **Critical**: bare `freecps gap` crashed with a TypeError (the
  `--w`-absent path evaluated the grid before the `or None`
  fallback).
- **Critical (packaging)**: matplotlib missing from dependencies and
  pillow/pytest from any extra — a clean `pip install .` broke
  `freecps plot` and the test suite. Now: `matplotlib` in
  `dependencies`, `dev` extra with `pytest` + `pillow`.
- Claims/catalog CLI commands now default to the shipped research
  state (previously showed an empty registry).
- Positivity validation everywhere (`w`, `v`, `lam`, non-empty
  grids); clean one-line CLI errors instead of tracebacks
  (exit code 2).
- `Iteration.run`/`run_iteration` no longer accept (and silently
  ignore) claims/catalog parameters — claim updates happen through
  the registry, never auto-promoted (matches the documented engine
  contract).
- `freepair` self-test repaired (stale `freeprob_lib` import);
  module docstring headers renamed to `freecps.*`; unused imports
  pruned; `ser_revert` raises an informative ValueError instead of a
  bare assert; numpy scalars no longer leak from
  `verify_observation_theorem`; experiment-id numbering unified
  (simulation layer = E10 everywhere); docstring off-by-ones and
  dead code removed.

### Added
- `tests/test_cli.py`: 19 CLI smoke tests (every subcommand, exit
  codes, clean-error paths) — the coverage gap that let the bare-gap
  bug ship. Suite total 60.
- Demo research iteration: Iteration 3 (target S1) generated by the
  app itself (`research/iterations/`), exercising the lazy
  simulate/control experiment registration.

### Changed
- Docs overhauled for 1.0.0: user guide rewritten for all five
  layers, quickstart tour covers numerics through guardrails,
  README install/deps/test counts corrected.

## [0.3.0] — 2026-12-25

### Added — visualization layer (`freecps/plotting.py`)
- `plot_phi_convergence` — the existence diagnostic: partial sums of
  Φ* for semicircle (converges to exactly 2), softened two-point
  (converges), and unsoftened arcsine (diverges — no conjugate
  variable); log-scale y.
- `plot_gap_curve` — Δ(w) with the 1/w floor and the w·Δ → 1 limit
  (claim B5) on a second panel.
- `plot_dissipation_corridor` — the shaded corridor between the free
  Cramer–Rao floor and the Blachman ceiling with the measured curve.
- `plot_theory_vs_simulation` — theory-vs-Monte-Carlo bar chart with
  per-moment relative errors (max rel err in the title).
- CLI: `freecps plot --figure {phi,gap,corridor,sim,all} --out DIR`.

### Added — guardrails v2 (`freecps/guard.py`)
- `research/bibliography.json`: seeded bibliography; the program's one
  external conditional dependency (the free Stam/Blachman ceiling) is
  carried as an explicit `[UNVERIFIED]` entry (`FreeStam`), matching
  the conditional status of claims A6/B4.
- New mechanical rules: L6 (citing an unverified bibliography entry
  without an `[UNVERIFIED]` tag in the same paragraph) and L7
  (charter R4 automation: numbers to 4+ decimals must carry a source
  tag), B1–B3 (bibliography consistency).
- `aggregate_check`: the CI gate — imports, machine-exact anchors
  (Φ\*, cascade mean, gap bound), bibliography, claims registry,
  report lint; all in under a second.
- CLI: `freecps check [--bib ... --file ...]` (exit 1 on any failure).

### Research state (through the app's own engine)
- Catalog v4: records the visualization and guardrails layers; the
  `[UNVERIFIED]` FreeStam flag now also lives in the bibliography.

### Tests
- 17 new tests (tests/test_plotting.py 6, tests/test_guard.py 11);
  suite total 41, all passing.

## [0.2.0] — 2026-12-25

### Added — simulation layer (`freecps/simulate.py`)
- Finite-N Monte-Carlo cross-validation of the free-probability
  predictions (the second, independent computational route required by
  charter rule S3): Haar-conjugated ensembles, GUE scaling, empirical
  spectral moments.
- `boxplus_moments_mc`: two-point(±a) ⊞ S(w) — measured max relative
  error 5e-4 at N=512 (m2..m6), far under the 3% target.
- `mp_moments_mc`: Marchenko–Pastur cross-check; documents and encodes
  the companion-Wishart convention pitfall (the M×M matrix (1/M)X^H X
  realizes `mp_cumulants`, NOT the N×N sample covariance).
- CLI: `freecps simulate` (exit 1 if max rel err ≥ 3%).

### Added — control experiments (`freecps/control.py`)
- `dissipation_corridor`: the observation-channel flow X_t = X_0 ⊞ S(w)
  between the free Cramer–Rao floor 1/(v0+w) and the Blachman ceiling
  1/w; w·Δ → 1. Statuses carried per row (ceiling side conditional on
  claim A6).
- `consensus_margins`: random-gain loop margins by S-transform
  products (E3/E8-verified) + classical Cantelli bound on
  P(gain ≥ threshold).
- `k_sensor_budget`: CONJECTURE explorer for catalog problem S1
  (k-tuple formula unproven for k ≥ 2 — labeled everywhere).
- CLI: `freecps corridor`, `freecps consensus`, `freecps ksensors`.

### Added — engine
- `research.iterate.extend_registry()`: lazy registration of simulate/
  control experiments into EXPERIMENTS (avoids a circular import);
  `freecps iterate --experiments boxplus_moments_mc ...` works.

### Research state (through the app's own engine)
- Claims D1–D3 registered (finite-N cross-validation, companion-Wishart
  convention, dissipation corridor numerics).
- Catalog v3: S1 history records the k-sensor explorer; formula remains
  C/O (conjectured/open).

### Tests
- 12 new tests (tests/test_simulate.py 6, tests/test_control.py 6);
  suite total 24, all passing.

### Fixed
- `.gitignore` previously contained `freecps/`, which ignored the
  package source directory entirely (the cause of the lost-source
  incident during the v0.1.0 → v0.2.0 transition). Now ignores only
  build artifacts.

## [0.1.0] — 2026-12-25

Initial release: validated one-variable free-probability numerics
(cumulants, ⊞/⊗ convolution, Φ* via Chebyshev–Gram–Schmidt), word-basis
free-pair machinery with Theorem-B verification (residuals ≤ 8.9e-16
on 114 words), the research-state engine (claims registry with guarded
status transitions, open-problem living matrix, seven-segment iteration
reports), charter linter, CLI (phi, gap, theoremb, cascade, iterate,
lint, selftest, claims, catalog), 12 anchor tests, and the seeded
research state (13 claims, catalog v2, 7 open problems).
