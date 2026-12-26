# freecps

A research workbench for **free-probabilistic control**: the numerical
theory of *free Fisher information* as a Lyapunov-type quantity for
non-commutative (large-scale, decentralized) feedback loops.

It operationalizes the research program
*Dynamical Algebra × Free Fisher Information × Cyber-Physical Control
Loops* as a usable application:

- **Numerics** — free cumulants, free additive/multiplicative
  convolution, Φ* (free Fisher information) and conjugate variables by
  Chebyshev–Gram–Schmidt, exact word-basis moments of free pairs.
- **Control experiments** — the observation channel
  `Y = X + √w·S` (Theorem B: Φ\*(X,Y) = Φ\*(X) + 2/w), the
  decentralization gap (Δ = 2/w − Φ\*(X ⊞ S_w) ≥ 1/w), cascade margin
  prediction by S-transform products.
- **Research-state engine** — a claims registry with verification
  statuses (proved / verified / machine / conditional / conjectured /
  open), an open-problem catalog (the living matrix), and a
  seven-segment iteration report generator.
- **Guardrails** — a charter linter for reports (placeholders,
  overclaiming, unknown citations, unregistered "proved" claims).

## Install

```bash
pip install .              # runtime: numpy + matplotlib
pip install -e ".[dev]"    # editable install + test extras
```

Runtime dependencies: `numpy`, `matplotlib` (the test suite
additionally uses `pillow`, installed by the `dev` extra).

## Quickstart

```bash
freecps selftest                        # machine-exact anchor checks
freecps check                           # aggregate CI gate (7 checks)
freecps phi --law semicircle --v 0.5    # Φ* of a law (exact anchor: 2)
freecps phi --law two_point_soft --v 0.2
freecps gap --w 0.5 1.0 2.0             # decentralization gap table
freecps theoremb --w 0.6                # observation-theorem verifier
freecps cascade                         # 3-stage loop-gain prediction
freecps simulate --N 512 --trials 10    # Monte-Carlo cross-validation
freecps corridor --w 0.5 2.0 8.0       # dissipation corridor
freecps consensus                      # loop-gain margins + Cantelli
freecps ksensors --k 2                  # S1 CONJECTURE explorer
freecps plot --figure all --out figures # render the flagship figures
freecps iterate --number 3 --target S1  # run a research iteration
freecps lint --file report.md           # charter guardrails
```

Python API:

```python
from freecps import freeprob as fp, freepair as fpp
from freecps.research import Claims, Catalog, run_iteration

# Φ* of a semicircle of variance 0.5 must be exactly 2
r = fp.semicircle_cumulants(0.5, 50)
m = fp.moments_from_cumulants(r, 50)
phi = fp.chebyshev_phi_star(m, 2*0.5**0.5, 24)["partial"][-1]

# word-basis verification of the observation-channel theorem
out = fpp.verify_observation_theorem({2: 0.5}, 2*0.5**0.5, w=0.6)
assert abs(out["phi_pair_direct"] - out["phi_pair_formula"]) < 1e-12
```

## What is verified

Every anchor below is checked by `freecps selftest`, the test suite
(60 tests) and the `freecps check` CI gate:

| Anchor | Expected | Route |
|---|---|---|
| Φ\*(S(0.5)) | 2.000000000000 (exact, err 4e-16) | Chebyshev GS |
| τ(xsxs) for free (X,S) | 0 (free Wick) | word recursion |
| S-transform of mean-1 MP(0.5) | 1/(1+0.5z) exactly | series reversion |
| Theorem B residuals (semicircle) | < 1e-12 | word identities |
| Cascade mean (E8 stages) | 2.45 exact | S-product |
| Gap bound Δ ≥ 1/w | holds on grid | Blachman ceiling |
| Boxplus moments, N=512 MC | rel err ≤ 5e-4 (E10) | Haar freeness |

## Layout

```
freecps/
  freeprob.py     validated one-variable numerics
  freepair.py     free-pair word machinery (Theorem B)
  simulate.py     finite-N Monte-Carlo cross-validation
  control.py      control experiments: corridor, consensus, S1
  plotting.py     flagship figures (matplotlib)
  research/       claims, catalog, experiments, iteration engine
  linter.py       charter guardrails (v1)
  guard.py        guardrails v2: bibliography, L6/L7, CI gate
  cli.py          command-line interface
tests/            anchor + CLI tests (60)
docs/             user guide
research/         live state: claims, catalog, charter, bibliography
scripts/          quickstart tour
CHANGELOG.md      version history (R&D iterations)
```

## Provenance

The numerics reproduce, and are cross-checked against, the machine
verification of the two delivered research-iteration reports (PDFs in
`provenance/reports/` of the release archive): Theorem B residuals
≤ 8.9e-16 on 114 words, finite-N confirmation at N ≤ 1024, cascade
moments to N = 1024. See `docs/user-guide.md` for the mapping between workbench
functions and the E1–E10 experiment series.
