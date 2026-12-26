# freecps

*A research workbench for **free-probabilistic control**: the numerical
theory of free Fisher information as a Lyapunov-type quantity for
non-commutative (large-scale, decentralized) feedback loops.*

![The decentralization gap: Delta(w) with its 1/w floor and the w*Delta -> 1 limit](https://raw.githubusercontent.com/SuperInstance/freecps/main/figures/gap_curve.png)

Current version: **v1.2.0** · Python 3.10+ · MIT

## What this is

freecps operationalizes the research program *Dynamical Algebra ×
Free Fisher Information × Cyber-Physical Control Loops* as a usable
application — the numerics, the experiments, the research state, and
the honesty rules, in one workbench:

- **Numerics** — free cumulants, free additive/multiplicative
  convolution, Φ* (free Fisher information) and conjugate variables by
  Chebyshev–Gram–Schmidt, exact word-basis moments of free pairs.
- **Control experiments** — the observation channel
  `Y = X + √w·S` (Theorem B: Φ\*(X,Y) = Φ\*(X) + 2/w), the
  decentralization gap (Δ = 2/w − Φ\*(X ⊞ S_w) ≥ 1/w), the
  dissipation corridor, cascade margins by S-transform products, and
  the k-sensor coordination-budget explorer for open problem S1.
- **Simulation** — finite-N Monte-Carlo cross-validation of every
  boxplus prediction (independent Haar conjugation; measured agreement
  ≈ 5·10⁻⁴ at N=512): a second computational route that shares no
  code and no mathematics with the exact series machinery.
- **Research-state engine** — a claims registry with guarded status
  transitions, an open-problem catalog (the living matrix), and a
  seven-segment iteration report generator.
- **Guardrails** — a charter linter (placeholders, overclaiming,
  citation/status checks), guardrails v2 (bibliography, L6/L7
  number-source and unverified-citation rules, and a schema check on
  the shipped research state), and an aggregate CI gate,
  `freecps check`.
- **Worked examples** — `freecps demo --example consensus` runs the
  K-agent sensor-fusion loop end to end: the per-agent Theorem-B
  budget, the measured decentralization gap, the exact pooling
  identity of the free heat flow, and the k-tuple budget labelled as
  a conjecture. Every number it prints carries its claim status, and
  three independent computational routes (the moment route, the
  word-basis route and the finite-N Monte-Carlo route) are reported
  side by side rather than averaged.
- **Typed results** — every public function returns a dataclass that
  *is* a dict: `out["phi_star"]` keeps working, `out.phi_star` is
  now available and type-checked, and the JSON is unchanged. The
  package ships a PEP 561 `py.typed` marker.

## Installation

```bash
pip install freecps        # from PyPI
pip install .              # from a checkout: runtime (numpy + matplotlib)
pip install -e ".[dev]"    # editable install + test extras
```

Runtime dependencies: `numpy`, `matplotlib` (the test suite also uses
`pillow`, installed by the `dev` extra).

Source: <https://github.com/SuperInstance/freecps>

## Quick start

```bash
freecps selftest                        # machine-exact anchor checks
freecps check                           # aggregate CI gate (7 checks)
freecps phi --law semicircle --v 0.5    # Φ* of a law (exact anchor: 2)
freecps phi --law two_point_soft --v 0.2
freecps gap --w 0.5 1.0 2.0             # decentralization gap table
freecps theoremb --w 0.6                # observation-theorem verifier
freecps cascade                         # cascade moment prediction
freecps simulate --N 512 --trials 10    # Monte-Carlo cross-validation
freecps corridor --w 0.5 2.0 8.0        # dissipation corridor
freecps consensus                       # loop-gain margins + Cantelli
freecps ksensors --k 2                   # S1 CONJECTURE explorer
freecps plot --figure all --out figures # render the flagship figures
freecps demo --example consensus         # the K-agent consensus loop
freecps iterate --number 3 --target S1  # run a research iteration
freecps lint --file research/iterations/iteration_3.md  # charter guardrails
```

Every measuring command also speaks JSON, for scripts and CI:

```bash
freecps selftest --json                   # the three machine-exact anchors
freecps check --json                      # the eight gate checks
freecps gap --w 0.5 1.0 --json            # the decentralization-gap table
freecps theoremb --json                   # the word-basis residuals
freecps simulate --N 512 --trials 10 --json
freecps converge --Ns 128 256 512     # the convergence sweep
freecps ksensors --json                   # the S1 conjecture explorer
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

## Architecture

```
freecps/
  freeprob.py     one-variable free-probability numerics
  freepair.py     free-pair word machinery (Theorem B)
  simulate.py     finite-N Monte-Carlo cross-validation (E10)
  control.py      control experiments: corridor, consensus, S1
  plotting.py     flagship figures (matplotlib)
  results.py      typed result records (a dataclass that is a dict)
  examples/       worked examples (the K-agent consensus loop)
  py.typed        PEP 561 marker: the package ships its type information
  research/       claims, catalog, experiments, iteration engine
  research/state/ shipped claims, catalog and bibliography (package data)
  linter.py       charter guardrails (v1)
  guard.py        guardrails v2: bibliography, L6/L7, schema, CI gate
  cli.py          command-line interface (16 commands)
tests/            anchor + CLI tests
docs/             user guide
research/         charter and generated iteration reports
scripts/          quickstart tour
provenance/       research-iteration reports + experiment data
figures/          flagship figures (generated by freecps plot)
```

## Status and honest boundaries

The workbench is a research instrument, and it holds itself to its own
charter (`research/charter.md`). What is machine-checked:

| Anchor | Expected | Route |
|---|---|---|
| Φ\*(S(0.5)) | 2.000000000000 (exact, err 4.4e-16) | Chebyshev GS |
| τ(xsxs) for free (X,S) | 0 (free Wick) | word recursion |
| S-transform of mean-1 MP(0.5) | 1/(1+0.5z) exactly | series reversion |
| Theorem B residuals (semicircle) | < 1e-12 | word identities |
| Cascade mean (E8 stages) | 2.45 exact | S-product |
| Gap bound Δ ≥ 1/w | holds on grid | Blachman ceiling |
| Boxplus moments, N=512 MC | rel err ≤ 5e-4 (E10) | Haar freeness |

Honest boundaries — known limits, stated rather than smoothed away:

- The Blachman ceiling 1/w (the free Stam analog) is an **external
  conditional dependency**: the program relies on it conditionally, and
  the bibliography carries it as an explicit `[UNVERIFIED]` entry
  (`FreeStam`, `freecps/research/state/bibliography.json`), matching
  the conditional status of claims A6/B4.
- The k-sensor tuple formula in `freecps ksensors` is a **conjecture**
  (open problem S1). The explorer computes budgets under the conjecture
  and labels every output accordingly; it is verified machinery for an
  unproven formula, not a proof.
- `verified` in the claims registry means *two independent
  computational routes agree* (e.g. exact series + Monte Carlo) — it is
  not a formal proof. Machine-exact anchors are 1e-16-class; anything
  beyond 1e-9 is treated as a broken invariant, not noise.
- Numerical anomalies are recorded as open problems (charter S4),
  never smoothed away.

All of the above is enforced mechanically where possible: the test suite
plus the `freecps check` CI gate (imports, the three numeric anchors,
the bibliography, the claims registry, the research-state schema, the
reports — exit 1 on any failure).

## Documentation

- `docs/user-guide.md` — the full guide: all five layers, the CLI,
  the research engine, extending the workbench
- `research/charter.md` — the research charter (rigor + selection rules)
- `CHANGELOG.md` — version history of the R&D iterations
- `research/iterations/` — generated iteration reports (demo: target S1)
- `provenance/` — the research-iteration reports (PDF) whose results
  the workbench numerics reproduce, with the underlying experiment data
- `CONTRIBUTING.md` — how to contribute, and the charter discipline
  that changes to the research state must follow

## License

MIT — see [LICENSE](https://github.com/SuperInstance/freecps/blob/main/LICENSE).
