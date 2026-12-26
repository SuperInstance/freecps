# freecps User Guide (v1.2.0)

## 1. What this is

`freecps` is a research workbench for the program *Dynamical Algebra ×
Free Fisher Information × Cyber-Physical Control Loops*. It packages
the validated numerics behind the program's research reports into a
usable application with six layers:

1. **Numerical layer** (`freecps.freeprob`, `freecps.freepair`) —
   free-probability computations, exact up to series truncation.
2. **Simulation layer** (`freecps.simulate`) — finite-N Monte-Carlo
   cross-validation, the second computational route (charter S3).
3. **Control layer** (`freecps.control`) — dissipation corridor,
   consensus margins, and the S1 k-sensor conjecture explorer.
4. **Research-engine layer** (`freecps.research`) — claims registry,
   open-problem catalog, experiments, seven-segment iteration reports.
5. **Guardrail layer** (`freecps.linter`, `freecps.guard`) — charter
   rules L1–L7/B1–B3/C1–C3/S1–S8, bibliography checking, the
   research-state schema, and the aggregate CI gate.
6. **Result layer** (`freecps.results`) — every public function
   returns a typed record that is also a dict, so the mapping
   convention of 1.1.0 keeps working unchanged.

The visualization layer (`freecps.plotting`) renders the flagship
figures, and the examples layer (`freecps.examples`) holds the
worked examples (§5).

## 2. The numerical layer

### One-variable theory (`freeprob`)

The fundamental objects are **free cumulants** `r_n`. Free cumulants
linearize free additive convolution: `r(X ⊞ Y) = r(X) + r(Y)`.

```python
from freecps import freeprob as fp

r = fp.boxplus_cumulants(                       # two-point ⊞ S(0.2)
    fp.cumulants_from_moments(fp.two_point_moments(1.0, 82), 80),
    fp.semicircle_cumulants(0.2, 80))
m = fp.moments_from_cumulants(r, 66)            # exact moments
halfwidth = abs(m[64]) ** (1 / 128) * (1 + 3 / 256)
ph = fp.chebyshev_phi_star(m, halfwidth, 32)    # Φ* machinery
phi = ph["partial"][-8]                         # E1 tail convention
```

Key functions: `semicircle_cumulants`, `two_point_moments`,
`arcsine_centered_moments`, `cumulants_from_moments`,
`moments_from_cumulants`, `boxplus_cumulants`, `chebyshev_phi_star`
(returns partial sums — divergence of partial sums is the
non-existence diagnostic for conjugate variables), `S_from_moments`,
`moments_from_S`, `boxtimes_S` (free multiplicative convolution),
`mp_cumulants` (mean-λ convention — see §3), `h_curve_from_phi`.

### Typed results (`freecps.results`)

Every public function returns a **result**: a dataclass that *is* a
dict. The 1.1.0 calling convention is untouched, and attribute access
is now available and type-checked.

```python
from freecps.research.experiments import phi_star_of_law

out = phi_star_of_law("semicircle", 0.5, 24)
out["phi_star"]       # dict access — unchanged
out.phi_star          # attribute access — new
out == {"law": ...}   # dict equality — unchanged
```

The dict payload is exactly the declared fields, so `json.dumps` of a
result gives the same document the 1.1.0 dict gave. A field whose
value is `None` is absent from the payload only where the 1.1.0
payload was absent (the `exact`/`error` pair of a law with no closed
form); everywhere else `null` is written, exactly as before.

The package ships a PEP 561 `py.typed` marker, so a type checker
reads the annotations of the public functions.

### Pairs and channels (`freepair`)

The observation channel `Y = X + √w·S` with `S` a standard semicircle
free from `X`. Theorem B: the pair's conjugate variables are
`η_X = h(X) − (Y−X)/w`, `η_Y = (Y−X)/w`, and
`Φ*(X,Y) = Φ*(X) + 2/w`.

```python
from freecps import freepair as fpp

fpp.tau_word(tuple("xxss"), {2: 0.5})           # exact mixed moments
out = fpp.verify_observation_theorem({2: 0.5}, 2*0.5**0.5, w=0.6,
                                     max_deg=6)
assert max(out["resX"], out["resY"]) < 1e-12     # word identities
assert abs(out["phi_pair_direct"] - out["phi_pair_formula"]) < 1e-12
```

## 3. The simulation layer (E10)

```python
from freecps.simulate import boxplus_moments_mc, mp_moments_mc

out = boxplus_moments_mc(a=1.0, w=0.2, N=512, trials=10, seed=0)
# out['theory'] vs out['mc']: max rel err ≈ 5e-4 at N=512
```

Independent Haar-conjugated ensembles are asymptotically free, so
empirical moments of `A + B` converge to the boxplus prediction with
no shared code or mathematics — the two-route rule (S3) in software.

**Seeding.** Every Monte-Carlo entry point takes an explicit `seed`
(default 0) and draws from a local `numpy.random.Generator`; the global
NumPy random state is never touched. A repeated call with the same
seed is bit-identical *under the same BLAS build and thread count* —
a different OpenBLAS thread count moves the last digit or two of the
result, which is a property of the linear algebra, not of the
sampler.

**The convergence sweep.** `freecps converge` measures how the
finite-N error decays with `N`:

```bash
freecps converge --Ns 128 256 512 1024 --trials 10 --seed 0
freecps converge --Ns 128 256 512 --trials 10 --json
```

```python
from freecps.simulate import convergence_sweep

report = convergence_sweep(Ns=(128, 256, 512), trials=10, seed=0)
report.slope          # the fitted log-log decay slope
report.r_squared      # how clean the fit is
report.points         # per-N: max rel err, seconds, seconds per trial
report.to_dict()      # plain JSON-serializable
```

The `N^(-1/2)` rate is a **heuristic target, not a result proved
here**: the finite trial count adds a Monte-Carlo noise floor of order
`trials^(-1/2)`, which flattens the measured slope at the large-`N`
end. The sweep reports its own slope and its own `R^2`, so a flat
fit is visible rather than hidden.

**The backend seam.** `freecps.backend` fixes the interface an
accelerated backend would implement. NumPy is the reference path; the
`jax` and `cupy` backends are **stubs** — no accelerated kernel is
implemented yet, and no speed-up is claimed. They are imported
lazily, never at package import time, and a fallback to NumPy is
always explicit (with a warning), never silent.

```python
from freecps.backend import available_backends, get_backend

available_backends()      # ['numpy'] unless an optional package is installed
get_backend("jax")        # BackendUnavailableError if jax is absent
```

**Convention pitfall, encoded on purpose:** `mp_cumulants(lam)`
(r_n = λ, mean λ) is realized by the **M×M companion Wishart**
`(1/M) X^H X`, *not* the N×N sample covariance `(1/M) X X^H` (which
gives the mean-1 convention). `mp_moments_mc` implements the correct
companion.

## 4. The control layer

```python
from freecps.control import (dissipation_corridor, consensus_margins,
                             k_sensor_budget)

dissipation_corridor()      # Φ* between CR floor 1/(v0+w) and
                            #   Blachman ceiling 1/w; w·Δ → 1
consensus_margins()         # loop-gain mean 2.45 (exact), Cantelli
                            #   bound on P(gain ≥ threshold)
k_sensor_budget(k=2)        # S1 CONJECTURE explorer — the k-tuple
                            #   formula is UNPROVEN for k ≥ 2
```

Every output carries explicit claim-status strings — for example
`'verified (E1/E7)'`, `'conditional (Blachman ceiling, claim A6)'`,
`'conjectured (catalog S1)'`, `'proved (classical)'` — nothing is
silently promoted.

## 5. The worked example (the K-agent consensus loop)

```bash
freecps demo --example consensus            # run it
freecps demo --example consensus --json     # machine-readable
python -m freecps.examples.consensus_loop   # the same, as a script
```

The example models a plant state observed by `K` agents, each with a
private observation channel of budget `w`. It measures four things and
reports the claim status of each:

| Quantity | What it is | Status |
|---|---|---|
| per-agent budget `2/w` | the Theorem-B channel budget | proved (Theorem B) |
| `Φ*(X₀ ⊞ S(w))`, `Δ(w) ≥ 1/w` | what the observed law actually carries | verified (E7) |
| `S(w) ⊞ … ⊞ S(w) = S(K·w)` | the pooling identity of the free heat flow | verified (two routes) |
| `Φ*(X) + K·(2/w)` | the k-tuple budget | conjectured for `K ≥ 2` (catalog S1) |

The pooling identity is checked twice, through different arithmetic:
the cumulant route (free cumulants add) and the moment route (the
variance of the fused law). Each route reports its own error; neither
is averaged with the other.

Three independent routes are reported side by side — the moment route
(Chebyshev–Gram–Schmidt on cumulants), the word-basis route (the
Theorem-B identities on every word of degree up to `max_deg`) and the
finite-N Monte-Carlo route — and the example prints the largest
disagreement between the routes that predict the same quantity rather
than a blended number.

Two base laws appear in the example and they are not interchangeable:
the *plant law* (two-point, atomic, no conjugate variable) is the
law-level object of the decentralization gap, and the *softened state*
(two-point ⊞ S) is the one that admits a conjugate variable, so it is
the state the pair-level Theorem-B budget and the k-tuple conjecture
refer to.

The figure (`figures/consensus_loop.png`) draws the example's own
result: the budget algebra with the conjectured curves labelled as
conjectures, and the measured corridor of the fused law.

## 6. The research engine

### Claims registry

```python
from freecps.research import Claims
reg = Claims(path="freecps/research/state/claims.json")       # loads if exists
reg.add("E1x", "new claim statement", "conjectured")
reg.settle("C2", "verified", evidence=["E10"])  # guarded promotion
reg.save("claims_scratch.json")   # save to a copy, not the shipped registry
```

Status transitions are guarded: `proved` needs a proof reference,
`verified`/`machine` need evidence ids, settled claims cannot be
demoted. The shipped registry holds 16 claims (4 proved, 6 verified,
3 machine, 2 conditional, 1 conjectured).

### Catalog (living matrix)

```python
from freecps.research import Catalog
cat = Catalog(path="freecps/research/state/catalog.json")
cat.get("S1").resolve("P/V", note="settled in iteration 3")
cat.matrix_markdown()
```

### Iterations

```python
from freecps.research import run_iteration
it = run_iteration(number=3, target="S1",
                   outdir="research/iterations")
```

The seven segments mirror the program's report structure. Experiment
names may be any of the nine registered functions (`phi_star_of_law`,
`gap_table`, `verify_observation_theorem`, `cascade_moments`,
`boxplus_moments_mc`, `mp_moments_mc`, `dissipation_corridor`,
`consensus_margins`, `k_sensor_budget`); the simulate/control entries
are registered lazily to keep imports acyclic. Claim updates are made
by the researcher through the registry — the engine never auto-promotes
a status.

## 7. Guardrails

```bash
freecps check                           # CI gate: 8 checks
freecps check --file CHANGELOG.md --bib freecps/research/state/bibliography.json
freecps lint --file CHANGELOG.md --citations Voi98,Bia97
freecps lint --claims freecps/research/state/claims.json
```

Mechanical rules: L1 placeholders · L2 overclaiming · L3
proved-without-registration · L4/L7 numbers-need-sources (L7 in guard
v2) · L5 unknown citations · L6 unverified citation without an
`[UNVERIFIED]` tag · B1–B3 bibliography consistency · C1–C3 registry
consistency · S1–S8 research-state schema (the shape of the shipped
claims registry, catalog and bibliography). Exit code 1 on any
finding — CI-ready. Note: `check
--file` does NOT apply the code-block/table masking the built-in
reports check uses, so self-documenting files may flag extra L1/L2
findings there.

The bibliography carries the program's one external conditional
dependency (the free Stam/Blachman ceiling) as an explicit
`[UNVERIFIED]` entry (`FreeStam`), matching the conditional status of
claims A6/B4 — the honesty discipline applies to the tool itself.

## 8. Figures

```bash
freecps plot --figure all --out figures
```

`phi` (existence diagnostic: convergence vs divergence of Φ* partial
sums), `gap` (Δ(w) with the 1/w floor and the w·Δ → 1 limit),
`corridor` (the shaded dissipation corridor), `sim` (theory-vs-MC
bars), `consensus` (the budget algebra and the measured corridor of
the consensus example). PNG at 150 dpi.

## 9. Verification policy

- Run `freecps check` and the test suite after any change; all the
  tests must pass (`pytest tests/` or each file standalone).
- Run `freecps demo --example consensus` after any change to the
  numerics: it is the end-to-end exercise of the whole workbench, and
  it fails loudly if a route disagrees with another.
- The anchors are machine-exact (1e-16-class); regressions beyond
  1e-9 indicate a broken invariant, not numerical noise.
- Mapping to the program's experiment series: E1 ↔ `phi_star_of_law`,
  E7 ↔ `gap_table`, E6/E9 ↔ `verify_observation_theorem`,
  E3/E8 ↔ `cascade_moments`, E10 ↔ `freecps.simulate`.

## 10. Extending

Add an experiment by defining it and registering it in the
`EXPERIMENTS` registry (in `freecps/research/experiments.py`):

```python
from freecps.research.experiments import EXPERIMENTS


def my_function():
    return {"ok": True}


EXPERIMENTS["my_experiment"] = my_function   # returns a JSON dict
```

It becomes available to `freecps iterate` and the iteration engine
automatically. Modules that import `freecps.research.experiments` must
instead register through `freecps/research/iterate.py::extend_registry`
(see its docstring) to avoid a circular import.
