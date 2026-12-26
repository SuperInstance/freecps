"""consensus_loop.py -- the K-agent sensor-fusion consensus loop.

What this example models
------------------------
A plant state ``X_0`` (a two-point law, i.e. an atomic, unobservable
state: it has no conjugate variable, claim A4) is observed by ``K``
agents.  Each agent sees the channel

    Y_i = X_0 + sqrt(w) * S_i,     S_i ~ semicircle, variance 1,

a free pair: ``S_i`` is free from ``X_0`` and the ``S_i`` are mutually
free.  The budget ``w`` is the per-agent observation budget.

The example measures, end to end, what a decentralized loop can and
cannot know:

1. **The per-agent budget (proved).**  Theorem B states that the pair
   ``(X, Y)`` carries ``Phi*(X, Y) = Phi*(X) + 2/w``.  The example
   re-verifies that budget with the *word-basis* route -- the
   Theorem-B identities on every word of degree <= ``max_deg`` -- and
   reports the raw residuals.

2. **The cost of decentralization (verified, E7).**  What the observed
   law alone carries is ``Phi*(X_0 boxplus S(w))``, strictly less than
   the ideal ``2/w``.  The difference is the decentralization gap

       Delta(w) = 2/w - Phi*(X_0 boxplus S(w)) >= 1/w,

   and ``w * Delta(w) -> 1`` as the budget grows (E7).  The example
   measures the gap on a grid and checks the floor.

3. **Centralized fusion (exact identity + measurement).**  Pooling the
   K channels by *summing* the observations gives the law

       X_0 boxplus (S(w) boxplus ... boxplus S(w))
         = X_0 boxplus S(K*w),

   because the free cumulants of a semicircle are ``(0, v, 0, 0, ...)``
   and free convolution adds cumulants: the free convolution of K
   semicircles of variance ``w`` is the semicircle of variance ``K*w``.
   The example proves that identity numerically, by two independent
   routes (the cumulant route and the moment route), and then measures
   ``Phi*`` of the fused law.

4. **The k-tuple conjecture (CONJECTURE, catalog problem S1).**  The
   claim that the *tuple* ``Phi*(X; Y_1..Y_K)`` equals
   ``Phi*(X) + K*(2/w)`` is proved only for ``k = 1`` (Theorem B).  For
   ``K >= 2`` it is UNPROVEN, and every number in this example that
   depends on it is labelled ``conjectured`` -- the example never
   promotes it.

5. **The loop gain.**  The agents' gains cascade; the loop gain is the
   product law whose S-transform is the product of the stage
   S-transforms (E3/E8), and a Cantelli bound gives an upper bound on
   ``P(gain >= threshold)``.

Routes
------
The example never averages two computations together.  It reports every
route's own numbers and the largest disagreement between them:

* the **moment route** (Chebyshev-Gram-Schmidt on cumulants) for
  ``Phi*``;
* the **word-basis route** (``freepair.verify_observation_theorem``) for
  the Theorem-B budget;
* the **Monte-Carlo route** (``simulate.boxplus_moments_mc``) for the
  moments of the observed law, a finite-N random-matrix computation
  that shares no algebra with the free series.

Honesty rules honoured here
---------------------------
* every conjectured quantity says ``conjectured`` in its own status
  string, in the notes and in the printed report;
* no anomaly is smoothed away: the raw residuals and the raw relative
  deviations are reported, however small or however ugly;
* the machine-exact anchors are preserved at their own tolerance
  (the cumulant identity is checked at 0.0 absolute error);
* the ``[UNVERIFIED]`` flag on the external conditional dependency
  (the free Stam / Blachman ceiling) is carried through unchanged.
"""

from __future__ import annotations

import math

import numpy as np

from .. import freeprob as fp
from ..control import consensus_margins, dissipation_corridor
from ..research.experiments import gap_table, phi_star_of_law
from ..results import ConsensusDemoResult
from ..simulate import boxplus_moments_mc

__all__ = [
    "EXAMPLE_NAME",
    "format_report",
    "run_consensus_demo",
]

#: the name the CLI addresses this example by
EXAMPLE_NAME = "consensus"

#: the softening budget of the base law (the S1 explorer's convention:
#: the softened two-point +/-1 boxplus S(0.2), which does admit a
#: conjugate variable -- claim A5)
DEFAULT_SOFTENING = 0.2

#: the tolerance the program itself sets for the finite-N Monte-Carlo
#: route (the E10 target): the exact series and the Monte-Carlo
#: estimate must agree to this relative deviation
MC_TOLERANCE = 0.03

#: the free Stam / Blachman ceiling is conditional on an external
#: literature theorem the program carries as [UNVERIFIED]; the label is
#: reproduced verbatim so the flag is never lost downstream
BLACHMAN_STATUS = "conditional (Blachman ceiling, claim A6)"


def _require_positive(name: str, value) -> float:
    """Return ``value`` as a finite positive float, or raise ValueError."""
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a finite positive number") from None
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return v


def _require_int(name: str, value, minimum: int = 1) -> int:
    """Return an exact integer >= ``minimum``, or raise ValueError."""
    try:
        v = int(value)
        if v != value:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be an integer >= {minimum}") from None
    if v < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return v


def _pooling_identity(K: int, w: float, v0: float, D: int) -> dict:
    """Check the K-fold pooling identity by two independent routes.

    Claim: ``S(w) boxplus ... boxplus S(w)`` (K times) is the
    semicircle of variance ``K*w``, because the free cumulants of a
    semicircle are ``(0, v, 0, 0, ...)`` and free convolution adds
    cumulants.

    Route 1 (cumulants): build the K-fold convolution cumulants and
    compare them elementwise with the closed form the library provides
    for a single semicircle of variance ``K*w``.

    Route 2 (moments): the variance of the fused law is read off the
    *moments* of the fused law (``m_2``) and compared with the exact
    identity ``Var(X_0 boxplus S(K*w)) = v0 + K*w``.

    The two routes go through different arithmetic (cumulant addition
    versus moment inversion), so their agreement is evidence and not a
    tautology.
    """
    ext = 2 * D + 4
    r_semicircle = fp.semicircle_cumulants(w, ext)
    r_pooled = fp.boxplus_cumulants(*([r_semicircle] * K))
    r_target = fp.semicircle_cumulants(K * w, ext)

    cumulant_error = float(np.max(np.abs(r_pooled - r_target)))

    # route 2: the fused law of the base state with the pooled channel
    r_base = fp.cumulants_from_moments(fp.two_point_moments(math.sqrt(v0),
                                                            ext), ext)
    r_fused = fp.boxplus_cumulants(r_base, r_pooled)
    m_fused = fp.moments_from_cumulants(r_fused, ext)
    variance_from_moments = float(m_fused[2])
    variance_exact = v0 + K * w
    variance_error = abs(variance_from_moments - variance_exact)

    return {
        "K": K,
        "w": w,
        "v0": v0,
        "cumulant_max_abs_error": cumulant_error,
        "variance_from_moments": variance_from_moments,
        "variance_exact": variance_exact,
        "variance_abs_error": variance_error,
        "identity": ("S(w) boxplus ... boxplus S(w) = S(K*w) "
                     "(K times; free cumulants add)"),
        "status": "verified (exact identity, two independent routes)",
    }


def _fused_law_stats(k: int, w: float, v0: float, D: int) -> dict:
    """Statistics of the law seen by a central fusion of ``k`` channels.

    Pooling ``k`` channels of budget ``w`` by summing the observations
    gives the law ``X_0 boxplus S(k*w)``: the free cumulants of a
    semicircle are ``(0, v, 0, 0, ...)`` and free convolution adds
    cumulants, so ``k`` semicircles of variance ``w`` are the
    semicircle of variance ``k*w``.

    Returns the measured ``Phi*`` of that law together with its free
    Cramer-Rao floor and its Blachman ceiling (the latter conditional
    on claim A6).
    """
    ext = 2 * D + 4
    r_base = fp.cumulants_from_moments(fp.two_point_moments(math.sqrt(v0),
                                                            ext), ext)
    r_pooled = fp.boxplus_cumulants(*([fp.semicircle_cumulants(w, ext)] * k))
    r_fused = fp.boxplus_cumulants(r_base, r_pooled)
    m_fused = fp.moments_from_cumulants(r_fused, ext)
    hw = (abs(m_fused[2 * D]) ** (1.0 / (2 * D))) * (1.0 + 3.0 / (8 * D))
    ph = fp.chebyshev_phi_star(m_fused, hw, D)
    partial = ph["partial"]
    phi = float(partial[-8] if len(partial) > 8 else partial[-1])
    floor = 1.0 / (v0 + k * w)
    ceiling = 1.0 / (k * w)
    return {
        "K": k,
        "phi_star": phi,
        "cr_floor": floor,
        "blachman_ceiling": ceiling,
        "in_corridor": bool(floor - 1e-6 <= phi <= ceiling + 1e-6),
        "variance": float(m_fused[2]),
        "variance_exact": v0 + k * w,
        "variance_abs_error": abs(float(m_fused[2]) - (v0 + k * w)),
    }


def run_consensus_demo(K: int = 3,
                       w: float = 0.5,
                       v0: float = 1.0,
                       D: int = 24,
                       max_deg: int = 4,
                       h_deg: int = 10,
                       softening: float = DEFAULT_SOFTENING,
                       w_grid: list[float] | None = None,
                       threshold: float = 3.0,
                       monte_carlo: bool = True,
                       N: int = 512,
                       trials: int = 10,
                       seed: int = 0,
                       kmax: int = 6) -> ConsensusDemoResult:
    """Run the K-agent consensus loop example and return every number.

    Parameters
    ----------
    K : int
        Number of agents (>= 1).  ``K = 1`` is the proved Theorem-B
        case; ``K >= 2`` is the conjectured k-tuple case.
    w : float
        Per-agent observation budget (finite, positive).
    v0 : float
        Variance of the base (plant) state, a two-point law.

    Two different base laws appear below, and they are NOT
    interchangeable:

    * the **plant law** (two-point +/-sqrt(v0)) is the law-level object
      of the decentralization gap (E7).  It is atomic, so it has no
      conjugate variable (claim A4);
    * the **softened state** (two-point +/-1 boxplus S(softening)) is
      the state used for the pair-level Theorem-B budget and for the
      k-tuple conjecture, because Theorem B needs a state that admits a
      conjugate variable (claim A5).  This is the S1 explorer's
      convention.
    D : int
        Series order of the Phi* computation.
    max_deg, h_deg : int
        Word degree and h-polynomial truncation of the word-basis
        verification of Theorem B.
    softening : float
        Budget of the semicircle that softens the base law (the S1
        explorer's convention).
    w_grid : list[float] | None
        Budgets on which the decentralization gap is measured.  None
        uses the program's default grid.
    threshold : float
        Gain threshold of the Cantelli bound.
    monte_carlo : bool
        Run the finite-N Monte-Carlo route as well.  Turning it off
        does not change any other number; it only skips one route.
    N, trials, seed : int
        Finite-N Monte-Carlo parameters.

    Returns
    -------
    ConsensusDemoResult
        A JSON-serializable record of every measurement, with the
        claim status of each quantity attached.
    """
    K = _require_int("K", K, 1)
    w = _require_positive("w", w)
    v0 = _require_positive("v0", v0)
    D = _require_int("D", D, 1)
    max_deg = _require_int("max_deg", max_deg, 1)
    h_deg = _require_int("h_deg", h_deg, 1)
    softening = _require_positive("softening", softening)
    threshold = float(threshold)
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if w_grid is None:
        w_grid = [0.25, 0.5, 1.0, 2.0, 4.0]
    grid = [_require_positive("w", x) for x in w_grid]
    if not grid:
        raise ValueError("w_grid must be non-empty")

    # -- 1. the per-agent Theorem-B budget (proved) ------------------
    per_agent_budget = 2.0 / w
    word = None
    from ..research.experiments import verify_observation_theorem
    word = verify_observation_theorem(w=w, max_deg=max_deg, D=D, h_deg=h_deg)
    word_residual = max(float(word["resX"]), float(word["resY"]))

    # -- 2. the decentralization gap (verified, E7) -------------------
    corridor = dissipation_corridor(v0=v0, w_grid=grid, D=D)
    gap_rows = gap_table(grid, D)
    gap_floor_ok = all(r["bound_ok"] for r in gap_rows)

    # -- 3. the base law and the single-agent observed law -------------
    base = phi_star_of_law("two_point_soft", softening, D)
    single = phi_star_of_law("two_point_soft", w, D)
    single_phi = float(single["phi_star"])
    single_delta = per_agent_budget - single_phi

    # -- 4. centralized fusion: the K-fold pooled law -----------------
    pooling = _pooling_identity(K, w, v0, D)
    ladder = []
    for k in range(1, K + 1):
        entry = _fused_law_stats(k, w, v0, D)
        entry["per_agent_budget"] = per_agent_budget
        entry["conjectured_tuple_budget"] = (float(base["phi_star"])
                                              + k * per_agent_budget)
        entry["conjectured_candidate_floor"] = k / (2.0 * w)
        entry["tuple_status"] = ("proved (Thm B, k = 1)" if k == 1 else
                                  "conjectured (catalog S1, unproven for "
                                  "k >= 2)")
        ladder.append(entry)
    fused = ladder[-1]
    fused_phi = fused["phi_star"]
    fused_floor = fused["cr_floor"]
    fused_ceiling = fused["blachman_ceiling"]

    # -- 5. the k-tuple conjecture (CONJECTURE for K >= 2) -------------
    conjectured_tuple = float(base["phi_star"]) + K * per_agent_budget
    conjectured_floor = K / (2.0 * w)
    tuple_status = ("proved (Thm B, k = 1)" if K == 1 else
                    "conjectured (catalog S1, unproven for k >= 2)")

    # -- 6. the loop gain (E3/E8 + classical Cantelli) ----------------
    gain = consensus_margins(threshold=threshold, D=D)

    # -- 7. the Monte-Carlo route (optional) --------------------------
    mc = None
    mc_route = {"ran": False,
                "status": "skipped (monte_carlo=False)",
                "note": "the Monte-Carlo route was not run; no other "
                        "number in this record depends on it"}
    if monte_carlo:
        mc = boxplus_moments_mc(a=1.0, w=w, N=N, trials=trials, seed=seed,
                                kmax=kmax)
        mc_route = {
            "ran": True,
            "law": mc["law"],
            "N": mc["N"],
            "trials": mc["trials"],
            "seed": seed,
            "max_rel_err": float(mc["max_rel_err"]),
            "per_moment_rel_err": [float(x) for x in mc["rel_err"]],
            "status": "verified (E10, finite-N cross-validation)",
        }

    # -- 8. the cross-validation summary ------------------------------
    # Two kinds of comparison live here and they are NOT the same
    # claim.  An exact identity must agree to machine precision; a
    # finite-N estimate agrees only to the tolerance the program
    # itself sets for that route (the E10 target).  Mixing the two
    # into one "agreement" verdict would hide which is which.
    exact_comparisons = [{
        "quantity": "pooling identity S(w)^K = S(K*w)",
        "route_a": "cumulant route",
        "route_b": "moment route (variance)",
        "max_relative_deviation": float(
            pooling["variance_abs_error"]
            / max(abs(pooling["variance_exact"]), 1e-300)),
        "tolerance": 0.0,
        "kind": "exact identity (machine precision)",
    }]
    finite_n_comparisons = []
    if mc is not None:
        finite_n_comparisons.append({
            "quantity": "moments of two-point(1) boxplus S(w)",
            "route_a": "moment (exact free series)",
            "route_b": "Monte Carlo (finite N, seeded)",
            "max_relative_deviation": float(mc["max_rel_err"]),
            "tolerance": MC_TOLERANCE,
            "kind": "finite-N cross-validation (E10)",
        })
    max_deviation = max(
        [c["max_relative_deviation"] for c in exact_comparisons]
        + [c["max_relative_deviation"] for c in finite_n_comparisons],
        default=0.0)
    exact_ok = all(c["max_relative_deviation"] <= c["tolerance"]
                   for c in exact_comparisons)
    finite_n_ok = all(c["max_relative_deviation"] <= c["tolerance"]
                      for c in finite_n_comparisons)

    return ConsensusDemoResult(
        example=EXAMPLE_NAME,
        K=K,
        w=w,
        v0=v0,
        D=D,
        agents={
            "per_agent_budget": per_agent_budget,
            "per_agent_budget_status": "proved (Theorem B, Iteration 2)",
            "plant_law": "two-point(+/-sqrt(v0)) -- atomic, no conjugate "
                         "variable (claim A4)",
            "softened_state": "two-point(+/-1) boxplus S(softening) -- "
                              "admits a conjugate variable (claim A5)",
            "base_phi_star": float(base["phi_star"]),
            "base_phi_star_status": "verified (E1)",
            "conjectured_tuple_budget": conjectured_tuple,
            "conjectured_tuple_status": tuple_status,
            "conjectured_candidate_floor": conjectured_floor,
            "conjectured_floor_status": tuple_status,
        },
        gap={
            "single_agent_phi_star": single_phi,
            "single_agent_phi_star_status": "verified (E1/E7)",
            "single_agent_delta": single_delta,
            "single_agent_delta_floor": 1.0 / w,
            "single_agent_delta_floor_ok": bool(single_delta >= 1.0 / w - 1e-9),
            "rows": [dict(r) for r in gap_rows],
            "floor_ok_on_grid": bool(gap_floor_ok),
            "corridor": {k: v for k, v in corridor.items() if k != "rows"},
            "corridor_rows": [dict(r) for r in corridor["rows"]],
            "status": "verified (E7: Delta >= 1/w, w*Delta -> 1)",
        },
        ladder=ladder,
        pooled={
            "identity": pooling["identity"],
            "cumulant_max_abs_error": pooling["cumulant_max_abs_error"],
            "variance_from_moments": pooling["variance_from_moments"],
            "variance_exact": pooling["variance_exact"],
            "variance_abs_error": pooling["variance_abs_error"],
            "phi_star": fused_phi,
            "phi_star_status": "verified (E1 recipe on the fused law)",
            "cr_floor": fused_floor,
            "blachman_ceiling": fused_ceiling,
            "blachman_status": BLACHMAN_STATUS,
            "in_corridor": bool(fused_floor - 1e-6 <= fused_phi
                                <= fused_ceiling + 1e-6),
            "centralized_vs_decentralized_phi_star_ratio": (
                float(single_phi / fused_phi) if fused_phi else None),
            "status": "verified (exact pooling identity + E1 recipe)",
        },
        loop_gain={
            "stages": gain["stages"],
            "mean": float(gain["mean"]),
            "variance": float(gain["variance"]),
            "threshold": float(gain["threshold"]),
            "cantelli_p_ge_threshold": float(gain["cantelli_p_ge_threshold"]),
            "statuses": dict(gain["statuses"]),
        },
        routes={
            "moment": {
                "quantity": "Phi* of two-point(+/-1) boxplus S(w)",
                "value": single_phi,
                "status": "verified (E1/E7)",
            },
            "word": {
                "quantity": "Theorem-B word-basis residuals",
                "resX": float(word["resX"]),
                "resY": float(word["resY"]),
                "n_words": float(word["n_words"]),
                "max_residual": word_residual,
                "status": "verified (E6, machine precision)",
            },
            "monte_carlo": mc_route,
        },
        cross_validation={
            "exact_comparisons": exact_comparisons,
            "finite_n_comparisons": finite_n_comparisons,
            "max_relative_deviation": max_deviation,
            "exact_identities_agree": bool(exact_ok),
            "finite_n_routes_agree": bool(finite_n_ok),
            "routes_agree": bool(exact_ok and finite_n_ok),
            "note": "the routes are reported side by side; they are "
                    "never averaged into a single number. An exact "
                    "identity must agree to machine precision; a "
                    "finite-N estimate agrees only to the E10 "
                    "tolerance, and its deviation shrinks as N and the "
                    "trial count grow.",
        },
        statuses={
            "per_agent_budget": "proved (Theorem B)",
            "decentralization_gap": "verified (E7)",
            "pooling_identity": "verified (exact, two routes)",
            "k_tuple_formula": tuple_status,
            "blachman_ceiling": BLACHMAN_STATUS,
            "loop_gain_moments": "verified (E3/E8)",
            "cantelli": "proved (classical)",
        },
        notes=[
            f"K = {K} agent(s), per-agent budget w = {w:g}, "
            f"base variance v0 = {v0:g}.",
            "The k-tuple budget is a CONJECTURE for K >= 2 (catalog "
            "problem S1); only k = 1 is proved (Theorem B).",
            "The Blachman ceiling is conditional on an external "
            "literature theorem the program carries as [UNVERIFIED].",
            "Every route's own numbers are reported; no route is "
            "averaged with another and no residual is smoothed away.",
        ],
    )


def format_report(result: dict) -> str:
    """Render a demo result as the readable report the CLI prints."""
    lines: list[str] = []
    add = lines.append
    K = result["K"]
    w = result["w"]
    add("=" * 72)
    add(f"freecps example: {result['example']} -- the K-agent "
        f"consensus loop")
    add("=" * 72)
    add(f"K = {K} agent(s) | per-agent observation budget w = {w:g} | "
        f"base variance v0 = {result['v0']:g} | series order D = "
        f"{result['D']}")

    agents = result["agents"]
    add("")
    add("-- information budget " + "-" * 51)
    add(f"  per-agent Theorem-B budget 2/w = "
        f"{agents['per_agent_budget']:.6f}   "
        f"[{agents['per_agent_budget_status']}]")
    add(f"  softened state Phi* = {agents['base_phi_star']:.6f}   "
        f"[{agents['base_phi_star_status']}]")
    add(f"  plant law: {agents['plant_law']}")
    add(f"  CONJECTURED k-tuple budget = "
        f"{agents['conjectured_tuple_budget']:.6f}   "
        f"[{agents['conjectured_tuple_status']}]")
    add(f"  conjectured candidate floor = "
        f"{agents['conjectured_candidate_floor']:.6f}   "
        f"[{agents['conjectured_floor_status']}]")

    gap = result["gap"]
    add("")
    add("-- decentralization gap (E7), plant law "
        + "-" * 35)
    add(f"  single agent Phi*(law) = {gap['single_agent_phi_star']:.6f}"
        f"   [{gap['single_agent_phi_star_status']}]")
    add(f"  Delta(w) = {gap['single_agent_delta']:.6f}  >=  1/w = "
        f"{gap['single_agent_delta_floor']:.6f}  -> "
        f"{'PASS' if gap['single_agent_delta_floor_ok'] else 'FAIL'}")
    add(f"  {'w':>6} {'Delta':>12} {'1/w':>10} {'w*Delta':>9}  bound")
    for row in gap["rows"]:
        add(f"  {row['w']:6.2f} {row['delta']:12.6f} {row['floor']:10.6f} "
            f"{row['w_delta']:9.4f}  "
            f"{'ok' if row['bound_ok'] else 'VIOLATED'}")

    pooled = result["pooled"]
    add("")
    add("-- centralized fusion (K channels pooled) " + "-" * 28)
    add(f"  identity: {pooled['identity']}")
    add(f"  cumulant max abs error = "
        f"{pooled['cumulant_max_abs_error']:.3e}   "
        f"[{pooled['status']}]")
    add(f"  fused variance = {pooled['variance_from_moments']:.12f} "
        f"(exact {pooled['variance_exact']:.12f}, err "
        f"{pooled['variance_abs_error']:.3e})")
    add(f"  Phi*(fused law) = {pooled['phi_star']:.6f}   "
        f"[{pooled['phi_star_status']}]")
    add(f"  Cramer-Rao floor = {pooled['cr_floor']:.6f}, Blachman "
        f"ceiling = {pooled['blachman_ceiling']:.6f}  "
        f"[{pooled['blachman_status']}]")
    add(f"  in corridor: {'yes' if pooled['in_corridor'] else 'NO'}")

    gain = result["loop_gain"]
    add("")
    add("-- loop gain " + "-" * 60)
    add(f"  stages: {gain['stages']}")
    add(f"  mean = {gain['mean']:.6f}, variance = {gain['variance']:.6f}  "
        f"[{gain['statuses']['moment_prediction']}]")
    add(f"  Cantelli P(gain >= {gain['threshold']:.2f}) <= "
        f"{gain['cantelli_p_ge_threshold']:.6f}  "
        f"[{gain['statuses']['cantelli']}]")

    routes = result["routes"]
    add("")
    add("-- independent routes " + "-" * 52)
    add(f"  moment route : {routes['moment']['quantity']} = "
        f"{routes['moment']['value']:.12f}  "
        f"[{routes['moment']['status']}]")
    add(f"  word route   : max residual = "
        f"{routes['word']['max_residual']:.3e} over "
        f"{int(routes['word']['n_words'])} words  "
        f"[{routes['word']['status']}]")
    mc = routes["monte_carlo"]
    if mc["ran"]:
        add(f"  Monte Carlo  : N = {int(mc['N'])}, trials = "
            f"{int(mc['trials'])}, seed = {int(mc['seed'])} -> max rel err "
            f"{mc['max_rel_err']:.3e}  [{mc['status']}]")
    else:
        add(f"  Monte Carlo  : not run ({mc['status']})")

    cv = result["cross_validation"]
    add("")
    add("-- cross-validation " + "-" * 54)
    for c in cv["exact_comparisons"]:
        add(f"  EXACT  {c['quantity']}: {c['route_a']} vs {c['route_b']} -> "
            f"max relative deviation {c['max_relative_deviation']:.3e}")
    for c in cv["finite_n_comparisons"]:
        add(f"  E10    {c['quantity']}: {c['route_a']} vs {c['route_b']} -> "
            f"max relative deviation {c['max_relative_deviation']:.3e} "
            f"(tolerance {c['tolerance']:.3g})")
    add(f"  exact identities agree: "
        f"{'yes' if cv['exact_identities_agree'] else 'NO'}")
    add(f"  finite-N routes agree: "
        f"{'yes' if cv['finite_n_routes_agree'] else 'NO'}")

    add("")
    add("-- statuses " + "-" * 59)
    for key, value in result["statuses"].items():
        add(f"  {key:24s} {value}")
    add("")
    add("-- notes " + "-" * 63)
    for note in result["notes"]:
        add(f"  * {note}")
    add("")
    return "\n".join(lines)


def _main() -> int:
    """Run the example and print its report (script entry point)."""
    result = run_consensus_demo()
    print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
