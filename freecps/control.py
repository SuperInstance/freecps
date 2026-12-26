"""control.py — control-theory experiments layer for freecps.

Three experiments operationalize the program's control loop, in which
the free Fisher information Phi* serves as a Lyapunov-type quantity for
decentralized feedback loops:

1. ``dissipation_corridor`` — the dissipation corridor for the
   observation-channel flow X_t = X_0 ⊞ S(w): the loop spends
   observation budget w (a semicircle of variance w is free-convolved
   onto the base law X_0).  Phi*(X_t) is squeezed between the free
   Cramer-Rao floor 1/(Var(X_0) + w) and the Blachman ceiling 1/w, and
   the decentralization gap Delta(w) = 2/w - Phi*(X_t) satisfies
   w·Delta(w) -> 1 as the budget w grows (E7).

2. ``consensus_margins`` — random-gain consensus margins: the loop gain
   of a k-stage cascade is the product law whose S-transform is the
   product of the stage S-transforms (E3/E8).  The predicted moments
   feed a Cantelli (one-sided Chebyshev) upper bound on the probability
   that the loop gain crosses a threshold.

3. ``k_sensor_budget`` — the k-sensor coordination-budget explorer for
   open problem S1.  This is a CONJECTURE explorer: the k-tuple formula
   Phi*(X; Y_1..Y_k) = Phi*(X) + k*(2/w) for a free k-sensor array is
   UNPROVEN for k >= 2 and is labeled as such everywhere; only the
   k = 1 budget 2/w is proved (Theorem B, Iteration 2).

Charter discipline: every returned dict carries explicit claim-status
strings ('verified', 'conditional', 'conjectured', 'proved') so that
nothing is silently promoted.  All outputs are JSON-serializable plain
Python (float / int / bool / str / list / dict).

Since 1.2.0 the returned mappings are typed result records (see
``freecps.results``): each is a dataclass that *is* a dict, so the
1.1.0 access convention (``out["rows"][0]["w"]``) and the JSON
serialization are unchanged, while attribute access is now available.
"""

from __future__ import annotations

import math

from . import freeprob as fp
from .research.experiments import cascade_moments, phi_star_of_law
from .results import (
    ConsensusMarginsResult,
    CorridorRow,
    DissipationCorridorResult,
    KSensorBudgetResult,
    KSensorRow,
)

__all__ = ["consensus_margins", "dissipation_corridor", "k_sensor_budget"]

#: slack for the corridor membership test (numerical tail truncation)
_CORRIDOR_TOL = 1e-6


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _integer_at_least(value, name: str, minimum: int = 1) -> int:
    """Return an exact integer at least ``minimum``, or raise ValueError."""
    try:
        result = int(value)
        if result != value:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be an integer >= {minimum}") from None
    if result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return result


def _phi_flow_two_point(a: float, w: float, D: int) -> float:
    """Phi* of (two-point ±a) ⊞ S(w) via the E1 recipe.

    Same pipeline as ``phi_star_of_law('two_point_soft', ...)`` — which
    hardcodes a = 1 — for an arbitrary atom radius a: cumulants add
    under ⊞, moments from cumulants, support halfwidth from the (2D)-th
    root of m_{2D} (with the +3/(8D) safety margin), Chebyshev basis +
    Gram-Schmidt Phi* partial sums, and the partial[-8] tail convention
    of E1 (the last 8 partial sums are discarded as burn-in).
    """
    ext = 2 * D + 4
    r = fp.boxplus_cumulants(
        fp.cumulants_from_moments(fp.two_point_moments(a, ext), ext),
        fp.semicircle_cumulants(w, ext))
    m = fp.moments_from_cumulants(r, ext)
    hw = abs(m[2 * D]) ** (1.0 / (2 * D)) * (1.0 + 3.0 / (8 * D))
    ph = fp.chebyshev_phi_star(m, hw, D)
    partial = ph["partial"]
    value, _tail_applied = fp.phi_star_estimate(partial)
    return float(value)


def _corridor_row(v0: float, w: float, phi_flow: float) -> CorridorRow:
    """One row of the dissipation corridor table."""
    floor = 1.0 / (v0 + w)        # free Cramer-Rao: Phi* >= 1/Var
    ceiling = 1.0 / w              # Blachman / free Stam: Phi* <= 1/w
    return CorridorRow(
        w=w,
        phi_flow=phi_flow,
        cr_floor=floor,
        blachman_ceiling=ceiling,
        w_delta=2.0 - w * phi_flow,   # E7: w*Delta -> 1
        in_corridor=bool(floor - _CORRIDOR_TOL <= phi_flow
                         <= ceiling + _CORRIDOR_TOL),
    )


# ----------------------------------------------------------------------
# experiment 1: the dissipation corridor
# ----------------------------------------------------------------------
def dissipation_corridor(v0: float = 1.0,
                         w_grid: list[float] | None = None,
                         D: int = 32) -> DissipationCorridorResult:
    """Dissipation corridor for the observation-channel flow.

    The loop's observation channel spends budget w: the base law X_0
    (two-point ±sqrt(v0), variance v0) is driven along the free heat
    flow X_t = X_0 ⊞ S(w).  For each w on the grid the table reports
    the measured Phi*(X_t) ('phi_flow', E1/E7-verified numerics), the
    free Cramer-Rao floor 1/(v0 + w), the Blachman ceiling 1/w
    (conditional on claim A6), the gap statistic w_delta = 2 - w*Phi*
    (limit 1 by E7), and whether the measured value stays inside the
    corridor.

    v0 == 1.0 uses the validated ``phi_star_of_law('two_point_soft', w)``
    path; any other v0 recomputes the moments from two_point_moments(
    sqrt(v0)) through the same recipe (the library call hardcodes ±1).
    """
    D = _integer_at_least(D, "D")
    v0 = float(v0)
    if not math.isfinite(v0) or v0 <= 0.0:
        raise ValueError("v0 must be finite and positive")
    if w_grid is None:
        w_grid = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    ws = [float(w) for w in w_grid]
    if not ws:
        raise ValueError("w_grid must be non-empty")
    if any(not math.isfinite(w) or w <= 0.0 for w in ws):
        raise ValueError("every w in w_grid must be finite and positive")

    rows: list[CorridorRow] = []
    if v0 == 1.0:
        # validated path: base law two-point ±1 (hardcoded in the library)
        for w in ws:
            phi = float(phi_star_of_law("two_point_soft", w, D)["phi_star"])
            rows.append(_corridor_row(v0, w, phi))
    else:
        # general base law two-point ±sqrt(v0): same recipe, computed here
        a = v0 ** 0.5
        for w in ws:
            rows.append(_corridor_row(v0, w, _phi_flow_two_point(a, w, D)))

    w_delta_limit = max(rows, key=lambda r: r["w"])["w_delta"]
    return DissipationCorridorResult(
        v0=v0,
        rows=rows,
        w_delta_limit=float(w_delta_limit),
        statuses={
            "phi_values": "verified (E1/E7)",
            "corridor": "conditional (Blachman ceiling, claim A6)",
        },
    )


# ----------------------------------------------------------------------
# experiment 2: random-gain consensus margins
# ----------------------------------------------------------------------
def consensus_margins(stages: list[tuple[str, float]] | None = None,
                       threshold: float = 3.0,
                       D: int = 24) -> ConsensusMarginsResult:
    """Cantelli gain-crossing margin for a random-gain consensus loop.

    The loop gain of the cascade is the product law with S-transform
    S_{A1} · ... · S_{Ak} (E3/E8-verified prediction, cascade_moments).
    From the predicted moments m1..m4 the table carries the mean, the
    variance, and the Cantelli (one-sided Chebyshev) upper bound

        P(gain >= threshold) <= var / (var + (threshold - mean)^2)

    (proved, classical; the bound is 1.0 when threshold <= mean).
    Default stages are the E8 anchor trio with mean exactly 2.45.
    """
    if stages is None:
        stages = [("wishart", 0.5), ("two_block", 2.5), ("two_block", 1.8)]
    D = _integer_at_least(D, "D", 4)
    stages = [(str(kind), float(p)) for kind, p in stages]
    if not stages:
        raise ValueError("stages must be non-empty")
    if any(not math.isfinite(p) for _, p in stages):
        raise ValueError("every stage parameter must be finite")
    threshold = float(threshold)
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")

    out = cascade_moments(stages, D)
    m = out["moments"]
    mean = float(m[1])
    var = m[2] - mean * mean
    cantelli = (var / (var + (threshold - mean) ** 2)
                if threshold > mean else 1.0)

    return ConsensusMarginsResult(
        stages=[list(stage) for stage in stages],
        mean=mean,
        variance=float(var),
        threshold=threshold,
        cantelli_p_ge_threshold=float(cantelli),
        moments_1_to_4=[float(x) for x in m[1:5]],
        statuses={
            "moment_prediction": "verified (E3/E8)",
            "cantelli": "proved (classical)",
        },
    )


# ----------------------------------------------------------------------
# experiment 3: k-sensor coordination budget (S1 conjecture explorer)
# ----------------------------------------------------------------------
def k_sensor_budget(k: int = 2,
                    w: float | None = None,
                    w_grid: list[float] | None = None,
                    D: int = 24) -> KSensorBudgetResult:
    """Coordination-budget explorer for catalog problem S1.  CONJECTURE.

    Base observation channel budget per sensor: 2/w (Theorem B, proved
    for k = 1).  The k-tuple conjecture under exploration:

        Phi*(X; Y_1..Y_k) = Phi*(X) + k * (2/w)      [UNPROVEN for k >= 2]

    The base law is the softened two-point ±1 ⊞ S(0.2) (E1: Phi* about
    2.56), so every row reports the CONJECTURED tuple value
    phi_star_X + k*2/w and the candidate floor k/(2w).  Nothing in this
    output is a verified prediction for k >= 2: the row-level 'status'
    strings and the top-level 'statuses' / 'note' say so explicitly.
    """
    D = _integer_at_least(D, "D")
    k = _integer_at_least(k, "k")
    if w is not None:
        grid = [float(w)]
    elif w_grid is not None:
        grid = [float(x) for x in w_grid]
    else:
        grid = [0.25, 0.5, 1.0, 2.0, 4.0]
    if not grid:
        raise ValueError("w_grid must be non-empty")
    if any(not math.isfinite(x) or x <= 0.0 for x in grid):
        raise ValueError("every w must be finite and positive")

    phi_star_x = float(phi_star_of_law("two_point_soft", 0.2, D)["phi_star"])
    row_status = ("proved (Thm B) for k=1" if k == 1 else
                  "conjectured (catalog S1, k-tuple formula unproven for k>=2)")

    rows: list[KSensorRow] = []
    for wv in grid:
        budget = k * 2.0 / wv
        rows.append(KSensorRow(
            k=k,
            w=wv,
            phi_star_X=phi_star_x,
            conjectured_phi_tuple=phi_star_x + budget,
            budget=budget,
            candidate_floor=k / (2.0 * wv),
            status=row_status,
        ))

    return KSensorBudgetResult(
        k=k,
        rows=rows,
        statuses={
            "tuple_formula": "conjectured (catalog S1)",
            "budget": "conjectured (follows from tuple formula)",
            "theorem_B_k1": "proved (Thm B, Iteration 2)",
        },
        target="S1",
        note=("CONJECTURE explorer (catalog problem S1): the k-tuple "
              "formula Phi*(X; Y_1..Y_k) = Phi*(X) + k*(2/w) is proved "
              "only for k = 1 (Theorem B); for k >= 2 it is unproven, "
              "so every 'conjectured_phi_tuple' below is a conjecture, "
              "not a verified prediction."),
    )
