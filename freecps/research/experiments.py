"""Experiments E1-E10 as importable, reproducible functions.

Each function returns a plain dict (JSON-serializable) of results and
prints a short log.  They wrap the validated core numerics of
``freeprs.freeprob`` / ``freeprs.freepair``.  The finite-N Monte-Carlo
route (E10) lives in ``freeprs.simulate``; it and the control
experiments are registered into the iteration engine's EXPERIMENTS
registry lazily (see ``freeprs/research/iterate.py::extend_registry``).

Since 1.2.0 the returned mappings are typed result records (see
``freeprs.results``): each is a dataclass that *is* a dict, so the
1.1.0 access convention (``out["phi_star"]``) and the JSON
serialization are unchanged, while ``out.phi_star`` is now available
and type-checked.
"""

from __future__ import annotations

import math

import numpy as np

from .. import freepair as fpp
from .. import freeprob as fp
from ..results import (
    CascadeMomentsResult,
    GapRow,
    ObservationTheoremResult,
    PhiStarResult,
    Result,
)

__all__ = [
    "EXPERIMENTS",
    "cascade_moments",
    "gap_table",
    "phi_star_of_law",
    "verify_observation_theorem",
]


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


# ----------------------------------------------------------------------
def phi_star_of_law(law: str = "semicircle", v: float = 0.5,
                    D: int = 24) -> PhiStarResult:
    """E1-style: Phi* of a named law via Chebyshev-Gram-Schmidt.

    law in {semicircle, two_point_soft, arcsine_soft}; the two *_soft
    variants add a semicircle of variance v (the softening budget) to
    the fixed base law (two-point +/-1 / centered arcsine).
    """
    D = _integer_at_least(D, "D")
    v = float(v)
    if not math.isfinite(v) or v <= 0:
        raise ValueError("v must be finite and positive")
    if law == "semicircle":
        r = fp.semicircle_cumulants(v, 2 * D + 2)
        exact = 1.0 / v
    elif law == "two_point_soft":
        r2 = fp.cumulants_from_moments(
            fp.two_point_moments(1.0, 2 * D + 2), 2 * D + 2)
        r = fp.boxplus_cumulants(r2, fp.semicircle_cumulants(v, 2 * D + 2))
        exact = None
    elif law == "arcsine_soft":
        ra = fp.cumulants_from_moments(
            fp.arcsine_centered_moments(0.5, 2 * D + 2), 2 * D + 2)
        r = fp.boxplus_cumulants(ra, fp.semicircle_cumulants(v, 2 * D + 2))
        exact = None
    else:
        raise ValueError(f"unknown law {law!r}")
    m = fp.moments_from_cumulants(r, 2 * D + 2)
    hw = (abs(m[2 * D]) ** (1.0 / (2 * D))) * (1.0 + 3.0 / (8 * D))
    ph = fp.chebyshev_phi_star(m, hw, D)
    val, tail_applied = fp.phi_star_estimate(ph["partial"])
    error = abs(val - exact) if exact is not None else None
    return PhiStarResult(
        law=law,
        v=v,
        phi_star=float(val),
        partial=ph["partial"].tolist(),
        halfwidth=float(hw),
        exact=exact,
        error=error,
        degenerate=bool(ph["degenerate"]),
        tail_convention_applied=bool(tail_applied),
    )


# ----------------------------------------------------------------------
def gap_table(w_grid: list[float] | None = None,
              D: int = 32) -> list[GapRow]:
    """E7-style: decentralization gap Delta = 2/w - Phi*(mu boxplus S_w).

    Returns a list of rows with the gap, the 1/w floor, and the
    bound check Delta >= 1/w.
    """
    D = _integer_at_least(D, "D")
    if w_grid is None:
        w_grid = [0.2, 0.5, 1.0, 2.0, 4.0]
    ws = [float(w) for w in w_grid]
    if not ws:
        raise ValueError("w_grid must be non-empty")
    if any(not math.isfinite(w) or w <= 0 for w in ws):
        raise ValueError("every w in w_grid must be finite and positive")
    r_base = fp.cumulants_from_moments(
        fp.two_point_moments(1.0, 2 * D + 2), 2 * D + 2)
    rows: list[GapRow] = []
    for w in ws:
        r = fp.boxplus_cumulants(r_base, fp.semicircle_cumulants(w, 2 * D + 2))
        m = fp.moments_from_cumulants(r, 2 * D + 2)
        hw = (abs(m[2 * D]) ** (1.0 / (2 * D))) * (1.0 + 3.0 / (8 * D))
        ph = fp.chebyshev_phi_star(m, hw, D)
        val, _tail_applied = fp.phi_star_estimate(ph["partial"])
        delta = 2.0 / w - val
        rows.append(GapRow(
            w=float(w),
            phi_flow=float(val),
            delta=float(delta),
            floor=1.0 / w,
            bound_ok=bool(delta >= 1.0 / w - 1e-9),
            w_delta=float(delta * w),
            degenerate=bool(ph["degenerate"]),
        ))
    return rows


# ----------------------------------------------------------------------
def verify_observation_theorem(w: float = 0.6, max_deg: int = 4,
                               D: int = 24, h_deg: int = 10
                               ) -> Result:
    """E6-style: word-basis verification of Theorem B for 2pt boxplus S(0.2).

    Checks the defining identities of the conjugate variables
        eta_X = h(X) - (Y - X)/w,   eta_Y = (Y - X)/w
    on all words of degree <= max_deg.
    """
    w = float(w)
    if not math.isfinite(w) or w <= 0:
        raise ValueError("w must be finite and positive")
    max_deg = _integer_at_least(max_deg, "max_deg")
    D = _integer_at_least(D, "D")
    h_deg = _integer_at_least(h_deg, "h_deg")
    rX = fp.boxplus_cumulants(
        fp.cumulants_from_moments(fp.two_point_moments(1.0, 82), 80),
        fp.semicircle_cumulants(0.2, 80))
    out = fpp.verify_observation_theorem(rX, 1.0 + 2 * np.sqrt(0.2), w,
                                         max_deg=max_deg, D=D, h_deg=h_deg)

    def _plain(v):
        if isinstance(v, tuple):
            return (str(v[0]), float(v[1]), float(v[2]))
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
        return v

    plain = {k: _plain(v) for k, v in out.items()}
    # The wrapper is a pass-through: the payload of the underlying
    # route is preserved exactly (keys, types and the keys whose value
    # is None), and the typed record is used when the route produced
    # the documented shape.
    return ObservationTheoremResult.from_mapping(plain)


# ----------------------------------------------------------------------
def cascade_moments(stages: list[tuple[str, float]] | None = None,
                    D: int = 24) -> CascadeMomentsResult:
    """E3/E8-style: free prediction of cascade moments.

    stages: list of (kind, param) with kind in {wishart, two_block};
    wishart param = aspect lambda of the mean-1 MP law (r_n = lam^(n-1)),
    two_block param = alpha (law {1, alpha} with equal weights).
    Returns the predicted moments of the product law S_{A1}...S_{Ak}.
    """
    D = _integer_at_least(D, "D")
    if stages is None:
        stages = [("wishart", 0.5), ("two_block", 2.5), ("two_block", 1.8)]
    stages = [(str(kind), float(p)) for kind, p in stages]
    if not stages:
        raise ValueError("stages must be non-empty")
    if any(not math.isfinite(p) for _, p in stages):
        raise ValueError("every stage parameter must be finite")
    S = None
    for kind, p in stages:
        if kind == "wishart":
            # mean-1 MP (E3/E8 convention): r_n = lam^(n-1).
            # One order of headroom: S[k] needs the moments through
            # m[k+1], so S up to D needs m through m[D+1].
            r = np.zeros(D + 2)
            for n in range(1, D + 2):
                r[n] = p ** (n - 1)
            m = fp.moments_from_cumulants(r, D + 1)
        elif kind == "two_block":
            m = np.zeros(D + 2)
            m[0] = 1.0
            for n in range(1, D + 2):
                m[n] = 0.5 * (1 + p ** n)
        else:
            raise ValueError(kind)
        Sk = fp.S_from_moments(m, D)
        S = Sk if S is None else fp.boxtimes_S(S, Sk, D)
    mP = fp.moments_from_S(S, D)
    return CascadeMomentsResult(
        stages=[list(s) for s in stages],
        moments=mP.tolist(),
        mean=float(mP[1]),
    )


#: experiment registry for the iteration engine
EXPERIMENTS = {
    "phi_star_of_law": phi_star_of_law,
    "gap_table": gap_table,
    "verify_observation_theorem": verify_observation_theorem,
    "cascade_moments": cascade_moments,
}
