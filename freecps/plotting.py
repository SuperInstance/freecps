"""plotting.py — visualization layer of the freecps workbench (v1.1.0).

Four flagship figures of the program, one function per figure:

1. ``plot_phi_convergence``     — the existence diagnostic: partial sums
   of Phi* versus the orthonormalization index n for three laws (the
   softened semicircle / two-point laws converge; the unsoftened
   centered arcsine diverges, i.e. no conjugate variable exists).
2. ``plot_gap_curve``           — the decentralization gap Delta(w)
   against the 1/w floor, plus the scaled statistic w*Delta(w) on a
   second axes (claim B5: w*Delta -> 1).
3. ``plot_dissipation_corridor`` — the corridor for Phi*(X_t) between
   the free Cramer-Rao floor and the Blachman ceiling (E7 / claim A6).
4. ``plot_theory_vs_simulation`` — exact free-probability series
   moments of two-point(a) boxplus S(w) versus seeded Monte-Carlo
   spectral moments at finite N (E10 cross-validation).
5. ``plot_consensus_loop`` — the K-agent consensus loop (the worked
   example of ``freecps.examples.consensus_loop``): the budget
   algebra on the left (the proved per-agent Theorem-B budget against
   the CONJECTURED k-tuple budget and floor) and the measured
   corridor of the fused law on the right.  It draws the example's own
   result, so the figure can never disagree with the printed numbers.

Conventions (project style, mandatory for every figure here):
* figures are created with ``constrained_layout=True``; tight_layout /
  subplots_adjust / savefig(bbox_inches='tight') are never used;
* legends live OUTSIDE the plot area (right of the axes, or below),
  never ``loc='best'``;
* English labels only; axis labels carry units where applicable; every
  axes has a title and a legend whenever it shows more than one artist;
* PNG output at dpi=150; every figure is closed after saving
  (``plt.close(fig)`` — no leaked figures); grid lines are subtle
  (``alpha=0.3``).

Determinism: all figures are fully deterministic; the only randomness
anywhere is inside the Monte-Carlo figure, which is seeded through
``boxplus_moments_mc(seed=...)``.  Every function returns a plain dict
``{'path': str, ...}`` with the key numbers used, creates parent
directories of ``path`` as needed, and NEVER raises on an empty grid
(an empty grid yields a labelled empty figure and NaN edge statistics
instead of an error).

The three Phi* curves of the existence diagnostic live on very
different scales: the two convergent laws flatten near 2.0-2.56 while
the unsoftened arcsine partial sums grow linearly to ~10x that value
(≈88 at D=24), which would squash the convergent curves into an
unreadable sliver on a linear axis.  ``plot_phi_convergence`` therefore
uses a log-scale y axis (stated here per the module contract); the
n=0 partial sum (exactly 0 for every law) is simply clipped by the
log axis, which is intended.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

from . import freeprob as fp
from .control import dissipation_corridor
from .research.experiments import gap_table, phi_star_of_law
from .simulate import boxplus_moments_mc

__all__ = [
    "plot_consensus_loop",
    "plot_dissipation_corridor",
    "plot_gap_curve",
    "plot_phi_convergence",
    "plot_theory_vs_simulation",
]


# ----------------------------------------------------------------------
# shared helpers
# ----------------------------------------------------------------------
def _save_png(fig, path):
    """Save ``fig`` to ``path`` (PNG, dpi=150) and close it.

    Creates parent directories when needed.  ``path`` may be str or
    os.PathLike; the normalized str is returned.
    """
    path = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _legend_outside(ax, **kw):
    """Project-style legend: outside the axes, anchored top-right."""
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), **kw)


# ----------------------------------------------------------------------
# 1. existence diagnostic
# ----------------------------------------------------------------------
def plot_phi_convergence(path, D=24, laws=None):
    """Existence diagnostic: partial sums of Phi* vs index n.

    Three laws on one axes (log-scale y, see module docstring):

    * ``semicircle`` — Phi* partial sums of S(0.5) via the E1 recipe of
      ``phi_star_of_law`` (moments -> auto-halfwidth
      |m[2D]|^(1/2D) * (1 + 3/(8D)) -> ``chebyshev_phi_star``); the
      partial sums sit on the exact value 1/v = 2.0, drawn as a dashed
      horizontal reference line.
    * ``two_point_soft`` — two-point +-1 boxplus S(0.2), same E1
      recipe; the partial sums converge to ≈2.56 (the E1 value).
    * ``arcsine`` — the UNSOFTENED centered arcsine on [-0.5, 0.5]
      (its true support halfwidth 0.5, not an auto halfwidth), computed
      via ``chebyshev_phi_star(arcsine_centered_moments(0.5, 2D+4),
      0.5, D)``: the partial sums diverge linearly (~8 per step), i.e.
      no conjugate variable exists and Phi* is infinite.

    The returned limits use the E1 tail convention (``phi_star_of_law``
    value = partial[-8], the 8th-from-last partial sum; the last 7
    discarded as burn-in);
    ``arcsine_terminal`` is the last partial sum computed before the
    Gram-Schmidt degenerates.

    Parameters
    ----------
    path : str or os.PathLike — PNG output path (parents created).
    D : int — orthonormalization depth (orders 0..D).
    laws : iterable or None — subset of {'semicircle', 'two_point_soft',
        'arcsine'} restricting which curves are DRAWN (None = all
        three).  The three key numbers are always computed and
        returned, whatever is drawn.  Unknown names raise ValueError;
        an empty iterable draws only the exact reference line.

    Returns
    -------
    dict with keys 'path', 'semicircle_limit' (= 2.0 up to ~1e-15),
    'two_point_soft_limit' (≈2.56), 'arcsine_terminal' (last, large
    partial sum of the divergent curve).
    """
    # --- data: all three laws are always computed (cheap, fixed contract)
    semi = phi_star_of_law("semicircle", 0.5, D)
    soft = phi_star_of_law("two_point_soft", 0.2, D)
    arc = fp.chebyshev_phi_star(fp.arcsine_centered_moments(0.5, 2 * D + 4),
                                0.5, D)
    semi_p = np.asarray(semi["partial"], dtype=float)
    soft_p = np.asarray(soft["partial"], dtype=float)
    arc_p = np.asarray(arc["partial"], dtype=float)

    if laws is None:
        laws = ("semicircle", "two_point_soft", "arcsine")
    laws = list(dict.fromkeys(laws))          # dedupe, keep order
    known = {"semicircle", "two_point_soft", "arcsine"}
    for name in laws:
        if name not in known:
            raise ValueError(f"unknown law {name!r}; "
                             f"expected a subset of {sorted(known)}")

    # --- figure
    fig, ax = plt.subplots(figsize=(8.5, 5.2), constrained_layout=True)
    if "semicircle" in laws:
        ax.plot(np.arange(len(semi_p)), semi_p, "o", color="tab:blue",
                ms=3.5, label="semicircle S(0.5): partial sums")
    if "two_point_soft" in laws:
        ax.plot(np.arange(len(soft_p)), soft_p, "s-", color="tab:orange",
                ms=3.5, lw=1.4,
                label="two-point ±1 ⊞ S(0.2): partial sums → ≈2.56")
    if "arcsine" in laws:
        ax.plot(np.arange(len(arc_p)), arc_p, "^-", color="tab:red",
                ms=3.5, lw=1.4,
                label="arcsine on [-0.5, 0.5] (unsoftened): diverges")
    ax.axhline(1.0 / 0.5, ls="--", lw=1.2, color="black",
               label="exact semicircle limit 1/v = 2.0")

    ax.set_yscale("log")
    ax.set_xlabel("orthonormalization index n")
    ax.set_ylabel("Phi* partial sum")
    # suptitle (not ax.set_title): the title is wider than the
    # legend-shrunken axes, and an axes-centered title would overflow
    # past the left canvas edge; constrained_layout reserves space for
    # the figure-level title instead.
    fig.suptitle(f"Existence diagnostic: partial sums of Phi* vs "
                 f"orthonormalization index (D = {D})")
    ax.grid(alpha=0.3)
    handles, _labels = ax.get_legend_handles_labels()
    if len(handles) > 1:
        _legend_outside(ax, frameon=False)

    out_path = _save_png(fig, path)
    return {"path": out_path,
            "semicircle_limit": float(semi["phi_star"]),
            "two_point_soft_limit": float(soft["phi_star"]),
            "arcsine_terminal": float(arc_p[-1])}


# ----------------------------------------------------------------------
# 2. decentralization gap
# ----------------------------------------------------------------------
def plot_gap_curve(path, w_grid=None, D=24):
    """Gap Delta(w) vs the 1/w floor, plus w*Delta(w) on second axes.

    Top panel (log-log): Delta(w) = 2/w − Phi*(X ⊞ S_w) from
    ``gap_table`` on a default log-spaced grid of 10 points w in
    [0.25, 8], together with the proved 1/w floor.  Bottom panel
    (shared log-x, linear y): the scaled statistic w*Delta(w) with the
    proved limit 1 (claim B5) as a dashed reference line.  A stacked
    second axes is chosen over twinx so that each panel keeps its own
    scale and legend without the two y-axes competing for the same
    right-hand margin.

    Never raises on an empty grid (empty labelled figure, NaN edge).

    Returns
    -------
    dict with keys 'path' and 'w_delta_edge' — w*Delta at the largest
    w on the grid (≈1.11 at w = 8 on the default grid, E7).
    """
    if w_grid is None:
        w_grid = np.logspace(np.log10(0.25), np.log10(8.0), 10)
    ws = [float(w) for w in w_grid]
    rows = gap_table(ws, D) if ws else []

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8.5, 6.2),
                                   constrained_layout=True)
    if rows:
        rows = sorted(rows, key=lambda r: r["w"])
        w = np.asarray([r["w"] for r in rows], dtype=float)
        delta = np.asarray([r["delta"] for r in rows], dtype=float)
        floor = np.asarray([r["floor"] for r in rows], dtype=float)
        w_delta = np.asarray([r["w_delta"] for r in rows], dtype=float)

        ax1.plot(w, delta, "o-", color="tab:blue", ms=4.5, lw=1.4,
                 label="Δ(w) = 2/w − Φ*(X ⊞ S_w)")
        ax1.plot(w, floor, "--", color="tab:green", lw=1.4,
                 label="floor 1/w (proved)")
        ax1.set_yscale("log")

        ax2.plot(w, w_delta, "o-", color="tab:orange", ms=4.5, lw=1.4,
                 label="w·Δ(w) (scaled gap)")
        ax2.axhline(1.0, ls="--", lw=1.4, color="black",
                    label="proved limit w·Δ(w) → 1 (claim B5)")
        # keep the limit line comfortably inside the panel
        lo = min(1.0, float(w_delta.min())) - 0.05
        hi = max(1.05, float(w_delta.max()) * 1.06)
        ax2.set_ylim(lo, hi)

    for a in (ax1, ax2):
        a.set_xscale("log")
        a.grid(alpha=0.3)
    ax1.set_ylabel("Δ(w) = 2/w − Φ*(X ⊞ S_w)")
    ax2.set_ylabel("scaled statistic w·Δ(w)")
    ax2.set_xlabel("observation budget w")
    fig.suptitle("Decentralization gap Δ(w): floor bound and the scaled "
                 "statistic w·Δ(w) (E7)")
    for a in (ax1, ax2):
        if a.get_legend_handles_labels()[0]:
            _legend_outside(a, frameon=False)

    edge = (max(rows, key=lambda r: r["w"])["w_delta"] if rows
            else float("nan"))
    out_path = _save_png(fig, path)
    return {"path": out_path, "w_delta_edge": float(edge)}


# ----------------------------------------------------------------------
# 3. dissipation corridor
# ----------------------------------------------------------------------
def plot_dissipation_corridor(path, v0=1.0, w_grid=None, D=32):
    """Dissipation corridor for Phi*(X_t), X_t = X_0 ⊞ S(w).

    From ``control.dissipation_corridor`` (default grid w = 0.25..8,
    log-spaced by 2x): the measured Phi* of the observation-channel
    flow on top of the shaded corridor between the free Cramer-Rao
    floor 1/(v0+w) and the Blachman ceiling 1/w (conditional, claim
    A6); both bounds are annotated in-plot.  Log-x (and log-y: the
    three curves span 0.11..4.0, and the floor/Phi* pinch at large w
    is the whole point).  The title flags a corridor violation if any
    grid point falls outside the band.

    Never raises on an empty grid (empty labelled figure, vacuous
    ``all_in_corridor`` = True, NaN ``w_delta_limit``).

    Returns
    -------
    dict with keys 'path', 'all_in_corridor' (bool), 'w_delta_limit'
    (w*Delta at the largest w; ≈1.11 at w = 8, E7).
    """
    if w_grid is None:
        w_grid = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    ws = [float(w) for w in w_grid]
    if ws:
        out = dissipation_corridor(v0=v0, w_grid=ws, D=D)
        rows = out["rows"]
        w_delta_limit = float(out["w_delta_limit"])
    else:
        rows, w_delta_limit = [], float("nan")
    all_in = bool(all(r["in_corridor"] for r in rows))   # vacuous: True

    fig, ax = plt.subplots(figsize=(8.5, 5.6), constrained_layout=True)
    if rows:
        rows = sorted(rows, key=lambda r: r["w"])
        w = np.asarray([r["w"] for r in rows], dtype=float)
        floor = np.asarray([r["cr_floor"] for r in rows], dtype=float)
        ceil = np.asarray([r["blachman_ceiling"] for r in rows], dtype=float)
        phi = np.asarray([r["phi_flow"] for r in rows], dtype=float)

        ax.fill_between(w, floor, ceil, color="tab:green", alpha=0.18,
                        label="dissipation corridor band")
        ax.plot(w, ceil, "--", color="tab:red", lw=1.3,
                label="Blachman ceiling 1/w")
        ax.plot(w, floor, "--", color="tab:green", lw=1.3,
                label="free Cramer-Rao floor 1/(v₀+w)")
        ax.plot(w, phi, "o-", color="tab:blue", ms=4.5, lw=1.6,
                label="measured Φ*(X_t) (E1/E7-verified)")
        ax.set_xscale("log")
        ax.set_yscale("log")

        # in-plot annotation of the two bounds (arrows into empty space)
        i_fl = min(1, len(w) - 1)                  # near the left edge
        i_ce = max(len(w) // 3, 0)                 # ~1/3 into the grid
        ax.annotate("free Cramer-Rao floor",
                    xy=(w[i_fl], floor[i_fl]),
                    xytext=(w[i_fl] * 1.4, floor[i_fl] * 0.40),
                    fontsize=9, color="tab:green",
                    arrowprops=dict(arrowstyle="->", color="tab:green",
                                    lw=0.9))
        ax.annotate("Blachman ceiling (conditional, claim A6)",
                    xy=(w[i_ce], ceil[i_ce]),
                    xytext=(w[i_ce] * 0.82, ceil[i_ce] * 1.5),
                    fontsize=9, color="tab:red",
                    arrowprops=dict(arrowstyle="->", color="tab:red",
                                    lw=0.9))

    ax.grid(alpha=0.3)
    ax.set_xlabel("observation budget w")
    ax.set_ylabel("free Fisher information Φ*")
    title = (f"Dissipation corridor for Φ*(X_t), "
             f"X_t = two-point(±√v₀) ⊞ S(w), v₀ = {v0:g}")
    if rows and not all_in:
        title += " — corridor VIOLATED on this grid"
    fig.suptitle(title)   # figure-level: see plot_phi_convergence
    handles, _ = ax.get_legend_handles_labels()
    if len(handles) > 1:
        _legend_outside(ax, frameon=False)

    out_path = _save_png(fig, path)
    return {"path": out_path, "all_in_corridor": all_in,
            "w_delta_limit": w_delta_limit}


# ----------------------------------------------------------------------
# 4. exact series vs Monte Carlo
# ----------------------------------------------------------------------
def plot_theory_vs_simulation(path, a=1.0, w=0.2, N=512, trials=10,
                              seed=0, kmax=6):
    """Grouped bars: exact boxplus moments vs Monte-Carlo moments.

    For k = 2..kmax (k = 1 is skipped: the mean of the symmetric
    two-point(a) ⊞ S(w) law vanishes), two bars per order — the exact
    free-probability series prediction and the seeded finite-N
    Monte-Carlo empirical moment from ``boxplus_moments_mc`` — with
    the relative error printed above each bar pair.  The title carries
    the max relative error.  Odd moments of the symmetric law vanish
    identically in theory (bar height 0) and their printed 'rel err'
    is the ABSOLUTE Monte-Carlo error (the guarded convention of
    ``simulate._rel_err``); a note in the axes says so.

    Deterministic: the only randomness is inside the seeded MC.

    Returns
    -------
    dict with keys 'path' and 'max_rel_err' (float).
    """
    out = boxplus_moments_mc(a=a, w=w, N=N, trials=trials, seed=seed,
                             kmax=int(kmax))
    ks = list(range(2, int(kmax) + 1))

    fig, ax = plt.subplots(figsize=(8.5, 5.2), constrained_layout=True)
    if ks:
        idx = [k - 1 for k in ks]              # theory/mc are k = 1..kmax
        theory = np.asarray([out["theory"][i] for i in idx], dtype=float)
        mc = np.asarray([out["mc"][i] for i in idx], dtype=float)
        rel = [float(out["rel_err"][i]) for i in idx]

        xs = np.arange(len(ks))
        bw = 0.38
        ax.bar(xs - bw / 2, theory, bw, color="tab:blue",
               label="exact series (boxplus prediction)")
        ax.bar(xs + bw / 2, mc, bw, color="tab:orange",
               label=f"Monte Carlo (N = {N:g}, {trials:g} trials, "
                     f"seed = {seed:g})")
        ymax = max(float(theory.max()), float(mc.max()))
        if ymax <= 0.0:
            ymax = 1.0
        ax.set_ylim(0.0, ymax * 1.20)
        for xi, tv, xv, e in zip(xs, theory, mc, rel, strict=True):
            ax.text(xi, max(tv, xv) + ymax * 0.015, f"rel err {e:.2%}",
                    ha="center", va="bottom", fontsize=8,
                    color="dimgray")
        if any(k % 2 == 1 for k in ks):
            ax.text(0.02, 0.98,
                    "odd moments vanish by symmetry (theory = 0;\n"
                    "their rel err is the absolute MC error)",
                    transform=ax.transAxes, ha="left", va="top",
                    fontsize=8, color="dimgray")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"k = {k}" for k in ks])

    ax.grid(alpha=0.3)
    ax.set_xlabel("moment order k")
    ax.set_ylabel("spectral moment m_k")
    fig.suptitle(f"two-point(±{a:g}) ⊞ S({w:g}): exact series vs "
                 f"Monte Carlo — max rel err {out['max_rel_err']:.2%}")
    handles, _ = ax.get_legend_handles_labels()
    if len(handles) > 1:
        _legend_outside(ax, frameon=False)

    out_path = _save_png(fig, path)
    return {"path": out_path, "max_rel_err": float(out["max_rel_err"])}


# ----------------------------------------------------------------------
# 5. the consensus loop
# ----------------------------------------------------------------------
def plot_consensus_loop(path, demo):
    """The K-agent consensus loop: budget algebra and measured corridor.

    ``demo`` is the result of ``freecps.examples.consensus_loop
    .run_consensus_demo``.  The figure draws exactly that result and
    computes nothing of its own, so the picture can never disagree
    with the numbers the example printed.

    Left panel -- the budget algebra (the pair level): the per-agent
    Theorem-B budget ``2/w`` (proved), the CONJECTURED k-tuple budget
    ``Phi*(X) + k*(2/w)`` and the CONJECTURED candidate floor
    ``k/(2w)``.  The conjectured curves are drawn dotted and named as
    conjectures in the legend; the ``k = 1`` point of the k-tuple
    curve is the proved Theorem-B case and is drawn as a filled
    marker.

    Right panel -- the law level: the measured ``Phi*`` of the fused
    law ``X_0 boxplus S(k*w)`` against its free Cramer-Rao floor and
    its Blachman ceiling (the latter conditional on claim A6), on a
    log y axis.

    Deterministic: the figure draws measured numbers only.

    Returns
    -------
    dict with keys 'path', 'fused_phi_star' (the Phi* of the law seen
    by the K-agent fusion) and 'conjectured_tuple_budget' (the
    conjectured k-tuple budget at K agents).
    """
    ladder = list(demo["ladder"])
    if not ladder:
        raise ValueError("demo result carries no ladder to draw")
    ks = [int(e["K"]) for e in ladder]
    per_agent = [float(e["per_agent_budget"]) for e in ladder]
    tuple_budget = [float(e["conjectured_tuple_budget"]) for e in ladder]
    cand_floor = [float(e["conjectured_candidate_floor"]) for e in ladder]
    fused_phi = [float(e["phi_star"]) for e in ladder]
    cr_floor = [float(e["cr_floor"]) for e in ladder]
    blachman = [float(e["blachman_ceiling"]) for e in ladder]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 9.4),
                                    constrained_layout=True)

    # -- left: the budget algebra
    ax1.plot(ks, tuple_budget, "o:", color="tab:red", ms=4, lw=1.4,
             label="CONJECTURED k-tuple budget Φ*(X) + k·(2/w) "
                   "(unproven for k ≥ 2)")
    ax1.plot(ks, cand_floor, "s-.", color="tab:purple", ms=4, lw=1.2,
             label="CONJECTURED candidate floor k/(2w) "
                   "(unproven for k ≥ 2)")
    ax1.plot(ks, per_agent, "--", color="tab:blue", lw=1.4,
             label="per-agent Theorem-B budget 2/w (proved)")
    ax1.plot([ks[0]], [tuple_budget[0]], "o", color="tab:red", ms=8,
             markerfacecolor="tab:red",
             label="k = 1: proved (Theorem B)")
    ax1.set_xticks(ks)
    ax1.set_xlabel("number of agents k")
    ax1.set_ylabel("Fisher information (Φ* units)")
    ax1.set_title("Budget algebra (pair level)", fontsize=11)
    ax1.grid(alpha=0.3)
    _legend_outside(ax1, frameon=False)

    # -- right: the measured corridor of the fused law
    ax2.plot(ks, fused_phi, "o-", color="tab:green", ms=5, lw=1.6,
             label="measured Φ* of the fused law X₀ ⊞ S(k·w)")
    ax2.plot(ks, cr_floor, "--", color="black", lw=1.3,
             label="free Cramer-Rao floor 1/(v₀ + k·w) (proved)")
    ax2.plot(ks, blachman, ":", color="tab:orange", lw=1.6,
             label="Blachman ceiling 1/(k·w) (conditional on A6)")
    ax2.set_yscale("log")
    ax2.set_xticks(ks)
    ax2.set_xlabel("number of agents k")
    ax2.set_ylabel("Fisher information (Φ* units)")
    ax2.set_title("Measured corridor of the fused law (law level)",
                  fontsize=11)
    ax2.grid(alpha=0.3)
    _legend_outside(ax2, frameon=False)

    w = demo.get("w", float("nan"))
    fig.suptitle(f"K-agent consensus loop: per-agent budget w = {w:g} "
                 f"— conjectured k-tuple budget vs the measured fused law")
    out_path = _save_png(fig, path)
    return {"path": out_path,
            "fused_phi_star": float(fused_phi[-1]),
            "conjectured_tuple_budget": float(tuple_budget[-1])}
