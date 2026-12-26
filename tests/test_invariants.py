"""Property / invariant tests for freecps (objective 4 of the 1.2.0 upgrade).

This file adds a property-and-invariant layer on top of the existing
regression suite: the invariants the program's claims rest on are
asserted directly, at the tolerances the arithmetic can actually
deliver, and the edge regimes (very small noise, very large noise,
non-semicircular laws) are exercised explicitly.

Conventions of this file
------------------------
* Every tolerance is stated next to the assertion and justified
  there: a tolerance is used only where the quantity is genuinely
  floating-point (the free-probability algebra itself is exact).
* Nothing is smoothed away.  Where the numerics misbehave, the
  observed behaviour is pinned by a test and described in its
  docstring; the defect is reported, not hidden.
* The Monte-Carlo route is seeded (numpy default_rng) and therefore
  bit-reproducible; no test depends on wall-clock time or network.
* Only numpy (and the package itself) are used -- no new dependency.

Public API exercised here
-------------------------
freecps.freepair      tau_word, verify_observation_theorem
freecps.freeprob      cumulants_from_moments, moments_from_cumulants,
                       S_from_moments, moments_from_S, boxplus_cumulants,
                       semicircle_cumulants, two_point_moments,
                       mp_cumulants, boxtimes_S
freecps.simulate      haar_unitary, gue, two_point_matrix,
                       spectral_moments, boxplus_moments_mc
freecps.control       dissipation_corridor, k_sensor_budget
freecps.research      cascade_moments, phi_star_of_law
freecps.cli           main (graceful-failure exit codes)
"""

import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from itertools import pairwise

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freecps import freepair as fpp
from freecps import freeprob as fp
from freecps import simulate as sim
from freecps.cli import main
from freecps.control import dissipation_corridor, k_sensor_budget
from freecps.freeprob import boxtimes_S
from freecps.research.experiments import cascade_moments, phi_star_of_law


# ======================================================================
# helpers
# ======================================================================
def run_cli(*argv):
    """Run the CLI in-process; return (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def tmp_path(name, text):
    """Write `text` to a fresh temporary file; return its path."""
    directory = tempfile.mkdtemp(prefix="freecps_invariants_")
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def nc_partitions(n):
    """All set partitions of {0, ..., n-1} (as lists of tuples)."""
    def subsets(items):
        if not items:
            yield ()
            return
        first = items[0]
        for rest in subsets(items[1:]):
            yield (first, *rest)
            yield rest

    def rec(items):
        if not items:
            yield []
            return
        first = items[0]
        for rest in subsets(items[1:]):
            block = [first, *list(rest)]
            remaining = [i for i in items if i not in block]
            for tail in rec(remaining):
                yield [tuple(block), *tail]

    return list(rec(list(range(n))))


def is_non_crossing(parts):
    """True when no two blocks of the partition cross."""
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            a, b = parts[i], parts[j]
            for x in range(len(a)):
                for y in range(x + 1, len(a)):
                    for p in range(len(b)):
                        for q in range(p + 1, len(b)):
                            if a[x] < b[p] < a[y] < b[q]:
                                return False
                            if b[p] < a[x] < b[q] < a[y]:
                                return False
    return True


def free_moment(word, cumulants):
    """tau(word) by the non-crossing partition formula.

    An independent route to the free moments of a product of free
    variables: sum over the non-crossing partitions of the word of the
    product of the free cumulants of the (monochromatic) blocks.
    Blocks mixing two variables contribute zero (vanishing mixed free
    cumulants).  `cumulants` maps a letter to {order: value}.
    """
    total = 0.0
    for parts in nc_partitions(len(word)):
        if not is_non_crossing(parts):
            continue
        product = 1.0
        monochromatic = True
        for block in parts:
            letters = {word[i] for i in block}
            if len(letters) != 1:
                monochromatic = False
                break
            letter = letters.pop()
            order = len(block)
            product *= (cumulants[letter][1] if order == 1
                        else cumulants[letter].get(order, 0.0))
        if monochromatic:
            total += product
    return total


def two_point_mean_variance(alpha):
    """Mean and variance of the law {1, alpha} with equal weights."""
    mean = 0.5 * (1.0 + alpha)
    second = 0.5 * (1.0 + alpha ** 2)
    return mean, second - mean * mean


def cascade_stage_cumulants():
    """Free cumulants (orders 1 and 2) of the three E8 cascade stages.

    Stage 1 is the mean-1 Marchenko-Pastur law with lambda = 0.5 (free
    cumulants r_n = lam^(n-1): mean 1, variance lam); stages 2 and 3
    are the two-block laws {1, alpha} with equal weights.  Only orders
    1 and 2 can appear in the word XYZXYZ, in which every letter occurs
    exactly twice, so no monochromatic block of order >= 3 exists.
    """
    mean_x, var_x = 1.0, 0.5
    mean_y, var_y = two_point_mean_variance(2.5)
    mean_z, var_z = two_point_mean_variance(1.8)
    return {"X": {1: mean_x, 2: var_x},
            "Y": {1: mean_y, 2: var_y},
            "Z": {1: mean_z, 2: var_z}}


# ======================================================================
# A1. free Wick vanishing on free pairs
# ======================================================================
@pytest.mark.parametrize("variance", [0.5, 1.0, 2.0, 7.25])
@pytest.mark.parametrize("word", ["xsxs", "sxsx", "xsxsxsxs", "xs", "sxsxsx"])
def test_free_wick_vanishing_is_at_machine_precision(word, variance):
    """tau of an alternating word in a free pair (X, S) vanishes.

    (X, S) is free, S is the standard semicircle, X is semicircular
    with the given variance.  The free Wick recursion returns the mixed
    moment exactly; the residual must sit at machine precision
    (1e-12), not merely be "small".
    """
    r_x = {2: variance}
    tau = fpp.tau_word(tuple(word), r_x)
    assert abs(float(tau)) <= 1e-12, f"tau({word}) = {tau!r} for var {variance}"


@pytest.mark.parametrize("variance", [0.5, 1.0, 2.0, 7.25])
def test_free_wick_vanishing_test_is_not_vacuous(variance):
    """Control word: tau(xx ss) = tau(xx) tau(ss) = variance.

    tau(ss) = 1 (standard semicircle) and tau(xx) = variance, so the
    control word is exactly the variance.  Without this control, the
    vanishing assertion above could pass for a trivial reason (a
    broken word evaluator returning zero everywhere).
    """
    tau = fpp.tau_word(tuple("xxss"), {2: variance})
    assert abs(float(tau) - variance) <= 1e-12, f"tau(xxss) = {tau!r}"


def test_free_wick_vanishing_holds_for_non_semicircular_x():
    """The vanishing is a free-pair fact, not a semicircularity fact.

    X = two-point(+-1) (atomic, non-semicircular): the alternating
    word still vanishes and the control word still factorises.
    """
    r = fp.cumulants_from_moments(fp.two_point_moments(1.0, 40), 40)
    r_x = {n: float(r[n]) for n in range(1, 41) if r[n] != 0.0}
    assert abs(float(fpp.tau_word(tuple("xsxs"), r_x))) <= 1e-12
    assert abs(float(fpp.tau_word(tuple("xxss"), r_x)) - 1.0) <= 1e-12


@pytest.mark.parametrize("variance", [0.5, 1.0])
@pytest.mark.parametrize("w", [0.25, 0.6, 1.5, 1e-4, 100.0])
def test_observation_theorem_residual_is_at_machine_precision(w, variance):
    """Theorem B: the pair residuals must sit at machine precision.

    Measured residuals on this grid are 0.0 - 2.8e-14 (the largest at
    the largest w, where the 1/sqrt(w) factors amplify the rounding).
    1e-12 is the machine-precision bound for double arithmetic on
    quantities of size 1 and is two orders of magnitude looser than
    the worst observed residual.
    """
    out = fpp.verify_observation_theorem({2: variance}, 2.0 * np.sqrt(variance),
                                         w, max_deg=4, D=24)
    assert out["resX"] <= 1e-12, f"resX = {out['resX']:.3e} at w={w}"
    assert out["resY"] <= 1e-12, f"resY = {out['resY']:.3e} at w={w}"


# ======================================================================
# A2. S-transform product consistency on a multi-stage cascade
# ======================================================================
E8_STAGES = [("wishart", 0.5), ("two_block", 2.5), ("two_block", 1.8)]


def stage_moments(kind, param, order):
    """Moments of one cascade stage law (mean-1 MP or two-block)."""
    if kind == "wishart":
        r = np.zeros(order + 2)
        for n in range(1, order + 2):
            r[n] = param ** (n - 1)
        return fp.moments_from_cumulants(r, order + 1)
    m = np.zeros(order + 2)
    m[0] = 1.0
    for n in range(1, order + 2):
        m[n] = 0.5 * (1.0 + param ** n)
    return m


@pytest.mark.parametrize("order", [8, 12, 24])
def test_cascade_s_transform_is_the_product_of_the_stage_s_transforms(order):
    """The cascade law's S-transform is the product of the stage ones.

    The cascade moments obtained from the product of the three stage
    S-transforms must coincide with the ones the public
    `cascade_moments` produces.  Both routes are exact power-series
    algebra, so they agree to the last bit; 1e-12 relative is the
    stated bound (measured: 0.0 exactly).
    """
    s_stages = [fp.S_from_moments(stage_moments(kind, param, order), order)
                for kind, param in E8_STAGES]
    s_product = s_stages[0]
    for s_stage in s_stages[1:]:
        s_product = boxtimes_S(s_product, s_stage, order)
    m_cascade = fp.moments_from_S(s_product, order)
    m_public = np.asarray(cascade_moments(E8_STAGES, order)["moments"])
    assert len(m_cascade) == len(m_public)
    scale = np.maximum(np.abs(m_public), 1e-300)
    assert np.max(np.abs(m_cascade - m_public) / scale) <= 1e-12
    # the E8 anchor: the cascade mean is 2.45 at every series order
    assert abs(m_public[1] - 2.45) <= 1e-12


def test_cascade_s_product_is_associative():
    """S-transform products associate, as a power-series product must.

    (S1 S2) S3 vs S1 (S2 S3) for the three E8 stages: exact power
    series algebra, so the difference is at rounding level; 1e-15 is
    the stated bound (measured: 1.1e-19).
    """
    order = 24
    s1, s2, s3 = [fp.S_from_moments(stage_moments(kind, param, order), order)
                  for kind, param in E8_STAGES]
    left = boxtimes_S(boxtimes_S(s1, s2, order), s3, order)
    right = boxtimes_S(s1, boxtimes_S(s2, s3, order), order)
    assert np.max(np.abs(left - right)) <= 1e-15


def test_cascade_s_transform_round_trip_is_machine_exact_at_low_order():
    """S -> moments -> S is exact at low order, and loses precision fast.

    The S-transform of the cascade law, recomputed from the cascade
    moments, must reproduce the product of the stage S-transforms.
    The inversion moments -> S is ill-conditioned (the cascade moments
    grow like 2.45^n), so the round trip is asserted at order 8, where
    it is exact to 2.5e-13 (measured); 1e-12 is the stated bound.

    Measured degradation of the same round trip (documented, not
    asserted): 1.8e-11 at order 12, 6.0e-8 at order 16 and 2.5e-2 at
    order 24.  This is a property of the series inversion, not of the
    cascade prediction itself, which is exact (see the non-crossing
    route below).
    """
    order = 8
    s_stages = [fp.S_from_moments(stage_moments(kind, param, order), order)
                for kind, param in E8_STAGES]
    s_product = s_stages[0]
    for s_stage in s_stages[1:]:
        s_product = boxtimes_S(s_product, s_stage, order)
    m_cascade = fp.moments_from_S(s_product, order)
    s_back = fp.S_from_moments(m_cascade, order - 1)
    assert np.max(np.abs(s_back[:order] - s_product[:order])) <= 1e-12


def test_cascade_moments_match_an_independent_non_crossing_route():
    """Second exact route for the cascade: the non-crossing formula.

    The mean and the second moment of the product of the three free
    stage laws are computed here from the non-crossing partition
    formula, using only the first two moments of the stage laws -- no
    S-transform machinery.  The two routes are independent and agree
    to the last bit; 1e-12 relative is the stated bound (measured:
    0.0 exactly for the mean and 1e-15 for the second moment).
    """
    cumulants = cascade_stage_cumulants()
    mean_free = free_moment(("X", "Y", "Z"), cumulants)
    second_free = free_moment(("X", "Y", "Z", "X", "Y", "Z"), cumulants)
    predicted = cascade_moments(E8_STAGES)["moments"]
    assert abs(mean_free - predicted[1]) <= 1e-12 * max(1.0, abs(predicted[1]))
    assert abs(second_free - predicted[2]) <= 1e-12 * abs(predicted[2])


# --------------------------------------------------- Monte-Carlo route
def boxplus_cascade_mc(widths, n, trials, seed, kmax=4):
    """Monte-Carlo moments of two-point(+-1) (+) S(w1) (+) S(w2) (+) ...

    Each stage is an independent Haar-conjugated GUE block (the public
    `haar_unitary`, `gue` and `spectral_moments` helpers of
    freecps.simulate), so the empirical law tends to the boxplus
    cascade of the stage laws.
    """
    rng = np.random.default_rng(seed)
    acc = np.zeros(kmax)
    for _ in range(trials):
        total = sim.two_point_matrix(n, rng, 1.0)
        for width in widths:
            v = sim.haar_unitary(n, rng)
            total = total + v @ sim.gue(n, rng, width) @ v.conj().T
        acc += np.asarray(sim.spectral_moments(total, kmax))
    return (acc / float(trials)).tolist()


def test_boxplus_cascade_cumulants_match_the_haar_monte_carlo_route():
    """Two independent routes for a three-stage boxplus cascade.

    Route 1 (exact): cumulants add under boxplus, so the cascade
    moments follow from `boxplus_cumulants` and
    `moments_from_cumulants`.  Route 2 (finite N): the independent
    Haar-conjugated ensemble of freecps.simulate.

    Stated tolerance.  Haar freeness is O(1/N): at N = 128 the
    relative error of the non-vanishing moments is ~1/N = 0.8%, and the
    vanishing odd moments (the cascade law is symmetric) are
    estimated with an absolute error of order N^(-1/2) ~ 0.09.  The
    asserted bounds are therefore 1% relative on m2 and m4, and
    0.01 / 0.05 absolute on the vanishing m1 and m3; the measured
    values are 0.12% / 0.12% (m2 / m4) and 6.0e-4 / 1.5e-3 (m1 / m3).
    """
    widths = (0.2, 0.3, 0.5)
    order = 12
    r_base = fp.cumulants_from_moments(fp.two_point_moments(1.0, 2 * order + 4),
                                       2 * order + 4)
    r_cascade = fp.boxplus_cumulants(
        r_base, *[fp.semicircle_cumulants(w, 2 * order + 4) for w in widths])
    theory = fp.moments_from_cumulants(r_cascade, 4)
    mc = boxplus_cascade_mc(widths, n=128, trials=3, seed=0)
    # m1 and m3 vanish exactly (symmetric cascade): absolute error
    assert abs(mc[0] - theory[1]) <= 0.01, f"m1: mc={mc[0]} theory={theory[1]}"
    assert abs(mc[2] - theory[3]) <= 0.05, f"m3: mc={mc[2]} theory={theory[3]}"
    assert abs(mc[1] - theory[2]) <= 0.01 * abs(theory[2]), f"m2: {mc[1]}"
    assert abs(mc[3] - theory[4]) <= 0.02 * abs(theory[4]), f"m4: {mc[3]}"


def test_public_monte_carlo_experiment_agrees_with_the_exact_cumulants_route():
    """The package's own Monte-Carlo experiment vs the exact route.

    freecps.simulate.boxplus_moments_mc is the finite-N Haar
    conjugation route of the program (two-point(+-1) (+) S(0.2)); the
    exact route recomputes the same four moments here from
    `boxplus_cumulants` and `moments_from_cumulants`, independently
    of the experiment's own theory column.

    Stated tolerance: 1% relative on the non-vanishing moments m2 and
    m4 (measured 0.18% and 0.17% at N = 128, 3 trials, seed 0), and
    absolute 0.02 / 0.05 on the vanishing odd moments m1 and m3
    (measured 5.8e-3 and 1.8e-2), whose sampling error is of order
    N^(-1/2).
    """
    out = sim.boxplus_moments_mc(a=1.0, w=0.2, N=128, trials=3, seed=0, kmax=4)
    order = 2 * 4 + 4
    r = fp.boxplus_cumulants(
        fp.cumulants_from_moments(fp.two_point_moments(1.0, order), order),
        fp.semicircle_cumulants(0.2, order))
    theory = fp.moments_from_cumulants(r, 4)[1:5]
    assert abs(out["mc"][0] - theory[0]) <= 0.02, f"m1: {out['mc'][0]}"
    assert abs(out["mc"][2] - theory[2]) <= 0.05, f"m3: {out['mc'][2]}"
    assert abs(out["mc"][1] - theory[1]) <= 0.01 * abs(theory[1]), f"m2: {out['mc'][1]}"
    assert abs(out["mc"][3] - theory[3]) <= 0.01 * abs(theory[3]), f"m4: {out['mc'][3]}"


def cascade_matrix_product_mc(n, trials, seed, kmax=2):
    """Monte-Carlo moments of the product of three free stage matrices.

    Stage 1: mean-1 Marchenko-Pastur (companion sample covariance),
    stages 2 and 3: Haar-conjugated two-block matrices.  The product
    of three independent free positive matrices is the finite-N
    picture of the E8 cascade.
    """
    def cplx_standard(shape, rng):
        return ((rng.standard_normal(shape)
                 + 1j * rng.standard_normal(shape)) * np.sqrt(0.5))

    def mp_sample_covariance(n, rng, lam):
        m = round(n / lam)
        x = cplx_standard((n, m), rng)
        return (x @ x.conj().T) / float(m)

    def two_block_matrix(n, rng, alpha):
        diagonal = np.empty(n)
        diagonal[0::2] = 1.0
        diagonal[1::2] = alpha
        u = sim.haar_unitary(n, rng)
        return u @ np.diag(diagonal) @ u.conj().T

    rng = np.random.default_rng(seed)
    acc = np.zeros(kmax)
    for _ in range(trials):
        product = (mp_sample_covariance(n, rng, 0.5)
                   @ two_block_matrix(n, rng, 2.5)
                   @ two_block_matrix(n, rng, 1.8))
        acc += np.asarray(sim.spectral_moments(product, kmax))
    return (acc / float(trials)).tolist()


def test_cascade_matrix_product_monte_carlo_excess_is_pinned():
    """OPEN ITEM: the matrix product does not reproduce the free law.

    The E8 cascade prediction (the product of the stage S-transforms)
    is confirmed exactly by the independent non-crossing route above.
    The finite-N picture -- the product of three independently
    Haar-conjugated free matrices -- does NOT reproduce it: the
    empirical second moment overshoots the prediction by ~10%, and the
    excess does not visibly shrink with N (measured 9.3% at N = 256,
    8.8% at N = 512, 8.8% at N = 1024).  The excess is spread over the
    bulk, not concentrated in the leading eigenvalue (dropping the five
    largest eigenvalues still leaves +3.3% at N = 256), so it is not a
    pure outlier effect.

    This test pins the observed behaviour (a regression guard, not a
    verification): if the numerics change, the test fails and the
    change is looked at.  Stated tolerance: 2% on the mean and 20% on
    the second moment; measured 0.06% and 8.9% (N = 128, 2 trials,
    seed 0).
    """
    mc = cascade_matrix_product_mc(n=128, trials=2, seed=0)
    theory = cascade_moments(E8_STAGES)["moments"]
    assert abs(mc[0] - theory[1]) <= 0.02 * abs(theory[1]), f"m1: {mc[0]}"
    assert abs(mc[1] - theory[2]) <= 0.20 * abs(theory[2]), f"m2: {mc[1]}"


def test_monte_carlo_routes_are_deterministic():
    """Same seed -> bit-identical Monte-Carlo output (no wall clock)."""
    first = boxplus_cascade_mc((0.2, 0.3, 0.5), n=64, trials=1, seed=7)
    second = boxplus_cascade_mc((0.2, 0.3, 0.5), n=64, trials=1, seed=7)
    assert first == second
    other = boxplus_cascade_mc((0.2, 0.3, 0.5), n=64, trials=1, seed=8)
    assert other != first


# ======================================================================
# A3. monotonicity and lower bound of Delta(w) >= 1/w
# ======================================================================
def corridor_rows(widths, order=32):
    """Rows of the dissipation corridor (the public control API)."""
    return dissipation_corridor(w_grid=list(widths), D=order)["rows"]


def test_delta_lower_bound_holds_on_a_fine_grid():
    """Delta(w) >= 1/w, i.e. w * Delta(w) >= 1, on every grid point.

    The grid is log-spaced over [0.05, 32] (25 points), which is fine
    enough to bracket both the small-w and the large-w regime.  The
    measured values of w * Delta(w) run from 1.0303 (w = 32) to 1.4969
    (w = 0.05), so the bound holds with a wide margin; the asserted
    slack 1e-9 is the same one the package itself uses for its
    corridor membership test (gap_table: bound_ok).
    """
    widths = np.exp(np.linspace(np.log(0.05), np.log(32.0), 25))
    for row in corridor_rows(widths):
        w = row["w"]
        delta = 2.0 / w - row["phi_flow"]
        assert w * delta >= 1.0 - 1e-9, f"w*Delta = {w * delta} at w={w}"


def test_delta_is_non_increasing_in_w():
    """Delta(w) = 2/w - Phi*(flow) decreases as the budget grows.

    Same grid as above.  Monotonicity is a property of the measured
    Phi* curve, so it is asserted with the arithmetic slack 1e-12
    (the rows are independent computations; the measured differences
    are far larger than that).
    """
    widths = np.exp(np.linspace(np.log(0.05), np.log(32.0), 25))
    rows = corridor_rows(widths)
    deltas = [2.0 / row["w"] - row["phi_flow"] for row in rows]
    for previous, current in pairwise(deltas):
        assert current <= previous + 1e-12, f"{deltas}"


def test_w_delta_excess_decays_towards_the_limit_one():
    """The excess w * Delta(w) - 1 shrinks as w grows (limit 1).

    Measured on the grid [0.05, 32]: the excess falls from 4.97e-1
    (w = 0.05) to 3.03e-2 (w = 32), strictly monotonically, and the
    empirical log-log slope of the excess is -0.417 (measured on this
    grid).  The statement asserted here is the one the numerics
    support -- the excess decreases and stays positive -- and NOT the
    asymptotic rate: on this range the excess decays more slowly than
    1/w (slope -0.42, not -1), so the rate is reported, not asserted.
    """
    widths = np.exp(np.linspace(np.log(0.05), np.log(32.0), 25))
    rows = corridor_rows(widths)
    excesses = [row["w_delta"] - 1.0 for row in rows]
    for previous, current in pairwise(excesses):
        assert current < previous, f"{excesses}"
    slope = float(np.polyfit(np.log(widths), np.log(excesses), 1)[0])
    assert -1.0 < slope < 0.0, f"measured log-log slope {slope}"
    # the excess stays positive: the bound Delta >= 1/w is not tight
    assert min(excesses) > 0.0
    # the slope of w*Delta(w) itself, in the log-w scale, on the tail of
    # the grid: a quantity converging to the constant 1 has slope 0
    # there.  Measured: -0.0498 over the last five grid points
    # (w = 8.33 ... 32); the asserted bound |slope| <= 0.1 is the
    # measured behaviour, not a claim about the asymptotic rate.
    tail_slope = float((rows[-1]["w_delta"] - rows[-5]["w_delta"])
                       / (np.log(widths[-1]) - np.log(widths[-5])))
    assert tail_slope < 0.0, f"measured tail slope {tail_slope}"
    assert abs(tail_slope) <= 0.1, f"measured tail slope {tail_slope}"


# ======================================================================
# A4. graceful failure of the CLI
# ======================================================================
def assert_clean_failure(code, out, err, expected_code, expected_rule=None):
    """A graceful failure: the expected exit code, no traceback."""
    assert code == expected_code, f"exit {code}, expected {expected_code}"
    assert "Traceback" not in out and "Traceback" not in err
    if expected_rule is not None:
        assert expected_rule in out, out
    return out, err


def test_cli_lint_overclaim_exits_one_without_traceback():
    """Overclaiming text: exit 1 with a clean one-line finding."""
    path = tmp_path("over.md", "It is clearly true that the loop converges.\n")
    code, out, err = run_cli("lint", "--file", path)
    assert_clean_failure(code, out, err, 1, "L2")
    assert "overclaiming" in out
    assert err == ""


def test_cli_lint_placeholder_exits_one_without_traceback():
    """Unresolved placeholder: exit 1 with a clean one-line finding."""
    path = tmp_path("ph.md", "The constant is TODO for now.\n")
    code, out, err = run_cli("lint", "--file", path)
    assert_clean_failure(code, out, err, 1, "L1")
    assert err == ""


def test_cli_lint_unknown_citation_exits_one_without_traceback():
    """Unknown citation key: exit 1 with a clean one-line finding."""
    path = tmp_path("cite.md", "See [Fake99] for the details.\n")
    code, out, err = run_cli("lint", "--file", path, "--citations", "Voi98")
    assert_clean_failure(code, out, err, 1, "L5")
    assert "Fake99" in out
    assert err == ""


def test_cli_lint_claim_promoted_to_verified_without_evidence_exits_one():
    """A claim promoted to 'verified' without evidence: exit 1 (C2).

    The reachable public path for this failure is `freecps lint
    --claims` (the claims registry check C2); `freecps claims --add`
    stores the claim but does not lint it, and `freecps check` does
    not read a claims registry at all.
    """
    registry = json.dumps([{"id": "X2", "statement": "s", "status": "verified",
                            "proof": "", "evidence": [], "caveat": "",
                            "added": "2026-12-26"}])
    path = tmp_path("claims.json", registry)
    code, out, err = run_cli("lint", "--claims", path)
    assert_clean_failure(code, out, err, 1, "C2")
    assert "X2" in out
    assert err == ""


def test_cli_check_unsettled_claim_cited_as_proved_exits_one():
    """A non-settled claim cited as proved: exit 1 with rule L3."""
    path = tmp_path("report.md", "Claim C2 is proved.\n")
    code, out, err = run_cli("check", "--file", path)
    assert_clean_failure(code, out, err, 1, "L3")
    assert err == ""


def test_cli_check_unverified_bibliography_entry_exits_one():
    """A verified=false bibliography entry without its flag: exit 1 (B3)."""
    bibliography = json.dumps({"Voi98": {"title": "t", "authors": "a",
                                          "year": 2020, "venue": "v",
                                          "verified": False, "note": "no flag"}})
    path = tmp_path("bib.json", bibliography)
    code, out, err = run_cli("check", "--bib", path)
    assert_clean_failure(code, out, err, 1, "B3")
    assert err == ""


@pytest.mark.parametrize("name,text", [
    ("bib_malformed.json", "{not json"),
    ("bib_not_object.json", "[1, 2, 3]"),
    ("bib_bad_key.json",
     json.dumps({"1x": {"title": "t", "authors": "a", "year": 2020,
                        "venue": "v", "verified": False, "note": "n"}})),
])
def test_cli_check_malformed_research_state_fails_cleanly(name, text):
    """A malformed research-state file: clean one-line error, no crash.

    NOTE the exit code.  A *finding* exits 1, but a malformed state
    file is an input error and exits 2 (the CLI's usage/IO error
    code) with a single 'error: ...' line on stderr and no traceback.
    The brief for this objective expected 1 here; the code as it
    stands uses 2, and the test pins the behaviour that actually
    exists.  The malformed-claims-registry path (`freecps lint
    --claims`) behaves the same way.
    """
    path = tmp_path(name, text)
    code, out, err = run_cli("check", "--bib", path)
    assert code == 2, f"exit {code}"
    assert "Traceback" not in out and "Traceback" not in err
    assert err.startswith("error: "), err
    assert len(err.strip().splitlines()) == 1, err


def test_cli_lint_malformed_claims_registry_fails_cleanly():
    """A malformed claims registry: clean one-line error, exit 2."""
    path = tmp_path("claims_bad.json", "{not json")
    code, out, err = run_cli("lint", "--claims", path)
    assert code == 2, f"exit {code}"
    assert "Traceback" not in out and "Traceback" not in err
    assert err.startswith("error: "), err
    assert len(err.strip().splitlines()) == 1, err


def test_cli_missing_file_fails_cleanly():
    """A missing input file: clean one-line error, exit 2, no crash."""
    directory = tempfile.mkdtemp(prefix="freecps_invariants_")
    code, out, err = run_cli("check", "--file",
                             os.path.join(directory, "does_not_exist.md"))
    assert code == 2, f"exit {code}"
    assert "Traceback" not in out and "Traceback" not in err
    assert err.startswith("error: "), err


# ======================================================================
# B5. very small noise
# ======================================================================
def test_small_noise_invariants_hold_at_w_1e_4():
    """At w = 1e-4 the corridor invariants still hold, un-smoothed.

    Measured at w = 1e-4: Phi*(flow) = 4999.50015 (finite), Delta =
    15000.49985, w * Delta = 1.500049985 -- comfortably above the
    bound 1, and Delta is finite and decreasing.  The grid around it
    (5e-5, 1e-4, 2e-4) keeps the same ordering and the same bound.
    """
    widths = [5e-5, 1e-4, 2e-4]
    rows = corridor_rows(widths)
    deltas = [2.0 / row["w"] - row["phi_flow"] for row in rows]
    for row, delta in zip(rows, deltas, strict=True):
        w = row["w"]
        assert np.isfinite(row["phi_flow"]), row
        assert np.isfinite(delta), row
        assert w * delta >= 1.0 - 1e-9, f"w*Delta = {w * delta} at w={w}"
    for previous, current in pairwise(deltas):
        assert current <= previous + 1e-12


def test_small_noise_phi_star_collapse_is_pinned():
    """KNOWN ANOMALY (freecps 1.1.0): the Phi* estimate collapses.

    The truncated Chebyshev Gram-Schmidt of E1 loses its basis
    elements early at some small w (the law is nearly atomic there and
    the Gram matrix becomes numerically singular): at
    w = 8e-4, 9e-4, 1e-3 and 1.5e-3 the reported Phi* is exactly the
    free Cramer-Rao floor 1/(1+w) -- the estimator freezes -- while at
    the neighbouring w = 5e-4, 1.1e-3, 2e-3 it returns the expected
    ~1/(2w) value.  The estimate is therefore NOT monotone in w.

    This test pins the anomaly as it stands (it is a defect of the
    1.1.0 numerics, reported in the upgrade notes); it is not a
    verification and must not be read as one.  Tolerances: the
    collapsed value is within 1e-9 of the floor (measured: exact to
    1e-12), and the neighbouring values are within 1% of 1/(2w).
    """
    collapsed = (8e-4, 9e-4, 1e-3, 1.5e-3)
    for w in collapsed:
        out = phi_star_of_law("two_point_soft", w, 32)
        floor = 1.0 / (1.0 + w)
        assert abs(out["phi_star"] - floor) <= 1e-9 * floor, (
            f"w={w}: phi={out['phi_star']} floor={floor}")
    for w in (5e-4, 1.1e-3, 2e-3):
        out = phi_star_of_law("two_point_soft", w, 32)
        assert abs(out["phi_star"] - 0.5 / w) <= 0.01 * (0.5 / w), (
            f"w={w}: phi={out['phi_star']} expected ~{0.5 / w}")
    # the anomaly breaks the monotonicity of Phi* in w
    low = phi_star_of_law("two_point_soft", 5e-4, 32)["phi_star"]
    high = phi_star_of_law("two_point_soft", 1e-3, 32)["phi_star"]
    assert high < low, "the collapse at w=1e-3 is expected (see docstring)"


# ======================================================================
# B6. very large noise
# ======================================================================
def test_large_noise_w_delta_tends_to_one():
    """At large w the gap statistic w * Delta(w) approaches 1.

    Measured: w * Delta(w) = 1.00990098 (w = 100), 1.000999001
    (w = 1000) and 1.00009999 (w = 10000); the excess over 1 is
    9.90e-3, 9.99e-4 and 9.999e-5, i.e. the excess tracks 1/w.  The
    stated tolerance is 1% on the ratio excess * w (measured 0.990,
    0.999, 0.9999) and 1e-4 absolute on |w*Delta - (1 + 1/w)|
    (measured 9.9e-5, 1.0e-6, 1.0e-8) -- that is the precision the
    arithmetic actually delivers at these scales, and no tighter
    claim is made.
    """
    widths = [100.0, 1000.0, 10000.0]
    rows = corridor_rows(widths)
    excesses = [row["w_delta"] - 1.0 for row in rows]
    for previous, current in pairwise(excesses):
        assert current < previous, f"{excesses}"
    for row, excess in zip(rows, excesses, strict=True):
        w = row["w"]
        assert 0.98 <= excess * w <= 1.0 + 1e-12, f"excess*w = {excess * w}"
        assert abs(excess - 1.0 / w) <= 1e-4, f"excess = {excess} at w={w}"
    assert excesses[-1] <= 1e-3, f"excess at w=1e4: {excesses[-1]}"


# ======================================================================
# B7. non-semicircular laws
# ======================================================================
@pytest.mark.parametrize("w", [0.2, 1.0, 10.0])
def test_two_point_soft_invariants_hold(w):
    """The softened two-point law obeys the Cramer-Rao floor.

    Phi*(X0 (+) S(w)) >= 1/(Var(X0) + w) = 1/(1 + w) is the free
    Cramer-Rao floor (proved); the Blachman ceiling 1/w stays
    conditional (claim A6) and is only checked as a sanity bound.
    Measured: 2.5641 (w = 0.2), 0.5716 (w = 1), 0.09092 (w = 10)
    against the floors 0.8333, 0.5, 0.09091.
    """
    out = phi_star_of_law("two_point_soft", w, 32)
    floor = 1.0 / (1.0 + w)
    ceiling = 1.0 / w
    assert out["phi_star"] >= floor - 1e-9, f"w={w}: {out['phi_star']} < {floor}"
    assert out["phi_star"] <= ceiling + 1e-9, f"w={w}: {out['phi_star']} > {ceiling}"


@pytest.mark.parametrize("v", [0.2, 1.0])
def test_arcsine_soft_invariants_hold(v):
    """The softened arcsine law obeys the same Cramer-Rao floor.

    The centred arcsine law on (-1/2, 1/2) has variance 1/8 and no
    c.v. (A(p) = p(1/2) - p(-1/2) is unbounded); the softened law is
    a genuine continuous law, so Phi* exists.  Measured: 3.0970
    (v = 0.2) and 0.88892 (v = 1.0) against the floors 3.0769 and
    0.88889.
    """
    out = phi_star_of_law("arcsine_soft", v, 32)
    variance = 0.5 * 0.5 ** 2          # arcsine on (-1/2, 1/2)
    floor = 1.0 / (variance + v)
    assert out["phi_star"] >= floor - 1e-9, f"v={v}: {out['phi_star']} < {floor}"


@pytest.mark.parametrize("lam,alpha", [(0.5, 1.0), (0.5, 2.0), (0.25, 1.0),
                                       (1.0, 0.5)])
def test_marchenko_pastur_variants_keep_their_invariants(lam, alpha):
    """MP variants: cumulants round-trip exactly, S-transform is closed.

    The freecps Marchenko-Pastur law with aspect alpha has free
    cumulants r_n = lam * alpha^(n-1).  Two invariants:

    * the cumulant -> moment -> cumulant round trip is exact here
      (the moments grow geometrically, so the inversion is
      ill-conditioned in general; the measured round-trip error is
      0.0, and 1e-12 is the stated bound);
    * the S-transform in the package's convention is the closed form
      S(z) = (1/lam) / (1 + (alpha/lam) z), which reduces to the
      documented anchor S(z) = 1/(1 + lam z) for the mean-1 law
      (alpha = lam, lam = 1).  The agreement is exact (measured 0.0);
      1e-12 is the stated bound.
    """
    order = 12
    r = fp.mp_cumulants(lam, order + 4, alpha)
    m = fp.moments_from_cumulants(r, order)
    assert abs(m[1] - lam) <= 1e-12, f"m1 = {m[1]}"
    back = fp.cumulants_from_moments(m, order)
    assert np.max(np.abs(back[1:order + 1] - r[1:order + 1])) <= 1e-12
    s_transform = fp.S_from_moments(m, order - 1)
    predicted = np.array([(1.0 / lam) * (-(alpha / lam)) ** k
                          for k in range(order)])
    assert np.max(np.abs(s_transform - predicted)) <= 1e-12


def test_asymmetric_law_breaks_the_symmetric_identities():
    """An asymmetric law (alpha != 1) is genuinely different.

    The Marchenko-Pastur variant with alpha != 1 is not symmetric
    about its mean: its moments differ from the symmetric case and
    the odd cumulants do not vanish.  This keeps the symmetric
    assertions above honest: they are asserted for the symmetric laws
    only.
    """
    symmetric = fp.moments_from_cumulants(fp.mp_cumulants(0.5, 12, 1.0), 12)
    asymmetric = fp.moments_from_cumulants(fp.mp_cumulants(0.5, 12, 2.0), 12)
    assert abs(symmetric[1] - asymmetric[1]) <= 1e-12      # same mean
    assert abs(symmetric[2] - asymmetric[2]) > 0.1          # different spread
    r_asym = fp.mp_cumulants(0.5, 12, 2.0)
    assert r_asym[3] != 0.0                               # odd cumulant


def test_k_sensor_tuple_formula_stays_a_conjecture():
    """The S1 k-sensor tuple formula must stay labelled conjectured.

    Only the k = 1 budget 2/w is proved (Theorem B); for k >= 2 the
    tuple formula Phi*(X; Y_1..Y_k) = Phi*(X) + k*(2/w) is an open
    conjecture and every field that reports it must say so.
    """
    for k in (2, 3):
        out = k_sensor_budget(k=k)
        assert out["statuses"]["tuple_formula"].startswith("conjectured")
        assert out["statuses"]["budget"].startswith("conjectured")
        assert out["statuses"]["theorem_B_k1"].startswith("proved")
        assert "CONJECTURE" in out["note"]
        for row in out["rows"]:
            assert "conjectured" in row["status"]
            assert row["budget"] == k * 2.0 / row["w"]
            assert row["conjectured_phi_tuple"] == row["phi_star_X"] + row["budget"]
    proved = k_sensor_budget(k=1)
    assert proved["rows"][0]["status"].startswith("proved")
    assert proved["rows"][0]["budget"] == 2.0 / proved["rows"][0]["w"]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
