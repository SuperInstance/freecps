"""Focused regression tests for the free-pair word machinery."""

import numpy as np
import pytest

from freecps import freepair as fpp


def test_invalid_free_pair_letter_is_rejected():
    with pytest.raises(ValueError, match="letters"):
        fpp.tau_word(tuple("xq"), {2: 0.5})


def test_invalid_observation_word_letter_is_rejected():
    with pytest.raises(ValueError, match="letters"):
        fpp.tau_word_xy(tuple("xq"), 0.6, {2: 0.5})


@pytest.mark.parametrize("width", [-0.2, np.nan, np.inf])
def test_observation_word_rejects_invalid_width(width):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        fpp.tau_word_xy(tuple("xy"), width, {2: 0.5})


@pytest.mark.parametrize("width", [0.0, -0.2, np.nan])
def test_observation_theorem_rejects_nonpositive_width(width):
    with pytest.raises(ValueError, match="finite and positive"):
        fpp.verify_observation_theorem(
            {2: 0.5}, 2 * np.sqrt(0.5), width, max_deg=2, D=4
        )


def test_small_semicircle_score_coefficient_is_not_erased():
    variance = 1e13
    coefficients = fpp.h_monomial_coefficients(
        {2: variance}, 2 * np.sqrt(variance), D=4
    )[0]

    # The exact conjugate variable of S(v) is h(x) = x/v.
    assert coefficients[1] == pytest.approx(1.0 / variance, rel=1e-12, abs=0)


def test_free_wick_and_zero_width_observation_anchors():
    r_x = {2: 0.5}
    assert fpp.tau_word((), r_x) == 1.0
    assert fpp.tau_word(tuple("xsxs"), r_x) == 0.0
    assert fpp.tau_word(tuple("xxss"), r_x) == 0.5
    assert fpp.tau_word_xy(tuple("xy"), 0.0, r_x) == 0.5


def test_atomic_law_has_no_polynomial_conjugate_variable():
    with pytest.raises(ValueError, match=r"conjugate variable|degenerate"):
        fpp.h_monomial_coefficients({}, 1.0, D=4)


def test_pair_derivative_rejects_unknown_letter():
    with pytest.raises(ValueError, match="letter"):
        fpp.A_pair(("x", "y"), 0.6, {2: 0.5}, "q")
