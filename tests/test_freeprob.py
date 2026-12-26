"""Focused regression tests for the one-variable free-probability core."""

import numpy as np
import pytest

from freecps import freeprob as fp


def test_degree_zero_moments_from_cumulants():
    moments = fp.moments_from_cumulants(np.array([0.0]), 0)
    np.testing.assert_array_equal(moments, np.array([1.0]))


def test_degree_zero_cumulants_from_moments():
    cumulants = fp.cumulants_from_moments(np.array([1.0]), 0)
    np.testing.assert_array_equal(cumulants, np.array([0.0]))


def test_degree_zero_chebyshev_phi():
    result = fp.chebyshev_phi_star(np.array([1.0]), 1.0, 0)
    np.testing.assert_array_equal(result["partial"], np.array([0.0]))
    assert result["n_ops"] == 1
    assert not result["degenerate"]


@pytest.mark.parametrize("degree", [0, 1])
def test_semicircle_cumulants_below_variance_order(degree):
    np.testing.assert_array_equal(
        fp.semicircle_cumulants(0.5, degree), np.zeros(degree + 1)
    )


@pytest.mark.parametrize("halfwidth", [0.0, -1.0, np.nan])
def test_chebyshev_rejects_invalid_halfwidth(halfwidth):
    moments = fp.law_semicircle_moments(0.5, 8)
    with pytest.raises(ValueError, match="halfwidth"):
        fp.chebyshev_phi_star(moments, halfwidth, 4)


def test_chebyshev_rejects_unnormalised_moments():
    moments = fp.law_semicircle_moments(0.5, 8)
    moments[0] = 2.0
    with pytest.raises(ValueError, match=r"m\[0\]"):
        fp.chebyshev_phi_star(moments, 2 * np.sqrt(0.5), 4)


def test_biane_compose_reports_nonconvergence():
    # For G_mu(z) = z and w = 10, the damped fixed-point map has
    # multiplier -4.5, so it cannot converge to the finite solution.
    transform = fp.biane_compose(lambda z: complex(z), 10.0)
    with pytest.raises(RuntimeError, match=r"converge|non-finite"):
        transform(1.0 + 1.0j)


def test_s_transform_mp_anchor_with_full_headroom():
    degree = 6
    r = np.zeros(degree + 2)
    for n in range(1, degree + 2):
        r[n] = 0.5 ** (n - 1)
    moments = fp.moments_from_cumulants(r, degree + 1)
    transform = fp.S_from_moments(moments, degree)
    np.testing.assert_allclose(
        transform, (-0.5) ** np.arange(degree + 1), atol=2e-13, rtol=0
    )


@pytest.mark.parametrize(
    "conversion",
    [fp.cumulants_from_moments, fp.S_from_moments],
)
def test_series_conversions_reject_unnormalised_moments(conversion):
    moments = np.array([2.0, 1.0, 1.5, 1.75])
    with pytest.raises(ValueError, match=r"m\[0\]"):
        conversion(moments, 2)


def test_zero_variance_semicircle_cauchy_transform_is_point_mass():
    transform = fp.G_semicircle(0.0)
    z = 2.0 + 3.0j
    assert transform(z) == pytest.approx(1.0 / z)


@pytest.mark.parametrize("epsilon", [0.0, -1e-4, np.nan])
def test_density_curve_rejects_nonpositive_smoothing(epsilon):
    with pytest.raises(ValueError, match=r"eps.*finite and positive"):
        fp.density_curve(fp.G_semicircle(1.0), np.array([0.0]), epsilon)


def test_biane_compose_rejects_negative_semicircle_variance():
    with pytest.raises(ValueError, match=r"w.*finite and nonnegative"):
        fp.biane_compose(fp.G_two_point(1.0), -0.2)


@pytest.mark.parametrize("bad_mass", [2.0, np.nan, np.inf])
def test_series_conversions_require_finite_unit_mass(bad_mass):
    moments = np.array([bad_mass, 1.0, 1.5, 1.75])
    for conversion in (fp.cumulants_from_moments, fp.S_from_moments):
        with pytest.raises(ValueError, match=r"m\[0\]"):
            conversion(moments, 2)


def test_two_point_halfwidth_is_support_radius():
    assert fp.two_point_halfwidth(-2.0) == 2.0


@pytest.mark.parametrize(
    "constructor",
    [fp.semicircle_cumulants, fp.law_semicircle_moments],
)
def test_semicircle_law_rejects_negative_variance(constructor):
    with pytest.raises(ValueError, match=r"v.*finite and nonnegative"):
        constructor(-0.5, 4)

def test_moment_fixed_point_does_not_return_nonfinite_result():
    with pytest.raises(RuntimeError, match="did not converge"):
        fp.moments_from_cumulants(np.array([0.0, np.nan, 1.0]), 2)


def test_reversion_rejects_nonfinite_linear_coefficient():
    with pytest.raises(ValueError, match="finite"):
        fp.ser_revert(np.array([0.0, np.nan, 1.0]), 2)


def test_degree_zero_series_reversion():
    inverse = fp.ser_revert(np.array([0.0, 1.0]), 0)
    np.testing.assert_array_equal(inverse, np.array([0.0]))


# ----------------------------------------------------------------------
# the S-transform needs the moments through m[D+1]
# ----------------------------------------------------------------------
def test_s_transform_requires_the_moment_headroom():
    """S[k] is built from chi[k+1] + chi[k], so S[D] needs m[D+1].

    A shorter moment list used to be padded with zeros, which silently
    returned a wrong highest coefficient.
    """
    with pytest.raises(ValueError, match=r"moments through"):
        fp.S_from_moments(np.array([1.0, 0.5]), 1)


def test_bernoulli_s_transform_is_exact():
    """Bernoulli(1/2): S(z) = (1+z)/(1/2+z) = 2 - 2z + 4z^2 - 8z^3 + ..."""
    moments = np.array([1.0] + [0.5] * 12)
    S = fp.S_from_moments(moments, 10)
    expected = np.array([2.0, -2.0, 4.0, -8.0])
    np.testing.assert_allclose(S[:4], expected, rtol=0, atol=1e-12)
    # and the closed form itself, at points inside the radius
    zs = np.array([0.01, 0.02, 0.05])
    got = np.array([sum(S[k] * z ** k for k in range(11)) for z in zs])
    np.testing.assert_allclose(got, (1 + zs) / (0.5 + zs), rtol=0,
                               atol=1e-9)


def test_s_transform_round_trip_is_exact_at_the_top_order():
    """moments -> S -> moments must be exact, including the last one."""
    cumulants = np.zeros(9)
    cumulants[1] = 0.5
    cumulants[2] = 0.25
    moments = fp.moments_from_cumulants(cumulants, 7)
    S = fp.S_from_moments(moments, 5)
    back = fp.moments_from_S(S, 5)
    np.testing.assert_allclose(back[:6], moments[:6], rtol=0, atol=1e-12)
