"""Tests: finite-N Monte-Carlo cross-validation layer (simulate.py).

Run with:  PYTHONPATH=. python3 tests/test_simulate.py
       or  python -m pytest tests/test_simulate.py -q
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freecps import simulate as sim


# ----------------------------------------------------------------------
# ensemble primitives
# ----------------------------------------------------------------------
def test_haar_unitary_unitarity():
    rng = np.random.default_rng(7)
    U = sim.haar_unitary(24, rng)
    err = float(np.max(np.abs(U.conj().T @ U - np.eye(24))))
    assert err < 1e-10, f"max |U^H U - I| = {err}"


def test_gue_scale():
    rng = np.random.default_rng(11)
    H = sim.gue(400, rng, variance=0.5)
    m2 = sim.spectral_moments(H, 2)[1]
    assert abs(m2 - 0.5) / 0.5 < 0.08, f"m2 = {m2}, expect 0.5 (8%)"


def test_spectral_moments_diagonal():
    H = np.diag([1.0, -1.0])          # eigenvalues +1, -1
    ms = sim.spectral_moments(H, 4)  # m_1 .. m_4
    assert len(ms) == 4
    assert abs(ms[0]) < 1e-12         # m1 = 0
    assert abs(ms[1] - 1.0) < 1e-12   # m2 = 1
    assert abs(ms[2]) < 1e-12         # m3 = 0
    assert abs(ms[3] - 1.0) < 1e-12   # m4 = 1


# ----------------------------------------------------------------------
# experiments (E10: finite-N confirmation)
# ----------------------------------------------------------------------
def test_boxplus_moments_mc_smoke():
    out = sim.boxplus_moments_mc(a=1.0, w=0.2, N=192, trials=4, seed=0,
                                 kmax=4)
    for key in ("law", "a", "w", "N", "trials", "kmax",
                "theory", "mc", "rel_err", "max_rel_err"):
        assert key in out, f"missing key {key!r}"
    assert out["law"] == "two_point_boxplus"
    assert len(out["theory"]) == len(out["mc"]) == len(out["rel_err"]) == 4
    # m2 = a^2 + w exactly (free cumulants add at order 2)
    assert abs(out["theory"][1] - 1.2) < 1e-9
    # Haar freeness error is O(1/N): m2 agreement at N=192
    assert out["rel_err"][1] < 0.01, f"m2 rel_err = {out['rel_err'][1]}"
    assert out["max_rel_err"] < 0.01, out["rel_err"]
    assert out["max_rel_err"] == max(out["rel_err"])


def test_mp_moments_mc_smoke():
    out = sim.mp_moments_mc(lam=0.5, N=192, trials=4, seed=0, kmax=4)
    assert out["law"] == "marchenko_pastur"
    assert len(out["theory"]) == len(out["mc"]) == len(out["rel_err"]) == 4
    # freecps convention: r_n = lam -> m1 = lam, m2 = lam + lam^2
    assert abs(out["theory"][0] - 0.5) < 1e-12
    assert abs(out["theory"][1] - 0.75) < 1e-12
    assert abs(out["mc"][0] - 0.5) / 0.5 < 0.05, f"m1 = {out['mc'][0]}"
    # the companion-Wishart construction must match beyond m1 as well
    assert out["rel_err"][1] < 0.01, f"m2 rel_err = {out['rel_err'][1]}"
    assert out["max_rel_err"] < 0.01, out["rel_err"]


def test_determinism():
    r1 = sim.boxplus_moments_mc(N=96, trials=2, seed=3, kmax=4)
    r2 = sim.boxplus_moments_mc(N=96, trials=2, seed=3, kmax=4)
    assert r1["mc"] == r2["mc"]
    assert r1["theory"] == r2["theory"]
    m1 = sim.mp_moments_mc(N=96, trials=2, seed=3, kmax=4)
    m2 = sim.mp_moments_mc(N=96, trials=2, seed=3, kmax=4)
    assert m1["mc"] == m2["mc"]


# ----------------------------------------------------------------------
# numerical input validation and one-trial accuracy
# ----------------------------------------------------------------------
@pytest.mark.parametrize("bad_N", [0, 1.5])
@pytest.mark.parametrize("primitive", ["haar", "gue", "two_point"])
def test_ensemble_primitives_require_positive_integer_dimension(primitive,
                                                                 bad_N):
    rng = np.random.default_rng(0)
    fn = {"haar": sim.haar_unitary, "gue": sim.gue,
          "two_point": sim.two_point_matrix}[primitive]
    with pytest.raises(ValueError, match="N"):
        fn(bad_N, rng)


@pytest.mark.parametrize("bad_variance", [-1.0, float("nan"), float("inf")])
def test_gue_rejects_negative_or_non_finite_variance(bad_variance):
    with pytest.raises(ValueError, match="variance"):
        sim.gue(4, np.random.default_rng(0), variance=bad_variance)


@pytest.mark.parametrize("bad_a", [float("nan"), float("inf")])
def test_two_point_matrix_rejects_non_finite_radius(bad_a):
    with pytest.raises(ValueError, match="a"):
        sim.two_point_matrix(4, np.random.default_rng(0), a=bad_a)


def test_spectral_moments_rejects_empty_matrix():
    with pytest.raises(ValueError, match="non-empty"):
        sim.spectral_moments(np.empty((0, 0)), 2)


@pytest.mark.parametrize("bad_kmax", [-1, 1.5])
def test_spectral_moments_rejects_invalid_moment_count(bad_kmax):
    with pytest.raises(ValueError, match="kmax"):
        sim.spectral_moments(np.eye(2), bad_kmax)


@pytest.mark.parametrize("experiment", ["boxplus", "mp"])
@pytest.mark.parametrize("bad_trials", [0, -1, 1.5])
def test_mc_rejects_invalid_trial_counts(experiment, bad_trials):
    fn = (sim.boxplus_moments_mc if experiment == "boxplus"
          else sim.mp_moments_mc)
    with pytest.raises(ValueError, match="trials"):
        fn(N=4, trials=bad_trials, kmax=2)


@pytest.mark.parametrize("experiment", ["boxplus", "mp"])
@pytest.mark.parametrize("bad_N", [0, 1.5])
def test_mc_rejects_invalid_matrix_dimension(experiment, bad_N):
    fn = (sim.boxplus_moments_mc if experiment == "boxplus"
          else sim.mp_moments_mc)
    with pytest.raises(ValueError, match="N"):
        fn(N=bad_N, trials=1, kmax=2)


@pytest.mark.parametrize("experiment", ["boxplus", "mp"])
@pytest.mark.parametrize("bad_kmax", [-1, 1.5])
def test_mc_rejects_invalid_moment_count(experiment, bad_kmax):
    fn = (sim.boxplus_moments_mc if experiment == "boxplus"
          else sim.mp_moments_mc)
    with pytest.raises(ValueError, match="kmax"):
        fn(N=4, trials=1, kmax=bad_kmax)


@pytest.mark.parametrize("bad_w", [float("nan"), float("inf")])
def test_boxplus_mc_rejects_non_finite_width(bad_w):
    with pytest.raises(ValueError, match="w"):
        sim.boxplus_moments_mc(w=bad_w, N=4, trials=1, kmax=2)


@pytest.mark.parametrize("bad_a", [float("nan"), float("inf")])
def test_boxplus_mc_rejects_non_finite_radius(bad_a):
    with pytest.raises(ValueError, match=r"^a\b"):
        sim.boxplus_moments_mc(a=bad_a, N=4, trials=1, kmax=2)


@pytest.mark.parametrize("bad_lam", [float("nan"), float("inf")])
def test_mp_mc_rejects_non_finite_lambda(bad_lam):
    with pytest.raises(ValueError, match="lam"):
        sim.mp_moments_mc(lam=bad_lam, N=4, trials=1, kmax=2)


def test_mp_mc_rejects_empty_companion_wishart():
    with pytest.raises(ValueError, match="M"):
        sim.mp_moments_mc(lam=100.0, N=4, trials=1, kmax=2)


def test_single_trial_is_deterministic_and_accurate():
    kwargs = dict(N=96, trials=1, seed=3, kmax=4)
    first = sim.boxplus_moments_mc(**kwargs)
    second = sim.boxplus_moments_mc(**kwargs)
    assert first == second
    assert first["trials"] == 1.0
    assert first["max_rel_err"] < 0.01, first["rel_err"]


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
