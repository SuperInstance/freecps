"""Tests: finite-N Monte-Carlo cross-validation layer (simulate.py).

Run with:  PYTHONPATH=. python3 tests/test_simulate.py
       or  python -m pytest tests/test_simulate.py -q
"""

import os
import sys

import numpy as np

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
    assert out["rel_err"][1] < 0.08, f"m2 rel_err = {out['rel_err'][1]}"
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
    assert out["rel_err"][1] < 0.05, f"m2 rel_err = {out['rel_err'][1]}"


def test_determinism():
    r1 = sim.boxplus_moments_mc(N=96, trials=2, seed=3, kmax=4)
    r2 = sim.boxplus_moments_mc(N=96, trials=2, seed=3, kmax=4)
    assert r1["mc"] == r2["mc"]
    assert r1["theory"] == r2["theory"]
    m1 = sim.mp_moments_mc(N=96, trials=2, seed=3, kmax=4)
    m2 = sim.mp_moments_mc(N=96, trials=2, seed=3, kmax=4)
    assert m1["mc"] == m2["mc"]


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
