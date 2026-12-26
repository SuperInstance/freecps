"""Tests: anchor checks on the validated numerics + engine round-trips.

Run with:  python -m pytest tests/ -q      (or: python tests/test_all.py)
"""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freecps import freepair as fpp
from freecps import freeprob as fp
from freecps.linter import lint_claims, lint_text
from freecps.research import (
    Catalog,
    Claims,
    Iteration,
    cascade_moments,
    gap_table,
    phi_star_of_law,
    verify_observation_theorem,
)


# ----------------------------------------------------------------------
# core numerics anchors (the machine-verified results of E1-E9)
# ----------------------------------------------------------------------
def test_semicircle_phi_exact():
    r = fp.semicircle_cumulants(0.5, 50)
    m = fp.moments_from_cumulants(r, 50)
    ph = fp.chebyshev_phi_star(m, 2 * np.sqrt(0.5), 24)
    assert abs(ph["partial"][-1] - 2.0) < 1e-9


def test_word_wick_anchors():
    rX = {2: 0.5}
    assert fpp.tau_word(tuple("xx"), rX) == 0.5
    assert fpp.tau_word(tuple("ss"), rX) == 1.0
    assert abs(fpp.tau_word(tuple("xs"), rX)) < 1e-15
    assert abs(fpp.tau_word(tuple("xsxs"), rX)) < 1e-15
    assert fpp.tau_word(tuple("xxss"), rX) == 0.5
    assert fpp.tau_word(tuple("sxxs"), rX) == 0.5


def test_theorem_b_semicircle_machine():
    rX = {2: 0.5}
    out = fpp.verify_observation_theorem(rX, 2 * np.sqrt(0.5), 0.6,
                                          max_deg=4, D=24, h_deg=None)
    assert max(out["resX"], out["resY"]) < 1e-12
    assert abs(out["phi_pair_direct"] - (2.0 + 2 / 0.6)) < 1e-9


def test_two_point_soft_phi_finite():
    out = phi_star_of_law("two_point_soft", 0.2, D=24)
    assert 2.0 < out["phi_star"] < 3.5   # E1 value: ~2.56


def test_gap_bound():
    rows = gap_table([0.5, 1.0, 2.0], D=24)
    assert all(r["bound_ok"] for r in rows)
    assert all(1.0 <= r["w_delta"] <= 1.6 for r in rows)


def test_cascade_mean_exact():
    out = cascade_moments([("wishart", 0.5), ("two_block", 2.5),
                           ("two_block", 1.8)], D=20)
    assert abs(out["mean"] - 1.0 * 1.75 * 1.4) < 1e-9   # 2.45 (E8)


def test_verify_observation_soft():
    out = verify_observation_theorem(0.6, max_deg=3, D=20, h_deg=8)
    assert max(out["resX"], out["resY"]) < 1e-8


# ----------------------------------------------------------------------
# research engine
# ----------------------------------------------------------------------
def test_claims_roundtrip_and_guards():
    reg = Claims()
    reg.add("B1", "observation channel formula", "conjectured")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "claims.json")
        reg.save(p)
        reg2 = Claims(path=p)
        assert reg2.get("B1").status == "conjectured"
    # cannot jump to proved without proof
    try:
        reg.settle("B1", "proved")
        raise AssertionError("settle to proved without a proof reference "
                             "must be rejected")
    except ValueError:
        pass
    reg.settle("B1", "verified", evidence=["E6"])
    assert reg.get("B1").status == "verified"
    assert reg.summary()["verified"] == 1


def test_catalog_roundtrip_and_matrix():
    cat = Catalog()
    cat.add(id="S1", concept="k-sensor arrays",
            algebraic_object="tuples", information_measure="Phi*",
            control_analog="coordination", question="Delta_k floor?",
            status="C/O")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "cat.json")
        cat.save(p)
        cat2 = Catalog(path=p)
        assert cat2.get("S1").concept == "k-sensor arrays"
    md = cat.matrix_markdown()
    assert "S1" in md and "k-sensor" in md
    cat.get("S1").resolve("P/V", "settled in iter 3")
    assert len(cat.get("S1").history) == 1


def test_iteration_report_seven_sections():
    it = Iteration(number=1, target="S1")
    it.run(experiment_names=["phi_star_of_law"])
    md = it.render_markdown()
    for i in range(1, 8):
        assert f"## {i}." in md
    assert "phi_star_of_law" in md


# ----------------------------------------------------------------------
# linter
# ----------------------------------------------------------------------
def test_linter_placeholders_and_overclaims():
    findings = lint_text("This is clearly a TODO item with XXX marks.")
    rules = {f["rule"] for f in findings}
    assert "L1" in rules and "L2" in rules


def test_linter_claims():
    reg = Claims()
    reg.add("X1", "a claim", "proved")          # no proof ref: C1
    reg.add("X2", "another", "verified")        # no evidence: C2
    findings = lint_claims(reg)
    assert any(f["rule"] == "C1" for f in findings)
    assert any(f["rule"] == "C2" for f in findings)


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
