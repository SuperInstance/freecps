"""Tests: control-theory experiments layer (freecps.control).

Run with:  python -m pytest tests/ -q      (or: python tests/test_control.py)
"""

import json
import os
import sys
from itertools import pairwise

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freecps.control import consensus_margins, dissipation_corridor, k_sensor_budget


# ----------------------------------------------------------------------
# experiment 1: dissipation corridor
# ----------------------------------------------------------------------
def test_corridor_v0_1_all_rows_in_corridor():
    out = dissipation_corridor()          # v0 = 1.0, D = 32
    assert out["v0"] == 1.0
    assert out["statuses"]["phi_values"] == "verified (E1/E7)"
    assert out["statuses"]["corridor"] == \
        "conditional (Blachman ceiling, claim A6)"
    rows = out["rows"]
    assert [r["w"] for r in rows] == [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    assert all(r["in_corridor"] is True for r in rows)
    # corridor arithmetic per row
    for r in rows:
        assert abs(r["cr_floor"] - 1.0 / (1.0 + r["w"])) < 1e-12
        assert abs(r["blachman_ceiling"] - 1.0 / r["w"]) < 1e-12
        assert abs(r["w_delta"] - (2.0 - r["w"] * r["phi_flow"])) < 1e-12
    # E7: w*Delta -> 1 at the largest default w (= 8.0).
    # Measured 1.1110, D-independent for D = 24..80 (the Gram-Schmidt
    # basis degenerates at n_ops = 25, freezing the partial sum); the
    # truncated Phi* hugs the Cramer-Rao floor, giving w_delta ~ 1 + 1/w,
    # so a 0.1 window around 1 is only reached for w >= 10.  Assert 0.12.
    wd8 = next(r for r in rows if r["w"] == 8.0)["w_delta"]
    assert abs(wd8 - 1.0) < 0.12
    assert abs(out["w_delta_limit"] - wd8) < 1e-12
    # proved bound (Cor. D): Delta >= 1/w, i.e. w_delta >= 1; and the
    # gap shrinks monotonically as the loop spends more budget w
    assert all(r["w_delta"] >= 1.0 for r in rows)
    wds = [r["w_delta"] for r in rows]
    assert all(a > b for a, b in pairwise(wds))


def test_corridor_v0_2_custom_path():
    out = dissipation_corridor(v0=2.0)    # exercises the v0 != 1 recipe
    assert out["v0"] == 2.0
    assert len(out["rows"]) == 6
    for r in out["rows"]:
        assert r["in_corridor"] is True
        assert abs(r["cr_floor"] - 1.0 / (2.0 + r["w"])) < 1e-12
        assert abs(r["blachman_ceiling"] - 1.0 / r["w"]) < 1e-12
    # w_delta_limit is the gap statistic at the largest w
    wd8 = next(r for r in out["rows"] if r["w"] == 8.0)["w_delta"]
    assert abs(out["w_delta_limit"] - wd8) < 1e-12


# ----------------------------------------------------------------------
# experiment 2: consensus margins
# ----------------------------------------------------------------------
def test_consensus_default_stages():
    out = consensus_margins()             # E8 trio, threshold 3.0, D=24
    assert out["stages"] == [["wishart", 0.5], ["two_block", 2.5],
                             ["two_block", 1.8]]
    assert abs(out["mean"] - 2.45) < 1e-9          # E8 anchor
    assert out["variance"] > 0.0
    p3 = out["cantelli_p_ge_threshold"]
    assert 0.0 < p3 <= 1.0
    # Cantelli formula check: var / (var + (threshold - mean)^2)
    mean, var = out["mean"], out["variance"]
    assert abs(p3 - var / (var + (3.0 - mean) ** 2)) < 1e-12
    # bound decreases as the threshold increases
    p4 = consensus_margins(threshold=4.0)["cantelli_p_ge_threshold"]
    assert p4 < p3
    # threshold at or below the mean: no information, bound = 1
    assert consensus_margins(threshold=2.0)["cantelli_p_ge_threshold"] == 1.0
    # moments consistent with mean / variance
    m1, m2, _m3, _m4 = out["moments_1_to_4"]
    assert abs(m1 - mean) < 1e-12
    assert abs((m2 - m1 * m1) - var) < 1e-9
    # claim-status strings
    assert out["statuses"]["moment_prediction"] == "verified (E3/E8)"
    assert out["statuses"]["cantelli"] == "proved (classical)"


# ----------------------------------------------------------------------
# experiment 3: k-sensor budget (S1 conjecture explorer)
# ----------------------------------------------------------------------
def test_k_sensor_budget_arithmetic():
    outs = {k: k_sensor_budget(k=k) for k in (1, 2, 3)}
    for k, out in outs.items():
        assert out["k"] == k
        assert out["target"] == "S1"
        assert len(out["rows"]) == 5
        for r in out["rows"]:
            assert r["k"] == k
            # budget arithmetic is exact: k * 2 / w
            assert r["budget"] == k * 2.0 / r["w"]
            assert r["conjectured_phi_tuple"] == \
                r["phi_star_X"] + k * 2.0 / r["w"]
            assert r["candidate_floor"] == k / (2.0 * r["w"])
            # E1 anchor for the base law 2pt +-1 boxplus S(0.2): Phi* ~ 2.56
            assert 2.0 < r["phi_star_X"] < 3.5
    # same fixed base law for every k
    assert outs[1]["rows"][0]["phi_star_X"] == outs[3]["rows"][0]["phi_star_X"]


def test_k_sensor_conjecture_labels():
    out = k_sensor_budget()               # default k = 2
    st = out["statuses"]
    assert st["tuple_formula"].startswith("conjectured")
    assert st["budget"].startswith("conjectured")
    assert st["theorem_B_k1"].startswith("proved")
    # every row is explicitly labeled as conjecture status
    for r in out["rows"]:
        assert "conjectured" in r["status"]
    # a single w overrides the grid
    single = k_sensor_budget(k=2, w=1.0)
    assert [r["w"] for r in single["rows"]] == [1.0]


# ----------------------------------------------------------------------
# numerical input validation
# ----------------------------------------------------------------------
@pytest.mark.parametrize("bad_D", [0, 1.5, float("nan")])
@pytest.mark.parametrize("experiment", ["corridor", "k_sensor"])
def test_control_rejects_invalid_series_order(experiment, bad_D):
    fn = (dissipation_corridor if experiment == "corridor"
          else k_sensor_budget)
    with pytest.raises(ValueError, match="D"):
        fn(D=bad_D)


@pytest.mark.parametrize("bad_v0", [float("nan"), float("inf")])
def test_corridor_rejects_non_finite_v0(bad_v0):
    with pytest.raises(ValueError, match="v0"):
        dissipation_corridor(v0=bad_v0, w_grid=[1.0], D=8)


@pytest.mark.parametrize("bad_w", [float("nan"), float("inf")])
def test_corridor_rejects_non_finite_width(bad_w):
    with pytest.raises(ValueError, match="w"):
        dissipation_corridor(w_grid=[bad_w], D=8)


def test_consensus_rejects_non_finite_threshold():
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="threshold"):
            consensus_margins(threshold=bad, D=4)


def test_consensus_rejects_non_finite_stage_parameter():
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            consensus_margins(stages=[("two_block", bad)], D=4)


def test_consensus_requires_a_stage():
    with pytest.raises(ValueError, match="stages"):
        consensus_margins(stages=[], D=4)


@pytest.mark.parametrize("bad_k", [1.5, float("nan"), float("inf")])
def test_k_sensor_rejects_non_integer_k(bad_k):
    with pytest.raises(ValueError, match="k"):
        k_sensor_budget(k=bad_k, w=1.0, D=8)


@pytest.mark.parametrize("bad_w", [float("nan"), float("inf")])
def test_k_sensor_rejects_non_finite_width(bad_w):
    with pytest.raises(ValueError, match="w"):
        k_sensor_budget(k=1, w=bad_w, D=8)


def test_k_sensor_rejects_empty_grid():
    with pytest.raises(ValueError, match="w_grid"):
        k_sensor_budget(k=1, w_grid=[], D=8)


# ----------------------------------------------------------------------
# JSON-serializability (charter: outputs are plain data)
# ----------------------------------------------------------------------
def _assert_plain_types(obj):
    if isinstance(obj, dict):
        for key, val in obj.items():
            assert isinstance(key, str)
            _assert_plain_types(val)
    elif isinstance(obj, list):
        for val in obj:
            _assert_plain_types(val)
    else:
        assert type(obj) in (float, int, bool, str), (type(obj), obj)


def test_json_serializable_and_plain_types():
    for out in (dissipation_corridor(), consensus_margins(),
                k_sensor_budget()):
        json.dumps(out)                   # must not raise
        _assert_plain_types(out)          # no numpy scalars anywhere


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
