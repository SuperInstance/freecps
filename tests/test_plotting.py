"""Tests for freecps.plotting — the four flagship figures (v0.3.0).

Each figure is rendered into a temporary directory and checked as a
real image: exists, non-trivial size, opens with PIL, large enough
(>= 800 x 500 px), and not blank (non-white pixel ratio > 0.005).
The Monte-Carlo figure uses small parameters (N=256, trials=3,
kmax=4) to keep the whole suite fast; everything else runs at the
publication defaults.

Run with:  python -m pytest tests/test_plotting.py -q
      or:  PYTHONPATH=. python3 tests/test_plotting.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freecps import plotting


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _check_png(path, min_w=800, min_h=500, min_bytes=10_000):
    """PNG sanity: exists, big enough, openable, and not blank."""
    assert os.path.isfile(path), f"PNG not written: {path}"
    size = os.path.getsize(path)
    assert size > min_bytes, f"PNG too small ({size} bytes): {path}"
    from PIL import Image
    im = Image.open(path)
    im.load()
    assert im.size[0] >= min_w, f"width {im.size[0]} < {min_w}: {path}"
    assert im.size[1] >= min_h, f"height {im.size[1]} < {min_h}: {path}"
    h = im.convert("L").histogram()
    ratio = 1 - h[255] / sum(h)
    assert ratio > 0.005, \
        f"figure looks blank (non-white ratio {ratio:.5f}): {path}"
    return ratio


# ----------------------------------------------------------------------
# the four flagship figures
# ----------------------------------------------------------------------
def test_plot_phi_convergence():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "phi_convergence.png")
        out = plotting.plot_phi_convergence(p)
        _check_png(p)
        assert out["path"] == p
        assert abs(out["semicircle_limit"] - 2.0) < 1e-6
        assert 2.0 < out["two_point_soft_limit"] < 3.5   # E1: ~2.56
        assert out["arcsine_terminal"] > 10.0             # diverges


def test_plot_gap_curve():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "gap_curve.png")
        out = plotting.plot_gap_curve(p)
        _check_png(p)
        assert out["path"] == p
        assert 0.9 < out["w_delta_edge"] < 1.5   # E7: ~1.11 at w = 8


def test_plot_dissipation_corridor():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "dissipation_corridor.png")
        out = plotting.plot_dissipation_corridor(p)
        _check_png(p)
        assert out["path"] == p
        assert out["all_in_corridor"] is True
        assert 1.0 < out["w_delta_limit"] < 1.5  # E7 edge: ~1.11


def test_plot_theory_vs_simulation():
    # small MC parameters (per the module contract the defaults are
    # N=512/trials=10/kmax=6; 256/3/4 keeps the suite fast)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "theory_vs_simulation.png")
        out = plotting.plot_theory_vs_simulation(p, N=256, trials=3,
                                                 kmax=4)
        _check_png(p)
        assert out["path"] == p
        assert out["max_rel_err"] < 0.05


# ----------------------------------------------------------------------
# robustness: empty grids never raise; subsets / custom grids
# ----------------------------------------------------------------------
def test_empty_grids_never_raise():
    with tempfile.TemporaryDirectory() as d:
        out1 = plotting.plot_phi_convergence(os.path.join(d, "a.png"),
                                             laws=[])
        out2 = plotting.plot_gap_curve(os.path.join(d, "b.png"),
                                       w_grid=[])
        out3 = plotting.plot_dissipation_corridor(os.path.join(d, "c.png"),
                                                  w_grid=[])
        for o in (out1, out2, out3):
            assert os.path.isfile(o["path"])       # still a valid figure
        assert abs(out1["semicircle_limit"] - 2.0) < 1e-6
        import math
        assert math.isnan(out2["w_delta_edge"])     # no edge on empty grid
        assert out3["all_in_corridor"] is True      # vacuously true


def test_laws_subset_and_custom_grid():
    with tempfile.TemporaryDirectory() as d:
        # a single-law subset still renders a complete, valid figure
        out = plotting.plot_phi_convergence(os.path.join(d, "s.png"),
                                             laws=["semicircle"])
        _check_png(os.path.join(d, "s.png"))
        assert abs(out["semicircle_limit"] - 2.0) < 1e-6
        # custom (non-default) grids propagate to the returned numbers
        out2 = plotting.plot_gap_curve(os.path.join(d, "g.png"),
                                       w_grid=[1.0, 2.0, 4.0], D=16)
        _check_png(os.path.join(d, "g.png"))
        assert 0.9 < out2["w_delta_edge"] < 1.5     # w*Delta ~1.2 at 4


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
