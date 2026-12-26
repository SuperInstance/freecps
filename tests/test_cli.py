"""CLI smoke tests: every subcommand runs, exit codes are correct.

Guards regressions like the v0.3.0 bare `freecps gap` crash (finding
A-1 of the pre-1.0.0 audit).
"""

import io
import os
import sys
import tempfile
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freecps.cli import main


def run_cli(*argv):
    """Run the CLI, return (exit_code, output)."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = main(list(argv))
    return code, buf.getvalue()


def _tmp():
    return tempfile.mkdtemp(prefix="freecps_cli_")


# ---------------------------------------------------------------- anchors
def test_selftest():
    code, out = run_cli("selftest")
    assert code == 0 and "SELFTEST: PASS" in out


def test_phi_semucircle_exact_anchor():
    code, out = run_cli("phi", "--law", "semicircle", "--v", "0.5")
    assert code == 0 and "PASS" in out


def test_theoremb():
    code, out = run_cli("theoremb", "--maxdeg", "3", "--hdeg", "8")
    assert code == 0 and "PASS" in out


# ------------------------------------------------- regression: bare `gap`
def test_gap_bare():                       # was a TypeError crash in 0.3.0
    code, out = run_cli("gap")
    assert code == 0 and "PASS on grid" in out


def test_gap_with_grid():
    code, out = run_cli("gap", "--w", "0.5", "1.0", "2.0")
    assert code == 0 and "PASS on grid" in out


def test_gap_bad_w_clean_error():
    code, _out = run_cli("gap", "--w", "0")
    assert code == 2            # clean usage error, no traceback


def test_cascade_default():
    code, out = run_cli("cascade")
    assert code == 0 and "2.45" in out


def test_cascade_bad_stage_clean_error():
    code, _out = run_cli("cascade", "--stages", "bogus")
    assert code == 2


# ------------------------------------------------ v0.2.0 command surface
def test_simulate_fast():
    code, out = run_cli("simulate", "--N", "192", "--trials", "3",
                        "--kmax", "4")
    assert code == 0 and "PASS" in out


def test_corridor_default_and_empty_grid():
    code, out = run_cli("corridor")
    assert code == 0 and "PASS on grid" in out
    code, out = run_cli("corridor", "--w")
    assert code == 0


def test_consensus_default():
    code, out = run_cli("consensus")
    assert code == 0 and "Cantelli" in out and "2.4500" in out


def test_ksensors_conjecture_banner():
    code, out = run_cli("ksensors", "--k", "2")
    assert code == 0 and "CONJECTURE" in out and "S1" in out


# ------------------------------------------------------ v0.3.0 + engine
def test_plot_single_figure():
    out_dir = os.path.join(_tmp(), "figs")
    code, _out = run_cli("plot", "--figure", "gap", "--out", out_dir)
    assert code == 0 and os.path.exists(
        os.path.join(out_dir, "gap_curve.png"))


def test_check_gate():
    code, out = run_cli("check")
    assert code == 0 and "CHECK: PASS" in out


def test_lint_bad_report():
    bad = os.path.join(_tmp(), "bad.md")
    with open(bad, "w") as f:
        f.write("This is clearly a TODO [Fake99].\n")
    code, out = run_cli("lint", "--file", bad,
                        "--citations", "Voi98,Bia97")
    assert code == 1 and "L1" in out and "L5" in out


def test_lint_no_args_is_usage_error():
    code, _out = run_cli("lint")
    assert code == 2


def test_claims_default_registry_loaded():
    code, out = run_cli("claims")
    assert code == 0 and "B2" in out and "D1" in out   # shipped state


def test_catalog_default_registry_loaded():
    code, out = run_cli("catalog")
    assert code == 0 and "S1" in out and "version 4" in out


def test_iterate_writes_report():
    outdir = os.path.join(_tmp(), "iters")
    code, _out = run_cli("iterate", "--number", "99", "--target", "S1",
                        "--experiments", "phi_star_of_law",
                        "--outdir", outdir)
    assert code == 0
    assert os.path.exists(os.path.join(outdir, "iteration_99.md"))
    with open(os.path.join(outdir, "iteration_99.md")) as f:
        md = f.read()
    for i in range(1, 8):
        assert f"## {i}." in md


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
