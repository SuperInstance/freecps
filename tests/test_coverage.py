"""Focused tests for previously unreached validation and boundary paths."""

import importlib
import json
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from freecps import cli, control, guard, linter, plotting, simulate
from freecps import freeprob as fp
from freecps.research import catalog as catalog_mod
from freecps.research import claims as claims_mod
from freecps.research import experiments as exp
from freecps.research import iterate as iterate_mod


# ----------------------------------------------------------------------
# exact numerical limits and malformed power-series inputs
# ----------------------------------------------------------------------
def test_series_multiplication_with_empty_operand_returns_zero_series():
    result = fp.ser_mul(np.array([1.0, 2.0]), np.array([]), 3)
    np.testing.assert_array_equal(result, np.zeros(4))


@pytest.mark.parametrize("series", [np.array([1.0, 1.0]), np.array([0.0, 0.0])])
def test_series_reversion_requires_zero_constant_and_nonzero_linear_term(series):
    with pytest.raises(ValueError, match=r"b\[0\]=0 and b\[1\]!=0"):
        fp.ser_revert(series, 1)


@pytest.mark.parametrize("converter", [fp.cumulants_from_moments, fp.S_from_moments])
@pytest.mark.parametrize("moments", [np.array(1.0), np.array([])])
def test_moment_converters_require_nonempty_vectors(converter, moments):
    with pytest.raises(ValueError, match="nonempty one-dimensional"):
        converter(moments, 2)


def test_chebyshev_rejects_negative_degree():
    with pytest.raises(ValueError, match="D must be nonnegative"):
        fp.chebyshev_phi_star(np.array([1.0]), 1.0, -1)


def test_chebyshev_rejects_short_moment_sequence():
    with pytest.raises(ValueError, match=r"moments m\[0\] through m\[2\*D\]"):
        fp.chebyshev_phi_star(np.array([1.0, 0.0, 0.5]), 1.0, 2)


def test_chebyshev_rejects_nonfinite_moments():
    with pytest.raises(ValueError, match="only finite moments"):
        fp.chebyshev_phi_star(np.array([1.0, np.nan]), 1.0, 0)


def test_semicircle_score_curve_is_x_over_variance():
    variance = 0.5
    degree = 4
    moments = fp.law_semicircle_moments(variance, 2 * degree)
    phi = fp.chebyshev_phi_star(moments, 2 * np.sqrt(variance), degree)
    xs = np.array([-1.0, -0.25, 0.0, 0.5, 1.2])
    np.testing.assert_allclose(
        fp.h_curve_from_phi(phi, xs), xs / variance, rtol=0, atol=2e-11
    )


def test_stieltjes_square_root_has_the_asymptotic_z_branch_on_both_sides():
    expected = np.sqrt(3.0)
    assert fp._sqrt_zbranch(2.0, 1.0) == pytest.approx(expected)
    assert fp._sqrt_zbranch(-2.0, 1.0) == pytest.approx(-expected)


def test_cauchy_transform_closed_forms_outside_their_supports():
    semicircle = fp.G_semicircle(1.0)
    two_point = fp.G_two_point(2.0)
    assert semicircle(3.0) == pytest.approx((3.0 - np.sqrt(5.0)) / 2.0)
    assert two_point(3.0) == pytest.approx(3.0 / 5.0)


def test_semicircle_cauchy_transform_rejects_negative_variance():
    with pytest.raises(ValueError, match="finite and nonnegative"):
        fp.G_semicircle(-1.0)


def test_zero_width_biane_composition_is_the_original_transform():
    base = fp.G_two_point(1.0)
    composed = fp.biane_compose(base, 0.0)
    z = 3.0 + 0.25j
    assert composed(z) == base(z)


def test_biane_finite_two_cycle_reports_nonconvergence():
    # With G_mu(z) = z and w = 3, the damped iteration has multiplier -1:
    # g alternates between 1 and -1/2 forever without becoming non-finite.
    transform = fp.biane_compose(lambda z: complex(z), 3.0)
    with pytest.raises(RuntimeError, match="did not converge"):
        transform(1.0)


def test_density_curve_uses_poisson_boundary_values_and_clips_negative_values():
    xs = np.array([-1.0, 0.0, 2.0])
    eps = 0.25
    expected = eps / (np.pi * (xs**2 + eps**2))
    np.testing.assert_allclose(
        fp.density_curve(lambda z: 1.0 / z, xs, eps), expected,
        rtol=2e-15, atol=0,
    )
    np.testing.assert_array_equal(
        fp.density_curve(lambda z: 1.0 + 1.0j, xs, eps), np.zeros(3)
    )


# ----------------------------------------------------------------------
# remaining public validation paths
# ----------------------------------------------------------------------
def test_dissipation_corridor_rejects_an_empty_grid():
    with pytest.raises(ValueError, match="w_grid must be non-empty"):
        control.dissipation_corridor(w_grid=[], D=4)


def test_mp_simulation_rejects_overflow_in_companion_dimension():
    smallest_positive = np.nextafter(0.0, 1.0)
    with pytest.raises(ValueError, match=r"N / lam must be finite"):
        simulate.mp_moments_mc(lam=smallest_positive, N=1, trials=1, kmax=1)


def test_linter_does_not_treat_a_markdown_link_label_as_a_citation():
    findings = linter.lint_text(
        "Read [MadeUp](https://example.invalid/reference).",
        known_citations=set(),
    )
    assert findings == []


def test_conditional_claim_without_caveat_is_a_registry_violation():
    registry = claims_mod.Claims()
    registry.add("C1", "Depends on an external theorem", "conditional")
    findings = linter.lint_claims(registry)
    assert len(findings) == 1
    assert findings[0]["rule"] == "C3"
    assert findings[0]["match"] == "C1"
    assert "without external caveat" in findings[0]["desc"]


def test_phi_convergence_rejects_an_unknown_law(tmp_path):
    path = tmp_path / "unknown.png"
    with pytest.raises(ValueError, match="unknown law 'other'"):
        plotting.plot_phi_convergence(path, D=4, laws=["other"])
    assert not path.exists()


def test_corridor_plot_marks_a_violation_in_its_title(monkeypatch, tmp_path):
    rows = [{
        "w": 1.0,
        "cr_floor": 0.5,
        "blachman_ceiling": 1.0,
        "phi_flow": 2.0,
        "in_corridor": False,
    }]
    monkeypatch.setattr(
        plotting, "dissipation_corridor",
        lambda **kwargs: {"rows": rows, "w_delta_limit": -1.0},
    )
    saved = {}

    def capture(fig, path):
        import matplotlib.pyplot as plt

        saved["title"] = fig.get_suptitle()
        plt.close(fig)
        return str(path)

    monkeypatch.setattr(plotting, "_save_png", capture)
    out = plotting.plot_dissipation_corridor(tmp_path / "corridor.png", w_grid=[1.0])
    assert out["all_in_corridor"] is False
    assert out["w_delta_limit"] == -1.0
    assert saved["title"].endswith("— corridor VIOLATED on this grid")


def test_simulation_plot_uses_a_finite_scale_for_all_zero_moments(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        plotting, "boxplus_moments_mc",
        lambda **kwargs: {
            "theory": [0.0, 0.0], "mc": [0.0, 0.0],
            "rel_err": [0.0, 0.0], "max_rel_err": 0.0,
        },
    )
    saved = {}

    def capture(fig, path):
        import matplotlib.pyplot as plt

        saved["ylim"] = fig.axes[0].get_ylim()
        plt.close(fig)
        return str(path)

    monkeypatch.setattr(plotting, "_save_png", capture)
    out = plotting.plot_theory_vs_simulation(tmp_path / "zeros.png", kmax=2)
    assert out["max_rel_err"] == 0.0
    assert saved["ylim"] == pytest.approx((0.0, 1.2))


# ----------------------------------------------------------------------
# guardrail failure paths: every failure must remain visible
# ----------------------------------------------------------------------
def test_bibliography_loader_rejects_a_non_object_json_document(tmp_path):
    path = tmp_path / "bibliography.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match=r"must be a JSON object.*got list"):
        guard.load_bibliography(str(path))


def test_bibliography_checker_reports_non_objects_and_continues():
    valid = {
        "title": "Title", "authors": "Author", "year": 2020,
        "venue": "Venue", "verified": True, "note": "",
    }
    findings = guard.check_bibliography({"Bad00": None, "Good00": valid})
    assert findings == [{
        "rule": "B1", "desc": "entry Bad00: not an object",
        "match": "Bad00", "line": 0,
    }]


def test_aggregate_guardrail_records_exceptions_and_runs_all_checks(monkeypatch):
    def broken_imports():
        raise RuntimeError("boom")

    monkeypatch.setattr(guard, "_check_imports", broken_imports)
    for name in ("_check_anchor_phi", "_check_anchor_cascade", "_check_anchor_gap"):
        monkeypatch.setattr(guard, name, lambda: (True, "ok"))
    for name in (
        "_check_bibliography_file", "_check_claims_file",
        "_check_research_state_file", "_check_reports_file"
    ):
        monkeypatch.setattr(guard, name, lambda _root: (True, "ok"))

    out = guard.aggregate_check()
    assert out["ok"] is False
    assert len(out["checks"]) == 8
    assert out["checks"][0] == {
        "name": "imports", "ok": False, "detail": "RuntimeError: boom"
    }
    assert all(check["ok"] for check in out["checks"][1:])


def test_import_guard_rejects_an_incomplete_research_namespace(monkeypatch):
    def fake_import(name):
        if name == "freecps.research":
            return SimpleNamespace(Claims=object, Catalog=object)
        return object()

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with pytest.raises(AttributeError, match="missing EXPERIMENTS"):
        guard._check_imports()


def test_phi_guard_rejects_a_moved_exact_anchor(monkeypatch):
    monkeypatch.setattr(
        exp, "phi_star_of_law",
        lambda *args: {"exact": 3.0, "phi_star": 3.0, "error": 0.0},
    )
    ok, detail = guard._check_anchor_phi()
    assert ok is False
    assert detail == "exact anchor is 3.0, expected 2.0"


def test_gap_guard_reports_every_violating_width(monkeypatch):
    monkeypatch.setattr(exp, "gap_table", lambda *args: [
        {"w": 0.5, "bound_ok": False, "w_delta": 0.25},
        {"w": 1.0, "bound_ok": True, "w_delta": 1.0},
        {"w": 2.0, "bound_ok": False, "w_delta": 0.5},
    ])
    ok, detail = guard._check_anchor_gap()
    assert ok is False
    assert "VIOLATED at w = [0.5, 2.0]" in detail


# ----------------------------------------------------------------------
# research-engine status and report contracts
# ----------------------------------------------------------------------
def test_claim_settle_rejects_unknown_status_without_mutating_claim():
    registry = claims_mod.Claims()
    registry.add("X1", "statement", "open")
    with pytest.raises(ValueError, match="bad status 'unknown'"):
        registry.settle("X1", "unknown")
    assert registry.get("X1").status == "open"


def test_claim_settle_records_conditional_caveat_and_status_filters():
    registry = claims_mod.Claims()
    registry.add("X1", "statement", "open")
    claim = registry.settle("X1", "conditional", caveat="Blachman bound")
    assert claim.status == "conditional"
    assert claim.caveat == "Blachman bound"
    assert registry.by_status("conditional") == [claim]
    assert registry.by_status("open") == []


def test_problem_resolve_rejects_bad_status_without_recording_history():
    problem = catalog_mod.Problem(
        id="X1", concept="c", algebraic_object="a", information_measure="m",
        control_analog="c", question="q?", status="O",
    )
    with pytest.raises(ValueError, match="bad status 'settled'"):
        problem.resolve("settled", "must not be recorded")
    assert problem.status == "O"
    assert problem.history == []


def test_catalog_get_raises_key_error_for_an_unknown_problem():
    with pytest.raises(KeyError, match="missing"):
        catalog_mod.Catalog().get("missing")


def test_arcsine_soft_wrapper_has_no_semicircle_exact_anchor():
    out = exp.phi_star_of_law("arcsine_soft", 0.2, 8)
    assert out["law"] == "arcsine_soft"
    assert out["phi_star"] > 0
    assert "exact" not in out
    assert "error" not in out


def test_phi_wrapper_rejects_an_unknown_law():
    with pytest.raises(ValueError, match="unknown law 'other'"):
        exp.phi_star_of_law("other", 0.5, 4)


def test_observation_wrapper_preserves_boolean_and_none_results(monkeypatch):
    monkeypatch.setattr(
        exp.fpp, "verify_observation_theorem",
        lambda *args, **kwargs: {"flag": True, "payload": None, "count": 1},
    )
    out = exp.verify_observation_theorem(max_deg=1, D=1, h_deg=1)
    assert out == {"flag": True, "payload": None, "count": 1.0}
    assert out["flag"] is True


def test_iteration_honours_supplied_summary_and_results_notes():
    iteration = iterate_mod.Iteration(number=1, target="S1")
    iteration.experiments.append("custom")
    iteration.results["custom"] = {"value": 7}
    iteration.notes.update(summary="Researcher summary", results="Researcher results")
    report = iteration.render_markdown()
    assert "Researcher summary" in report
    assert "Researcher results" in report
    assert '"value": 7' in report
    assert "Experiments run:" not in report


def test_run_iteration_marks_an_attached_catalog_and_saves_results(
    monkeypatch, tmp_path
):
    monkeypatch.setitem(
        iterate_mod.EXPERIMENTS, "coverage_probe", lambda: {"value": 7}
    )
    iteration = iterate_mod.run_iteration(
        number=3, target="S1", experiment_names=["coverage_probe"],
        catalog=catalog_mod.Catalog(), outdir=str(tmp_path),
    )
    assert iteration.notes["catalog"] == "*see matrix below*"
    assert iteration.results == {"coverage_probe": {"value": 7}}
    assert (tmp_path / "iteration_3.md").is_file()
    saved = json.loads((tmp_path / "iteration_3.json").read_text(encoding="utf-8"))
    assert saved["results"] == {"coverage_probe": {"value": 7}}


# ----------------------------------------------------------------------
# CLI usage errors, dispatch, and custom-registry persistence
# ----------------------------------------------------------------------
@pytest.mark.parametrize("require", [cli._require_finite, cli._require_positive])
def test_cli_numeric_guards_convert_type_failures_to_value_errors(require):
    class Unfloatable:
        def __float__(self):
            raise TypeError("not numeric")

    with pytest.raises(ValueError, match="value must be finite"):
        require("value", Unfloatable())


def _run_cli(capsys, *argv):
    code = cli.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.mark.parametrize(
    ("stage", "message"),
    [("other:1", "unknown stage kind"), ("wishart:nope", "must be a number")],
)
def test_cli_rejects_bad_cascade_stage_kind_and_number(capsys, stage, message):
    code, _, err = _run_cli(capsys, "cascade", "--stages", stage)
    assert code == 2
    assert message in err


def test_cli_phi_without_a_closed_form_anchor_succeeds(capsys):
    code, out, err = _run_cli(
        capsys, "phi", "--law", "arcsine_soft", "--v", "0.2", "--D", "8"
    )
    assert code == 0
    assert '"law": "arcsine_soft"' in out
    assert "exact =" not in out
    assert err == ""


def test_cli_iterate_rejects_a_whitespace_only_target(capsys, tmp_path):
    outdir = tmp_path / "iterations"
    code, _, err = _run_cli(
        capsys, "iterate", "--number", "1", "--target", "   ",
        "--outdir", str(outdir),
    )
    assert code == 2
    assert "target must be non-empty" in err
    assert not outdir.exists()


def test_cli_mp_simulation_dispatches_arguments_and_success(monkeypatch, capsys):
    seen = {}

    def fake_mp(lam, N, trials, seed, kmax):
        seen["args"] = (lam, N, trials, seed, kmax)
        return {
            "theory": [0.5], "mc": [0.5], "rel_err": [0.0], "max_rel_err": 0.0,
        }

    monkeypatch.setattr(simulate, "mp_moments_mc", fake_mp)
    code, out, err = _run_cli(
        capsys, "simulate", "--law", "marchenko_pastur", "--lam", "0.5",
        "--N", "8", "--trials", "2", "--seed", "7", "--kmax", "1",
    )
    assert code == 0
    assert seen["args"] == (0.5, 8, 2, 7, 1)
    assert "MP(lam=0.5)" in out
    assert "PASS" in out
    assert err == ""


def test_cli_rejects_nonfinite_two_point_radius(capsys):
    code, _, err = _run_cli(capsys, "simulate", "--a", "nan")
    assert code == 2
    assert "a must be finite, got nan" in err


@pytest.mark.parametrize("command", ["simulate", "plot"])
def test_cli_rejects_zero_two_point_radius(capsys, command):
    code, _, err = _run_cli(capsys, command, "--a", "0")
    assert code == 2
    assert "a must be nonzero" in err


@pytest.mark.parametrize(
    "argv",
    [("corridor", "--w", "0"), ("ksensors", "--w", "0"),
     ("ksensors", "--wgrid", "0")],
)
def test_cli_rejects_nonpositive_optional_widths(capsys, argv):
    code, _, err = _run_cli(capsys, *argv)
    assert code == 2
    assert "w must be finite and positive" in err


def test_cli_plot_dispatches_each_nondefault_figure(monkeypatch, capsys, tmp_path):
    calls = []

    def recorder(kind):
        def record(path, **kwargs):
            calls.append((kind, path, kwargs))
            return {"path": path, "value": 1.0}
        return record

    monkeypatch.setattr(plotting, "plot_phi_convergence", recorder("phi"))
    monkeypatch.setattr(plotting, "plot_gap_curve", recorder("gap"))
    monkeypatch.setattr(plotting, "plot_dissipation_corridor", recorder("corridor"))
    monkeypatch.setattr(plotting, "plot_theory_vs_simulation", recorder("sim"))
    for figure in ("phi", "gap", "corridor", "sim"):
        code, out, err = _run_cli(
            capsys, "plot", "--figure", figure, "--out", str(tmp_path)
        )
        assert code == 0
        assert f"{figure:9s} ->" in out
        assert err == ""
    assert [call[0] for call in calls] == ["phi", "gap", "corridor", "sim"]
    assert all(call[1].startswith(str(tmp_path)) for call in calls)


def test_cli_check_reports_bibliography_errors(capsys, tmp_path):
    path = tmp_path / "bad-bibliography.json"
    path.write_text(json.dumps({"Xx00": {}}), encoding="utf-8")
    code, out, err = _run_cli(capsys, "check", "--bib", str(path))
    assert code == 1
    assert "[B1]" in out
    assert "missing required field 'title'" in out
    assert err == ""


def test_cli_claims_add_persists_a_custom_registry(capsys, tmp_path):
    path = tmp_path / "claims.json"
    code, out, err = _run_cli(
        capsys, "claims", "--registry", str(path), "--add",
        "X1", "conjectured", "A falsifiable statement",
    )
    assert code == 0
    assert "added claim X1 [conjectured]" in out
    assert err == ""
    registry = claims_mod.Claims(path=str(path))
    assert registry.get("X1").statement == "A falsifiable statement"
    assert registry.get("X1").status == "conjectured"


def test_cli_catalog_add_persists_a_custom_registry(capsys, tmp_path):
    path = tmp_path / "catalog.json"
    code, out, err = _run_cli(
        capsys, "catalog", "--registry", str(path), "--add",
        "X1", "New concept", "O",
    )
    assert code == 0
    assert "version 1" in out
    assert "New concept" in out
    assert err == ""
    catalog = catalog_mod.Catalog(path=str(path))
    problem = catalog.get("X1")
    assert problem.concept == "New concept"
    assert problem.status == "O"
    assert problem.question == "(added via CLI)"
