"""Tests for the research engine (claims, catalog, iteration) and the
experiment wrappers, plus the documented contract of the plotting layer.

Every test here is deterministic: no network, no wall-clock dependence
and no unseeded randomness.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from freecps import plotting
from freecps.research import catalog as catalog_mod
from freecps.research import claims as claims_mod
from freecps.research import experiments as exp
from freecps.research import iterate as iterate_mod

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: the research state ships inside the package
STATE_DIR = os.path.join(os.path.dirname(os.path.abspath(catalog_mod.__file__)),
                         "state")
CATALOG_JSON = os.path.join(STATE_DIR, "catalog.json")
CLAIMS_JSON = os.path.join(STATE_DIR, "claims.json")


# ======================================================================
# experiment input validation
# ======================================================================
class TestExperimentValidation:
    """Invalid inputs must be rejected, not silently turned into NaN."""

    def test_gap_table_rejects_non_finite_width(self):
        # A NaN width is not caught by "w <= 0", so the row came back all-NaN.
        with pytest.raises(ValueError):
            exp.gap_table([float("nan")], D=8)

    def test_gap_table_rejects_infinite_width(self):
        with pytest.raises(ValueError):
            exp.gap_table([float("inf")], D=8)

    def test_gap_table_rejects_empty_grid(self):
        with pytest.raises(ValueError):
            exp.gap_table([], D=8)

    def test_gap_table_rejects_non_positive_width(self):
        with pytest.raises(ValueError):
            exp.gap_table([0.0], D=8)

    def test_gap_table_rejects_non_integer_order(self):
        with pytest.raises(ValueError):
            exp.gap_table([0.5], D=0)
        with pytest.raises(ValueError):
            exp.gap_table([0.5], D=1.5)

    def test_phi_star_rejects_non_finite_variance(self):
        with pytest.raises(ValueError):
            exp.phi_star_of_law("semicircle", float("nan"), 8)

    def test_phi_star_rejects_non_integer_order(self):
        with pytest.raises(ValueError):
            exp.phi_star_of_law("semicircle", 0.5, 0)
        with pytest.raises(ValueError):
            exp.phi_star_of_law("semicircle", 0.5, 2.5)

    def test_verify_observation_theorem_rejects_non_positive_w(self):
        # A negative width produced NaN residuals instead of an error.
        with pytest.raises(ValueError):
            exp.verify_observation_theorem(w=-1.0, max_deg=2, D=8, h_deg=4)
        with pytest.raises(ValueError):
            exp.verify_observation_theorem(w=float("nan"), max_deg=2, D=8,
                                           h_deg=4)

    def test_verify_observation_theorem_rejects_non_integer_degrees(self):
        with pytest.raises(ValueError):
            exp.verify_observation_theorem(w=0.6, max_deg=2.5, D=8, h_deg=4)
        with pytest.raises(ValueError):
            exp.verify_observation_theorem(w=0.6, max_deg=2, D=8, h_deg=0)

    def test_cascade_moments_rejects_empty_stages(self):
        # An empty stage list left the running S-transform at None and died
        # with "TypeError: 'NoneType' object is not subscriptable".
        with pytest.raises(ValueError):
            exp.cascade_moments([], D=8)

    def test_cascade_moments_rejects_non_finite_stage_parameter(self):
        with pytest.raises(ValueError):
            exp.cascade_moments([("wishart", float("nan"))], D=8)

    def test_cascade_moments_rejects_unknown_stage(self):
        with pytest.raises(ValueError):
            exp.cascade_moments([("nonesuch", 1.0)], D=8)

    def test_cascade_moments_rejects_non_integer_order(self):
        with pytest.raises(ValueError):
            exp.cascade_moments([("wishart", 0.5)], D=0)


# ======================================================================
# the maths still holds for valid input
# ======================================================================
class TestExperimentValues:
    def test_phi_star_of_semicircle_is_exact(self):
        out = exp.phi_star_of_law("semicircle", 0.5, 24)
        assert out["exact"] == pytest.approx(2.0, abs=1e-9)
        assert out["phi_star"] == pytest.approx(2.0, abs=1e-9)

    def test_gap_table_respects_the_floor(self):
        rows = exp.gap_table([0.5, 1.0, 2.0], D=16)
        assert len(rows) == 3
        for row in rows:
            assert row["bound_ok"], row
            assert row["delta"] >= row["floor"] - 1e-9, row

    def test_cascade_moments_mean_matches_the_anchor(self):
        out = exp.cascade_moments(D=24)
        assert out["mean"] == pytest.approx(2.45, abs=1e-9)


# ======================================================================
# claims registry
# ======================================================================
class TestClaimsRegistry:
    def test_shipped_claims_load(self):
        claims = claims_mod.Claims(CLAIMS_JSON)
        assert claims.claims, "the shipped claims registry is empty"
        ids = [c.id for c in claims.claims]
        assert len(ids) == len(set(ids)), "duplicate claim ids"

    def test_shipped_claims_have_charter_statuses(self):
        claims = claims_mod.Claims(CLAIMS_JSON)
        for c in claims.claims:
            assert c.status in claims_mod.STATUSES, c

    def test_proved_claim_needs_a_proof_reference(self):
        claims = claims_mod.Claims()
        claims.add("T1", "a statement", "conjectured")
        with pytest.raises(ValueError):
            claims.settle("T1", "proved")

    def test_verified_claim_needs_evidence(self):
        claims = claims_mod.Claims()
        claims.add("T2", "a statement", "conjectured")
        with pytest.raises(ValueError):
            claims.settle("T2", "verified")

    def test_machine_claim_needs_evidence(self):
        claims = claims_mod.Claims()
        claims.add("T3", "a statement", "conjectured")
        with pytest.raises(ValueError):
            claims.settle("T3", "machine")

    def test_settled_claim_cannot_be_demoted(self):
        claims = claims_mod.Claims()
        claims.add("T4", "a statement", "open")
        claims.settle("T4", "proved", proof="Thm B, sec 3.2")
        with pytest.raises(ValueError):
            claims.settle("T4", "open")

    def test_duplicate_claim_id_is_rejected(self):
        claims = claims_mod.Claims()
        claims.add("T5", "a statement", "open")
        with pytest.raises(KeyError):
            claims.add("T5", "another statement", "open")

    def test_unknown_claim_id_is_rejected(self):
        claims = claims_mod.Claims()
        with pytest.raises(KeyError):
            claims.get("nope")

    def test_unknown_status_is_rejected(self):
        with pytest.raises(ValueError):
            claims_mod.Claim(id="T6", statement="s", status="probbly")

    def test_summary_counts_every_claim(self):
        claims = claims_mod.Claims()
        claims.add("T7", "s", "open")
        claims.add("T8", "s", "proved", proof="p")
        summary = claims.summary()
        assert summary["total"] == 2
        assert summary["open"] == 1
        assert summary["proved"] == 1

    def test_registry_never_auto_promotes(self):
        """Adding a claim must not change its status on its own."""
        claims = claims_mod.Claims()
        c = claims.add("T9", "s", "conjectured")
        assert c.status == "conjectured"


# ======================================================================
# open-problem catalog
# ======================================================================
class TestCatalog:
    def test_shipped_catalog_loads(self):
        cat = catalog_mod.Catalog(path=CATALOG_JSON)
        assert cat.problems, "the shipped catalog is empty"
        assert cat.version >= 1

    def test_shipped_catalog_ids_are_unique(self):
        cat = catalog_mod.Catalog(path=CATALOG_JSON)
        ids = [p.id for p in cat.problems]
        assert len(ids) == len(set(ids)), "duplicate problem ids"

    def test_shipped_catalog_statuses_use_pvco_tokens(self):
        cat = catalog_mod.Catalog(path=CATALOG_JSON)
        for p in cat.problems:
            for tok in p.status.split("/"):
                assert tok in ("P", "V", "C", "O"), p

    def test_open_and_settled_partition_the_catalog(self):
        cat = catalog_mod.Catalog(path=CATALOG_JSON)
        assert len(cat.open_problems()) + len(cat.settled()) == len(cat.problems)

    def test_matrix_markdown_has_one_row_per_problem(self):
        cat = catalog_mod.Catalog(path=CATALOG_JSON)
        rows = [line for line in cat.matrix_markdown().splitlines()
                if line.startswith("|")]
        # header, separator, one row per problem
        assert len(rows) == len(cat.problems) + 2

    def test_duplicate_problem_id_is_rejected(self):
        cat = catalog_mod.Catalog()
        cat.add(id="X1", concept="c", algebraic_object="a",
                information_measure="m", control_analog="c",
                question="q?", status="O")
        with pytest.raises(KeyError):
            cat.add(id="X1", concept="c", algebraic_object="a",
                    information_measure="m", control_analog="c",
                    question="q?", status="O")

    def test_bad_status_token_is_rejected(self):
        with pytest.raises(ValueError):
            catalog_mod.Problem(id="X2", concept="c", algebraic_object="a",
                                information_measure="m", control_analog="c",
                                question="q?", status="Z")

    def test_resolve_records_the_history(self):
        cat = catalog_mod.Catalog()
        p = cat.add(id="X3", concept="c", algebraic_object="a",
                    information_measure="m", control_analog="c",
                    question="q?", status="O")
        p.resolve("C/O", note="explored")
        assert p.status == "C/O"
        assert p.history and "explored" in p.history[-1][1]

    def test_bump_records_the_changelog(self):
        cat = catalog_mod.Catalog()
        cat.add(id="X4", concept="c", algebraic_object="a",
                information_measure="m", control_analog="c",
                question="q?", status="O")
        v = cat.bump("note")
        assert v == 2
        assert cat.changelog and cat.changelog[-1][1].startswith("v2")


# ======================================================================
# the iteration engine
# ======================================================================
class TestIterationEngine:
    def test_report_has_the_seven_segments(self):
        it = iterate_mod.Iteration(number=1, target="S1")
        md = it.render_markdown()
        for i, section in enumerate(iterate_mod.SECTIONS, start=1):
            assert f"## {i}. {section}" in md, section
        assert len(iterate_mod.SECTIONS) == 7

    def test_report_segments_are_in_order(self):
        it = iterate_mod.Iteration(number=1, target="S1")
        md = it.render_markdown()
        positions = [md.index(f"## {i}. {s}")
                     for i, s in enumerate(iterate_mod.SECTIONS, start=1)]
        assert positions == sorted(positions)

    def test_catalog_section_is_rendered_when_attached(self):
        cat = catalog_mod.Catalog(path=CATALOG_JSON)
        it = iterate_mod.Iteration(number=1, target="S1")
        md = it.render_markdown(cat)
        assert "Open Problem Catalog" in md
        assert cat.problems[0].id in md

    def test_experiment_registry_holds_the_experiments(self):
        for name in ("phi_star_of_law", "gap_table",
                     "verify_observation_theorem", "cascade_moments"):
            assert name in exp.EXPERIMENTS, name

    def test_extend_registry_adds_the_simulation_and_control_layers(self):
        registry = iterate_mod.extend_registry()
        for name in ("boxplus_moments_mc", "mp_moments_mc",
                     "dissipation_corridor", "consensus_margins",
                     "k_sensor_budget"):
            assert name in registry, name

    def test_extend_registry_is_idempotent(self):
        before = dict(iterate_mod.extend_registry())
        after = dict(iterate_mod.extend_registry())
        assert before.keys() == after.keys()

    def test_save_writes_markdown_and_json(self, tmp_path):
        it = iterate_mod.Iteration(number=7, target="S1")
        md_path = it.save(str(tmp_path))
        assert os.path.exists(md_path)
        with open(os.path.join(str(tmp_path), "iteration_7.json")) as f:
            data = json.load(f)
        assert data["number"] == 7
        assert data["target"] == "S1"


# ======================================================================
# the plotting layer's documented contract
# ======================================================================
class TestPlottingContract:
    def test_module_exports_exactly_the_documented_figures(self):
        assert sorted(plotting.__all__) == sorted([
            "plot_phi_convergence", "plot_gap_curve",
            "plot_dissipation_corridor", "plot_theory_vs_simulation",
            "plot_consensus_loop"])

    def test_empty_grid_does_not_raise(self, tmp_path):
        """The module docstring: never raises on an empty grid."""
        out = plotting.plot_gap_curve(str(tmp_path / "gap.png"), w_grid=[])
        assert "path" in out
        out = plotting.plot_dissipation_corridor(
            str(tmp_path / "corr.png"), w_grid=[])
        assert "path" in out

    def test_no_figure_is_leaked(self, tmp_path):
        before = len(plt.get_fignums())
        plotting.plot_phi_convergence(str(tmp_path / "phi.png"), D=6)
        plotting.plot_gap_curve(str(tmp_path / "gap.png"), w_grid=[0.5, 1.0])
        plotting.plot_dissipation_corridor(str(tmp_path / "corr.png"),
                                           w_grid=[0.5, 1.0])
        plotting.plot_theory_vs_simulation(str(tmp_path / "sim.png"),
                                           N=64, trials=2)
        assert len(plt.get_fignums()) == before

    def test_parent_directories_are_created(self, tmp_path):
        target = tmp_path / "a" / "b" / "c" / "phi.png"
        out = plotting.plot_phi_convergence(str(target), D=6)
        assert os.path.exists(out["path"])

    def test_figure_files_are_written(self, tmp_path):
        out = plotting.plot_phi_convergence(str(tmp_path / "phi.png"), D=6)
        assert os.path.getsize(out["path"]) > 0

    def test_semicircle_limit_is_reported(self, tmp_path):
        out = plotting.plot_phi_convergence(str(tmp_path / "phi.png"), D=16)
        assert out["semicircle_limit"] == pytest.approx(2.0, abs=1e-6)


# ======================================================================
# the research state ships with the package
# ======================================================================
class TestPackagedResearchState:
    """The gate has to work from an installed wheel, not only a checkout."""

    def test_state_files_are_inside_the_package(self):
        pkg = os.path.dirname(os.path.abspath(catalog_mod.__file__))
        state = os.path.join(pkg, "state")
        for name in ("bibliography.json", "claims.json", "catalog.json"):
            assert os.path.exists(os.path.join(state, name)), name

    def test_gate_reads_the_packaged_state(self):
        from freecps import guard
        ok, detail = guard._check_bibliography_file(os.path.dirname(
            os.path.dirname(os.path.abspath(catalog_mod.__file__))))
        assert ok, detail
        ok, detail = guard._check_claims_file(os.path.dirname(
            os.path.dirname(os.path.abspath(catalog_mod.__file__))))
        assert ok, detail

    def test_reports_check_skips_an_installation_without_reports(self, tmp_path):
        from freecps import guard
        ok, detail = guard._check_reports_file(str(tmp_path))
        assert ok, detail
        assert "no report files" in detail

    def test_reports_check_fails_a_checkout_that_lost_a_report(self, tmp_path):
        from freecps import guard
        (tmp_path / "pyproject.toml").write_text("[project]\n")
        ok, detail = guard._check_reports_file(str(tmp_path))
        assert not ok
        assert "missing" in detail

    def test_cli_default_registry_is_the_packaged_state(self):
        from freecps import cli
        path = cli._default_registry("claims.json")
        assert os.path.exists(path)
        assert os.path.basename(os.path.dirname(path)) == "state"
