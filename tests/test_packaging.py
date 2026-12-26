"""The gate has to work from an installed wheel, not only a checkout.

The research state (the bibliography, the claims registry and the
catalog) is package data. These tests fail if it stops shipping: the
aggregate gate would then raise FileNotFoundError for anyone who
installed the wheel instead of cloning the repository.
"""

import os

from freecps.research import catalog as catalog_mod


def _package_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(catalog_mod.__file__)))


class TestPackagedResearchState:
    """The gate has to work from an installed wheel, not only a checkout."""

    def test_state_files_are_inside_the_package(self):
        pkg = os.path.dirname(os.path.abspath(catalog_mod.__file__))
        state = os.path.join(pkg, "state")
        for name in ("bibliography.json", "claims.json", "catalog.json"):
            assert os.path.exists(os.path.join(state, name)), name

    def test_gate_reads_the_packaged_state(self):
        from freecps import guard
        ok, detail = guard._check_bibliography_file(_package_root())
        assert ok, detail
        ok, detail = guard._check_claims_file(_package_root())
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
