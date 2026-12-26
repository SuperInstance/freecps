"""Tests: guardrails v2 (freecps.guard) — bibliography, L6/L7, CI gate.

Run with:  PYTHONPATH=. python3 tests/test_guard.py
       or  python -m pytest tests/test_guard.py -q
"""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freecps.guard import (
    _check_reports_file,
    aggregate_check,
    check_bibliography,
    lint_text_v2,
    load_bibliography,
)
from freecps.linter import lint_text
from freecps.research import Claims

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: the bibliography ships inside the package (package data)
BIB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(
        sys.modules["freecps"].__file__)),
    "research", "state", "bibliography.json")
BIB = load_bibliography(BIB_PATH)


# ----------------------------------------------------------------------
# bibliography loading and checking
# ----------------------------------------------------------------------
def test_load_bibliography_real():
    bib = load_bibliography(BIB_PATH)
    assert len(bib) == 6
    unverified = [k for k, e in bib.items() if e["verified"] is False]
    assert unverified == ["FreeStam"]
    assert "[UNVERIFIED]" in bib["FreeStam"]["note"]
    assert all(bib[k]["verified"] is True for k in bib if k != "FreeStam")


def test_load_bibliography_key_shape():
    # mnemonic (FreeStam) and author-year keys both load; junk does not
    bad = {"Voi98": BIB["Voi98"], "Bad-Key!": BIB["Voi98"]}
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "bib.json")
        with open(p, "w") as f:
            json.dump(bad, f)
        try:
            load_bibliography(p)
            raise AssertionError("expected ValueError for key 'Bad-Key!'")
        except ValueError:
            pass


def test_check_bibliography_real_clean():
    assert check_bibliography(BIB) == []


def test_check_bibliography_bad_entries():
    bad = {
        "Xx00": {"title": "T", "authors": "A", "year": 2000,   # clean
                 "venue": "V", "verified": True, "note": ""},
        "Mi01": {"authors": "A", "year": 2001, "venue": "V",   # B1
                 "note": ""},           # missing title and 'verified'
        "Em02": {"title": "   ", "authors": "A", "year": 2002,  # B1
                 "venue": "V", "verified": True, "note": ""},  # empty title
        "Ty03": {"title": "T", "authors": "A", "year": 2003,    # B2
                 "venue": "V", "verified": "yes", "note": ""},
        "Un04": {"title": "T", "authors": "A", "year": 2004,    # B3
                 "venue": "V", "verified": False, "note": "no tag here"},
    }
    findings = check_bibliography(bad)
    rules = {f["rule"] for f in findings}
    assert rules == {"B1", "B2", "B3"}
    assert all(set(f) == {"rule", "desc", "match", "line"}
               and f["line"] == 0 for f in findings)


# ----------------------------------------------------------------------
# lint_text_v2: rule L6 (unverified citations)
# ----------------------------------------------------------------------
def test_lint_v2_L6_unverified_citation():
    text = ("We rely on [FreeStam] for the upper bound.\n\n"
            "An unrelated paragraph follows.")
    f = [x for x in lint_text_v2(text, bibliography=BIB)
         if x["rule"] == "L6"]
    assert len(f) == 1
    assert f[0]["match"] == "FreeStam"
    assert f[0]["desc"] == ("unverified citation used without "
                            "[UNVERIFIED] tag")
    # verified citations never trigger L6
    assert not [x for x in lint_text_v2("[Voi98] gives the background.",
                                        bibliography=BIB)
                if x["rule"] == "L6"]


def test_lint_v2_L6_tag_scope_is_paragraph():
    tagged = "We rely on [FreeStam] [UNVERIFIED] for the upper bound."
    assert not [x for x in lint_text_v2(tagged, bibliography=BIB)
                if x["rule"] == "L6"]
    # a tag in a DIFFERENT paragraph does not clear the citation's own
    other_para = ("We rely on [FreeStam] for the upper bound.\n\n"
                  "Elsewhere the report says [UNVERIFIED] once.")
    f = [x for x in lint_text_v2(other_para, bibliography=BIB)
         if x["rule"] == "L6"]
    assert len(f) == 1 and f[0]["match"] == "FreeStam"


# ----------------------------------------------------------------------
# lint_text_v2: rule L7 (charter R4 — numbers carry sources)
# ----------------------------------------------------------------------
def test_lint_v2_L7_numbers_need_source():
    text = "The measured value was 0.1234 on the grid."
    f = [x for x in lint_text_v2(text) if x["rule"] == "L7"]
    assert len(f) == 1 and f[0]["match"] == "0.1234"
    assert f[0]["desc"] == ("figure quoted to 4+ significant digits without a "
                            "source tag (exact / anchor / (E.. / [UNVERIFIED])")
    for tagged in ("The measured value was 0.1234 (E10).",
                   "The measured value was 0.1234 exact.",
                   "The measured value was 0.1234 (anchor of E1).",
                   "The measured value was 0.1234 [UNVERIFIED]."):
        assert not [x for x in lint_text_v2(tagged) if x["rule"] == "L7"], \
            tagged


def test_lint_v2_L7_window_40_chars():
    near = "value 0.1234 " + "z" * 30 + " exact"    # tag inside window
    assert not [x for x in lint_text_v2(near) if x["rule"] == "L7"]
    far = "value 0.1234 " + "z" * 45 + " exact"    # tag beyond 40 chars
    f = [x for x in lint_text_v2(far) if x["rule"] == "L7"]
    assert len(f) == 1 and f[0]["match"] == "0.1234"


# ----------------------------------------------------------------------
# lint_text_v2: v1 inheritance and L5 semantics
# ----------------------------------------------------------------------
def test_lint_v2_inherits_v1_rules():
    text = "This is clearly a TODO item with XXX marks."
    rules = {x["rule"] for x in lint_text_v2(text)}
    assert "L1" in rules and "L2" in rules


def test_lint_v2_L5_semantics_preserved():
    # bibliography given -> its keys are known citations -> no L5
    assert not [x for x in lint_text_v2("[Voi98] is the source.",
                                         bibliography=BIB)
                if x["rule"] == "L5"]
    # no bibliography, no known citations -> v1 semantics -> no L5
    assert not [x for x in lint_text_v2("[Voi98] is the source.")
                if x["rule"] == "L5"]
    # unknown key against the bibliography -> L5 fires
    f = [x for x in lint_text_v2("[Junk99] is not in the bibliography.",
                                  bibliography=BIB)
         if x["rule"] == "L5"]
    assert len(f) == 1 and f[0]["match"] == "Junk99"


# ----------------------------------------------------------------------
# aggregate CI gate
# ----------------------------------------------------------------------
def test_aggregate_check_all_ok():
    agg = aggregate_check(pkg_root=REPO)
    if not agg["ok"]:
        for c in agg["checks"]:
            print(f"    [{c['name']}] ok={c['ok']}: {c['detail']}")
    assert agg["ok"] is True
    assert len(agg["checks"]) == 8
    assert [c["name"] for c in agg["checks"]] == [
        "imports", "anchor_phi", "anchor_cascade", "anchor_gap",
        "bibliography", "claims", "research_state", "reports"]
    assert all(c["ok"] for c in agg["checks"])



# ----------------------------------------------------------------------
# adversarial cases / regressions
# ----------------------------------------------------------------------
def test_lint_text_L2_ignores_quoted_overclaim():
    quoted = 'The charter bans "clearly" and "obviously".'
    assert not [f for f in lint_text(quoted) if f["rule"] == "L2"]
    plain = lint_text("This result is clearly wrong.")
    assert [f for f in plain if f["rule"] == "L2"]


def test_lint_text_L3_claim_id_word_boundary():
    reg = Claims()
    reg.add("X1", "a conjectured claim", "conjectured")
    assert [f for f in lint_text("Claim X1 is proved.",
                                 claims_registry=reg) if f["rule"] == "L3"]
    assert not [f for f in lint_text("dataX1 is proved.",
                                     claims_registry=reg)
                if f["rule"] == "L3"]


def test_lint_v2_L5_unknown_mnemonic_citation():
    f = [x for x in lint_text_v2("[MadeUp] is not in the bibliography.",
                                 bibliography=BIB) if x["rule"] == "L5"]
    assert len(f) == 1 and f[0]["match"] == "MadeUp"
    # real mnemonic keys and status tags are not flagged as unknown
    assert not [x for x in lint_text_v2("[FreeStam] [UNVERIFIED] here.",
                                        bibliography=BIB)
                if x["rule"] in ("L5", "L6")]


def test_lint_v2_L6_crlf_paragraph_boundary():
    text = ("We rely on [FreeStam] for the bound.\r\n\r\n"
            "Elsewhere [UNVERIFIED] once.")
    f = [x for x in lint_text_v2(text, bibliography=BIB)
         if x["rule"] == "L6"]
    assert len(f) == 1 and f[0]["match"] == "FreeStam"


def test_check_bibliography_mnemonic_key_must_be_unverified():
    entry = dict(BIB["FreeStam"])
    entry["verified"] = True
    entry["note"] = ""
    findings = check_bibliography({"FreeStam": entry})
    assert any(f["rule"] == "B3" and f["match"] == "FreeStam"
               for f in findings)


def test_reports_check_after_code_block_catches_violation():
    bt = chr(96) * 3
    fence = bt + "\nexample code\n" + bt
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "research"))
        with open(os.path.join(d, "research", "charter.md"),
                  "w", encoding="utf-8") as f:
            f.write("# Charter\n\n" + fence
                    + "\n\nThis result is clearly a TODO.\n")
        with open(os.path.join(d, "README.md"), "w", encoding="utf-8") as f:
            f.write("# README\n")
        ok, detail = _check_reports_file(d)
    assert ok is False
    assert "research/charter.md: 2 violation(s)" in detail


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


# ----------------------------------------------------------------------
# L7: charter R4 — a figure quoted to 4+ significant digits
# ----------------------------------------------------------------------
def test_l7_flags_a_figure_with_four_significant_digits():
    """12.34 carries four significant digits; it used to pass unflagged."""
    findings = lint_text_v2("the mean is 12.34 with no source")
    hits = [f for f in findings if f["rule"] == "L7"]
    assert hits, findings
    assert hits[0]["match"] == "12.34"


def test_l7_flags_a_large_integer_part():
    findings = lint_text_v2("the mean is 123.4 with no source")
    assert any(f["rule"] == "L7" and f["match"] == "123.4"
               for f in findings), findings


def test_l7_accepts_a_source_tag_for_four_significant_digits():
    for tag in ("exact", "anchor", "(E10", "[UNVERIFIED]"):
        findings = lint_text_v2(f"the mean is 12.34 {tag}")
        assert not [f for f in findings if f["rule"] == "L7"], (tag, findings)


def test_l7_still_flags_three_decimal_places():
    """The gate did not get weaker: three decimals still needs a tag."""
    findings = lint_text_v2("the value 0.123 here")
    assert any(f["rule"] == "L7" for f in findings), findings


def test_l7_does_not_flag_three_significant_digits():
    findings = lint_text_v2("the value 2.45 here")
    assert not [f for f in findings if f["rule"] == "L7"], findings
