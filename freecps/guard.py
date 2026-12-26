r"""freecps.guard: guardrails v2 — bibliography checking, citation-integrity
rules beyond linter.py's L5, automation of charter rule R4 (numbers carry
sources), and the aggregate ``check`` used as the package's CI gate.

This module extends ``freecps.linter`` (guardrails v1) with:

* **Bibliography checking** — ``load_bibliography`` /
  ``check_bibliography`` (rules B1-B3, see below).  These are
  BIBLIOGRAPHY rules, distinct from the linter's C1-C3 CLAIM-registry
  rules.
* **Citation integrity beyond L5** — ``lint_text_v2`` adds rule L6:
  a citation whose bibliography entry is verified=false must carry
  the ``[UNVERIFIED]`` tag in the same paragraph.
* **R4 automation** — ``lint_text_v2`` adds rule L7: a number quoted
  to 4+ significant decimals must be followed within 40 characters by
  a source tag ('exact', 'anchor', '(E<digits>' or '[UNVERIFIED]').
* **CI gate** — ``aggregate_check`` runs seven checks (imports, the
  three numeric anchors, bibliography, claims registry, report
  linting) and returns ``{'ok': bool, 'checks': [...]}``.

Bibliography rules
------------------
B1  entry missing a required field (title, authors, year, venue,
    verified, note) or with an empty title/authors.
B2  'verified' present but not a bool.
B3  entry with verified=false whose note does not contain the
    '[UNVERIFIED]' flag (charter rule R5: unverifiable references are
    marked in the bibliography entry itself); an all-letter mnemonic
    key (e.g. FreeStam) must itself carry verified=false.

Text rules added on top of v1's L1/L2/L3/L5
-------------------------------------------
L6  every citation ``[Key]`` whose bibliography entry has
    verified=false must also have '[UNVERIFIED]' in the same
    paragraph (text between double newlines).
L7  every figure quoted to 4+ significant digits — and every number
    with 3+ decimal places, the rule as previously implemented — must
    be followed within 40 characters by one of: 'exact', 'anchor',
    '(E' + digits, '[UNVERIFIED]'.  (Numbers inside the tags
    themselves are naturally fine.)

Citation keys
-------------
Author-year keys follow the L5 grammar ``^[A-Za-z]{2,}[0-9]{2,4}$``
(Voi98, NiSp06, AGZ10, Blachman65, ...).  All-letter mnemonic keys
(e.g. ``FreeStam``, the program's honest flag for its one external
conditional dependency) are admitted as a second convention; such an
entry must be verified=false and carry '[UNVERIFIED]' in its note
(enforced by B3).

'reports' check false-positive classification
---------------------------------------------
research/charter.md and README.md are self-documenting: they quote
the banned words as rule definitions (R2/R3), name their own rules in
bold titles and parenthetical rule lists, and tabulate
machine-verified anchors.  The reports check therefore masks, before
counting violations: fenced code blocks and inline code (the
"code-block false positives"), markdown table rows, and — for the
prose rules L1/L2/L3/L6 only — quoted spans, bold spans and
parenthesized spans.  A finding that survives in plain prose is a
violation; every masked finding is counted in the check's detail.
"""

from __future__ import annotations

import json
import os
import re

from .linter import lint_claims, lint_text

__all__ = [
    "aggregate_check",
    "check_bibliography",
    "lint_text_v2",
    "load_bibliography",
]

# -- citation-key grammar ----------------------------------------------
#: author-year keys (the linter L5 grammar): Voi98, AGZ10, ...
KEY_AUTHOR_YEAR = re.compile(r"^[A-Za-z]{2,}[0-9]{2,4}$")
#: all-letter mnemonic keys for named internal dependencies: FreeStam
KEY_MNEMONIC = re.compile(r"^[A-Za-z]{3,}$")

#: any bracketed citation token in a report (superset of linter.CITE,
#: so mnemonic keys such as [FreeStam] are also recognized)
CITE_ANY = re.compile(r"\[([A-Za-z][A-Za-z0-9]{2,})\]")

# -- rule L7 (charter R4 automation) -----------------------------------
#: numbers with three or more decimal places
FOUR_PLUS_DECIMALS = re.compile(r"\d+\.\d{3,}")
#: a decimal number, split into its integer and fractional parts
DECIMAL_NUMBER = re.compile(r"(?<![\d.])(\d+)\.(\d+)(?![\d.])")
#: how many significant digits a figure carries (charter R4 counts
#: significant digits, so 12.34 has four and 0.123 has three)
SIGNIFICANT_DIGITS = 4
#: source tags that must follow such a number within 40 characters
SOURCE_TAG = re.compile(r"exact|anchor|\(E[0-9]|\[UNVERIFIED\]",
                        re.IGNORECASE)
#: how far after the number a tag may appear
TAG_WINDOW = 40

#: fields every bibliography entry must carry
REQUIRED_FIELDS = ("title", "authors", "year", "venue", "verified",
                   "note")


# ----------------------------------------------------------------------
# bibliography
# ----------------------------------------------------------------------
def load_bibliography(path: str) -> dict:
    """Load a bibliography JSON (key -> entry) and validate key shape.

    Raises ValueError when the JSON is not an object or a key matches
    neither the author-year grammar ``^[A-Za-z]{2,}[0-9]{2,4}$`` nor
    the all-letter mnemonic convention (FreeStam).
    """
    with open(path, encoding="utf-8") as f:
        bib = json.load(f)
    if not isinstance(bib, dict):
        raise ValueError(
            f"bibliography must be a JSON object mapping citation keys "
            f"to entries, got {type(bib).__name__}")
    for key in bib:
        if not (KEY_AUTHOR_YEAR.match(key) or KEY_MNEMONIC.match(key)):
            raise ValueError(
                f"unknown citation-key shape: {key!r} (expected "
                "^[A-Za-z]{2,}[0-9]{2,4}$ or an all-letter mnemonic "
                "key)")
    return bib


def check_bibliography(bib: dict) -> list[dict]:
    """Charter checks on a bibliography; returns B1-B3 findings.

    Findings use the linter dict shape
    ({'rule', 'desc', 'match', 'line'}); there is no line in a JSON
    registry, so 'line' is 0 (as with the linter's C1-C3).
    """
    findings = []
    for key, entry in bib.items():
        if not isinstance(entry, dict):
            findings.append({"rule": "B1",
                             "desc": f"entry {key}: not an object",
                             "match": key, "line": 0})
            continue
        for field in REQUIRED_FIELDS:
            if field not in entry:
                findings.append({"rule": "B1", "match": key, "line": 0,
                                 "desc": f"entry {key}: missing required "
                                         f"field '{field}'"})
        for field in ("title", "authors"):
            if field in entry and not str(entry[field] or "").strip():
                findings.append({"rule": "B1", "match": key, "line": 0,
                                 "desc": f"entry {key}: empty '{field}'"})
        if "verified" in entry and not isinstance(entry["verified"], bool):
            findings.append({"rule": "B2", "match": key, "line": 0,
                             "desc": f"entry {key}: 'verified' must be a "
                                     f"bool, got "
                                     f"{type(entry['verified']).__name__}"})
        if entry.get("verified") is False and \
                "[UNVERIFIED]" not in str(entry.get("note", "")):
            findings.append({"rule": "B3", "match": key, "line": 0,
                             "desc": f"entry {key}: verified=false "
                                     "requires '[UNVERIFIED]' in its "
                                     "note"})
        if KEY_MNEMONIC.match(key) and entry.get("verified") is True:
            findings.append({"rule": "B3", "match": key, "line": 0,
                             "desc": f"entry {key}: all-letter mnemonic "
                                     "key must have verified=false"})
    return findings


# ----------------------------------------------------------------------
# text linting (v2)
# ----------------------------------------------------------------------
def _paragraph_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) offsets of paragraphs: text between double newlines."""
    spans = []
    start = 0
    for m in re.finditer(r"\r?\n\r?\n", text):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    return spans


def _significant_digits(int_part: str, frac_part: str) -> int:
    """Significant digits of a decimal figure.

    Leading zeros do not count and trailing zeros of the integer part
    do not count either: 0.123 carries three significant digits and
    12.34 carries four.
    """
    whole = int_part.lstrip("0").rstrip("0")
    return len(whole) + len(frac_part.lstrip("0"))


def _l7_numbers(text: str) -> list[tuple[int, int]]:
    """The spans of every figure charter R4 covers.

    A figure is covered when it has three or more decimal places (the
    rule as implemented) or when it carries four or more significant
    digits (the charter's own wording).
    """
    spans: set[tuple[int, int]] = set()
    for mt in FOUR_PLUS_DECIMALS.finditer(text):
        spans.add((mt.start(), mt.end()))
    for mt in DECIMAL_NUMBER.finditer(text):
        if _significant_digits(mt.group(1), mt.group(2)) >= SIGNIFICANT_DIGITS:
            spans.add((mt.start(), mt.end()))
    return sorted(spans)


def lint_text_v2(text: str, bibliography: dict | None = None,
                 claims_registry=None,
                 known_citations: set[str] | None = None) -> list[dict]:
    """Guardrails-v2 lint of a report text; returns a list of findings.

    Starts from ``linter.lint_text`` (L1 placeholder, L2 overclaim,
    L3 proved-without-registration, L5 unknown citation — with the
    bibliography keys as known citations when a bibliography is given
    and none were supplied), then adds L6 and L7 (see module docstring).
    """
    if bibliography is not None and known_citations is None:
        known_citations = set(bibliography)
    findings = list(lint_text(text, known_citations=known_citations,
                             claims_registry=claims_registry))
    # L6: unverified citations must be tagged in the same paragraph
    if bibliography is not None:
        for start, end in _paragraph_spans(text):
            para = text[start:end]
            for mt in CITE_ANY.finditer(para):
                entry = bibliography.get(mt.group(1))
                if isinstance(entry, dict) \
                        and entry.get("verified") is False \
                        and "[UNVERIFIED]" not in para:
                    findings.append({
                        "rule": "L6",
                        "desc": "unverified citation used without "
                                "[UNVERIFIED] tag",
                        "match": mt.group(1),
                        "line": text[:start + mt.start()].count("\n") + 1})
    # L7 (charter R4): a figure quoted to 4+ significant digits needs a
    # nearby source tag. The rule as implemented also covers every
    # number with three or more decimal places; the union is used, so
    # the gate only ever gets stricter.
    for start, end in _l7_numbers(text):
        window = text[end:end + TAG_WINDOW]
        if not SOURCE_TAG.search(window):
            findings.append({
                "rule": "L7",
                "desc": "figure quoted to 4+ significant digits without a "
                        "source tag (exact / anchor / (E.. / [UNVERIFIED])",
                "match": text[start:end],
                "line": text[:start].count("\n") + 1})
    return findings


# ----------------------------------------------------------------------
# aggregate CI gate
# ----------------------------------------------------------------------
def aggregate_check(pkg_root: str | None = None) -> dict:
    """Run the seven guardrail checks; never raises.

    Returns ``{'ok': bool, 'checks': [{'name', 'ok', 'detail'}, ...]}``.
    Each check runs in its own try/except so one failure does not
    abort the rest; ``pkg_root`` defaults to the directory containing
    the freecps package (derived from this file).
    """
    if pkg_root is None:
        pkg_root = os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))
    pkg_root = os.path.abspath(pkg_root)
    checks: list[dict] = []

    def run(name: str, fn) -> None:
        try:
            ok, detail = fn()
            checks.append({"name": name, "ok": bool(ok),
                          "detail": str(detail)})
        except Exception as e:            # CI gate: keep going
            checks.append({"name": name, "ok": False,
                           "detail": f"{type(e).__name__}: {e}"})

    run("imports", lambda: _check_imports())
    run("anchor_phi", lambda: _check_anchor_phi())
    run("anchor_cascade", lambda: _check_anchor_cascade())
    run("anchor_gap", lambda: _check_anchor_gap())
    run("bibliography", lambda: _check_bibliography_file(pkg_root))
    run("claims", lambda: _check_claims_file(pkg_root))
    run("reports", lambda: _check_reports_file(pkg_root))
    return {"ok": all(c["ok"] for c in checks), "checks": checks}


# -- individual checks -------------------------------------------------
def _check_imports():
    import importlib
    for name in ("freecps.freeprob", "freecps.freepair", "freecps.simulate",
                 "freecps.control", "freecps.linter", "freecps.guard"):
        importlib.import_module(name)
    research = importlib.import_module("freecps.research")
    for attr in ("Claims", "Catalog", "EXPERIMENTS"):
        if not hasattr(research, attr):
            raise AttributeError(f"freecps.research is missing {attr}")
    return True, ("freeprob, freepair, simulate, control, linter, guard "
                  "+ research (Claims, Catalog, EXPERIMENTS) import "
                  "cleanly")


def _check_anchor_phi():
    from .research.experiments import phi_star_of_law
    out = phi_star_of_law("semicircle", 0.5, 24)
    if out["exact"] != 2.0:
        return False, f"exact anchor is {out['exact']}, expected 2.0"
    err = out["error"]
    return err < 1e-9, (f"Phi*(S(0.5)) = {out['phi_star']:.12f}, exact "
                       f"2.0, error {err:.2e} (< 1e-9)")


def _check_anchor_cascade():
    from .research.experiments import cascade_moments
    out = cascade_moments()            # default E8 stages
    mean = out["mean"]
    return abs(mean - 2.45) < 1e-9, (
        f"cascade mean = {mean:.12f} (E8 anchor 2.45, "
        f"stages {out['stages']})")


def _check_anchor_gap():
    from .research.experiments import gap_table
    rows = gap_table([0.5, 1.0, 2.0], 24)
    bad = [r["w"] for r in rows if not r["bound_ok"]]
    wd = ", ".join(f"{r['w']:g}->{r['w_delta']:.3f}" for r in rows)
    detail = f"Delta >= 1/w on w = 0.5, 1, 2 (w*Delta: {wd})"
    if bad:
        return False, detail + f"; VIOLATED at w = {bad}"
    return True, detail


def _state_dir() -> str:
    """Directory of the shipped research state (ships with the package).

    The bibliography, the claims registry and the catalog are package
    data, so a pip install carries them too and the gate works from an
    installed wheel, not only from a source checkout.
    """
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "research", "state")


def _check_bibliography_file(pkg_root):
    bib = load_bibliography(os.path.join(_state_dir(),
                                         "bibliography.json"))
    findings = check_bibliography(bib)
    unverified = [k for k, e in bib.items()
                  if e.get("verified") is False]
    return not findings, (
        f"{len(bib)} entries, {len(findings)} finding(s); unverified: "
        f"{', '.join(unverified) if unverified else 'none'}")


def _check_claims_file(pkg_root):
    from .research import Claims
    reg = Claims(path=os.path.join(_state_dir(), "claims.json"))
    findings = lint_claims(reg)
    s = reg.summary()
    return not findings, (
        f"{len(reg.claims)} claims, {len(findings)} finding(s) "
        f"(proved {s['proved']}, verified {s['verified']}, "
        f"machine {s['machine']}, conditional {s['conditional']}, "
        f"conjectured {s['conjectured']}, open {s['open']})")


# -- the 'reports' check ------------------------------------------------
_REPORT_FILES = ("research/charter.md", "README.md")

_FENCED = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE = re.compile(r"`[^`\n]*`")
_TABLE_ROW = re.compile(r"^\|.*$", re.MULTILINE)
_QUOTED = re.compile(r'"[^"\n]*"')
_BOLD = re.compile(r"\*\*[^*\n]+\*\*")
#: parens may wrap across a line break (multi-line parentheticals)
_PAREN = re.compile(r"\([^()]*\)", re.DOTALL)

#: code-like spans: masked before both the L5/L7 and L1/L2 passes
_CODE_SPANS = (_FENCED, _INLINE_CODE, _TABLE_ROW)
#: self-documentation mention spans: masked additionally for L1/L2/L3/L6
_MENTION_SPANS = (_QUOTED, _BOLD, _PAREN)


def _mask(text: str, patterns) -> str:
    """Blank out spans with spaces (same length, so line numbers hold).

    Newlines inside a masked span are kept as newlines: replacing them
    with spaces would shift the line number of every later finding and
    make genuine violations look like masked false positives.
    """
    out = text
    for rx in patterns:
        out = rx.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), out)
    return out


def _check_reports_file(pkg_root):
    bib = load_bibliography(os.path.join(_state_dir(),
                                         "bibliography.json"))
    keys = set(bib)
    parts = []
    ok = True
    # a source checkout carries its own reports and must have them;
    # an installed wheel carries no charter or README, and a report
    # that is not there is not a violation
    source_checkout = os.path.exists(os.path.join(pkg_root,
                                                   "pyproject.toml"))
    for rel in _REPORT_FILES:
        path = os.path.join(pkg_root, rel)
        if not os.path.exists(path):
            if source_checkout:
                return False, f"{rel}: missing"
            continue
        with open(path, encoding="utf-8") as f:
            raw = f.read()
        raw_f = lint_text_v2(raw, bibliography=bib, known_citations=keys)
        code = _mask(raw, _CODE_SPANS)
        mention = _mask(code, _MENTION_SPANS)
        # a violation must also be a genuine (unmasked) finding; masking
        # can never create one, only remove characters
        raw_ids = {(f["rule"], f["match"], f["line"]) for f in raw_f}
        viol = [f for f in lint_text_v2(code, bibliography=bib,
                                        known_citations=keys)
                if f["rule"] in ("L5", "L7")
                and (f["rule"], f["match"], f["line"]) in raw_ids]
        viol += [f for f in lint_text_v2(mention, bibliography=bib,
                                         known_citations=keys)
                 if f["rule"] in ("L1", "L2", "L3", "L6")
                 and (f["rule"], f["match"], f["line"]) in raw_ids]
        if viol:
            ok = False
        viol_ids = {(f["rule"], f["match"], f["line"]) for f in viol}
        fps = [f for f in raw_f
               if (f["rule"], f["match"], f["line"]) not in viol_ids]
        counts: dict[str, int] = {}
        for f in fps:
            counts[f["rule"]] = counts.get(f["rule"], 0) + 1
        fps_txt = ", ".join(f"{r}x{n}" for r, n in sorted(counts.items())) \
            or "none"
        parts.append(f"{rel}: {len(viol)} violation(s), {len(fps)} "
                     f"false positive(s) in code/table/self-documentation "
                     f"contexts [{fps_txt}]")
    if not parts:
        return True, "no report files in this installation"
    return ok, "; ".join(parts)
