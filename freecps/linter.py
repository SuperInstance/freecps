"""freecps.linter: charter guardrails for reports and claims.

The research charter (see ``research/charter.md``) imposes
honesty rules on the program's outputs.  This linter checks text
(markdown/LaTeX) and claim registries against the mechanical subset:

Rules
-----
L1  No unresolved placeholders: "TODO", "XXX", "TBD", "[?]", "??",
    "to be determined", "placeholder".
L2  No overclaiming: "clearly", "obviously", "trivially", "it is
    well known that" outside quoted text.
L3  Status words must be used consistently: a claim cited as proved
    must exist in the registry with status in SETTLED.
L4  Numbers with 4+ significant digits must carry a source
    (experiment id or "exact") — mechanized as rule L7 in
    freecps.guard (guardrails v2); not re-implemented here.
L5  No fabricated references: citation keys must appear in the registry
    or bibliography when one is provided.  Author-year keys follow the
    ``[A-Za-z]{2,}[0-9]{2,4}`` grammar; mixed-case all-letter mnemonic
    keys (e.g. FreeStam) are recognized as a second convention.  Status
    tags such as ``[UNVERIFIED]`` and ``[ASSUMPTION]`` are not citations.
"""

from __future__ import annotations

import re
from typing import Any

from .research.claims import SETTLED, Claims

PLACEHOLDER = re.compile(
    r"TODO|XXX|TBD|\[\?\]|\?\?|to be determined|placeholder",
    re.IGNORECASE)
OVERCLAIM = re.compile(
    r"\b(clearly|obviously|trivially|it is well[- ]known that)\b",
    re.IGNORECASE)
CITE = re.compile(r"\[([A-Za-z]{2,}[0-9]{2,4})\]")
#: all-letter mnemonic citation tokens (second key convention)
CITE_MNEMONIC = re.compile(r"\[([A-Za-z]{3,})\]")
#: bracketed status tags that are not citations
_TEXT_TAGS = frozenset({"UNVERIFIED", "ASSUMPTION", "TODO", "TBD",
                        "XXX", "FIXME", "NOTE"})
#: double-quoted spans (single line) are quotations, not report claims
QUOTED = re.compile(r'"[^"\n]*"')
CLAIM_REF = re.compile(r"\b(proved|verified|machine-verified|settled)\b",
                       re.IGNORECASE)


def _mask_quoted(text: str) -> str:
    """Blank out double-quoted spans, preserving length and line breaks."""
    return QUOTED.sub(lambda m: " " * (m.end() - m.start()), text)


def _claim_id_in(ctx: str, cid: str) -> bool:
    """True when ``cid`` appears as a whole token in ``ctx``."""
    pat = r"(?<![A-Za-z0-9_])" + re.escape(cid) + r"(?![A-Za-z0-9_])"
    return re.search(pat, ctx) is not None

RULES: dict[str, tuple[str, re.Pattern[str]]] = {
    "L1": ("unresolved placeholder", PLACEHOLDER),
    "L2": ("overclaiming language", OVERCLAIM),
}


def lint_text(text: str, known_citations: set[str] | None = None,
              claims_registry: Claims | None = None
              ) -> list[dict[str, str | int]]:
    """Lint a report text; returns a list of findings."""
    findings = []
    for code, (desc, rx) in RULES.items():
        # L2's ban is explicitly "outside quoted text" (charter R3)
        hay = _mask_quoted(text) if code == "L2" else text
        for mt in rx.finditer(hay):
            line_no = text[:mt.start()].count("\n") + 1
            findings.append({"rule": code, "desc": desc,
                            "match": mt.group(0), "line": line_no})
    # L5: citations (author-year keys, then mnemonic keys)
    if known_citations is not None:
        for mt in CITE.finditer(text):
            key = mt.group(1)
            if key not in known_citations:
                findings.append({"rule": "L5",
                                 "desc": "unknown citation key",
                                 "match": key,
                                 "line": text[:mt.start()].count("\n") + 1})
        for mt in CITE_MNEMONIC.finditer(text):
            key = mt.group(1)
            # tags are not citations; all-upper words (acronyms) and
            # all-lowercase bracket words are not treated as keys
            if key in _TEXT_TAGS or key.isupper() or key.islower():
                continue
            # a markdown link target is not a citation
            nxt = text[mt.end():mt.end() + 1]
            if nxt in ("(", "["):
                continue
            if key not in known_citations:
                findings.append({"rule": "L5",
                                 "desc": "unknown citation key",
                                 "match": key,
                                 "line": text[:mt.start()].count("\n") + 1})
    # L3: 'proved' references need a settled claim of that name nearby
    if claims_registry is not None:
        for mt in CLAIM_REF.finditer(text):
            ctx = text[max(0, mt.start() - 200):mt.end() + 200]
            for c in claims_registry.claims:
                if _claim_id_in(ctx, c.id) \
                        and c.status not in SETTLED \
                        and mt.group(1).lower().startswith("prov"):
                    findings.append({
                        "rule": "L3",
                        "desc": f"claim {c.id} cited as proved but has "
                                f"status {c.status!r}",
                        "match": c.id, "line":
                            text[:mt.start()].count("\n") + 1})
                    break
    return findings


def lint_claims(claims_registry: Claims) -> list[dict[str, Any]]:
    """Charter checks on the registry itself."""
    findings = []
    for c in claims_registry.claims:
        if c.status == "proved" and not c.proof:
            findings.append({"rule": "C1", "desc":
                f"claim {c.id}: proved without proof reference",
                "match": c.id, "line": 0})
        if c.status in ("verified", "machine") and not c.evidence:
            findings.append({"rule": "C2", "desc":
                f"claim {c.id}: {c.status} without evidence ids",
                "match": c.id, "line": 0})
        if c.status == "conditional" and not c.caveat:
            findings.append({"rule": "C3", "desc":
                f"claim {c.id}: conditional without external caveat",
                "match": c.id, "line": 0})
    return findings


def report_findings(findings: list[dict[str, str | int]]) -> str:
    if not findings:
        return "PASS: no charter violations"
    lines = [f"FAIL: {len(findings)} finding(s)"]
    for f in findings:
        lines.append(f"  [{f['rule']}] {f['desc']}: "
                      f"{f['match']!r} (line {f['line']})")
    return "\n".join(lines)
