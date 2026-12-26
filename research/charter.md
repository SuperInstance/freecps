# Research Charter (v1.2)

The freecps workbench enforces the program's honesty rules. The
mechanical subset is implemented in `freecps/linter.py`; the rest is
review discipline.

## Rigor rules

**R1 — Status labels.** Every claim carries one of:
`proved`, `verified` (two independent computational routes),
`machine` (exact-arithmetic check), `conditional` (proved modulo an
external theorem, which must be named), `conjectured` (falsifiable,
experimentally supported), `open`. Claims never jump from
`conjectured` to `proved` without a written proof or a verification
record; settled claims are never silently demoted.

**R2 — No placeholders.** Reports must not contain unresolved
`TODO`/`XXX`/`TBD` markers at delivery. If a value is genuinely
unknown, it is labeled `[UNVERIFIED]` or `[ASSUMPTION]` in place.

**R3 — No overclaiming.** "Clearly", "obviously", "trivially", "it is
well known that" are banned outside quotations. Say what was actually
checked.

**R4 — Numbers carry sources.** Any figure quoted to 4+ significant
digits must carry its experiment id, the word `exact`, an `anchor`
marker, or an `[UNVERIFIED]` tag, within 40 characters.
(Mechanized as linter rule L7 in guard v2: `freecps check`, which also
covers every number with three or more decimal places.)

**R5 — Citations must resolve.** Reference keys must match the
bibliography; unverifiable references are marked `[UNVERIFIED]` in the
bibliography entry itself.

**R6 — Dead ends are recorded.** Failed approaches and diagnosed
bugs (with their diagnostics) are logged in the iteration appendix,
not deleted.

**R7 — Termination by either route.** An iteration closes when a
claim is proved OR when a verified special case recovers a known
classical result.

## Selection rules

**S1 — Highest leverage.** Pick the open question with the best
ratio of (conceptual value for the control program) to (feasibility
with current machinery).

**S2 — One iteration, one target.** An iteration targets one problem;
spin-offs become standing problems.

**S3 — Two routes.** Every analytic claim is tested against two
independent computational routes (different algorithms, or theory +
simulation).

**S4 — Flag anomalies.** Numerical anomalies (e.g., unexpected edge
exponents) are recorded as open problems, never smoothed away.

## Linter usage

```bash
freecps check                          # aggregate CI gate (anchors,
                                       #   imports, bibliography, claims,
                                       #   reports)
freecps check --file report.md --bib freecps/research/state/bibliography.json
freecps lint --file report.md --citations Voi98,Bia97,NiSp06
freecps lint --claims freecps/research/state/claims.json
```

Rules L1 (placeholder), L2 (overclaim), L3
(proved-without-registration), L5 (unknown citation), L6 (unverified
citation without an `[UNVERIFIED]` tag), L7 (number to 4+ decimals
without a source tag) and B1–B3 (bibliography consistency), C1–C3
(registry consistency) are mechanical; R6, S1–S4 are review
discipline. The bibliography (`freecps/research/state/bibliography.json`) carries
the program's one external conditional dependency as an explicitly
`[UNVERIFIED]` entry (`FreeStam`), matching the conditional status of
claims A6/B4.
