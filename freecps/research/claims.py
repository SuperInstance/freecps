"""Claims registry: verified-status tracking for research claims.

Every claim in the program carries a status from the charter:

    proved     -- complete proof written out
    verified   -- confirmed by two independent computational routes
    machine    -- exact arithmetic check (residual at machine precision)
    conditional-- proved modulo an external literature theorem
    conjectured-- falsifiable, experimentally supported
    open       -- posed, not resolved

The registry serializes to JSON and enforces status transitions: a
claim cannot jump from `conjectured` to `proved` without either a
proof reference or a verification record.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import date

STATUSES = ("proved", "verified", "machine", "conditional",
            "conjectured", "open")

#: statuses that count as "settled" for iteration reports
SETTLED = ("proved", "verified", "machine")


@dataclass
class Claim:
    id: str
    statement: str
    status: str
    proof: str = ""            # reference ("Thm B, sec 3.2") if proved
    evidence: list = field(default_factory=list)  # experiment ids
    caveat: str = ""           # for `conditional`: the external theorem
    added: str = field(default_factory=lambda: date.today().isoformat())

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(
                f"status must be one of {STATUSES}, got {self.status!r}")

    def to_dict(self):
        return asdict(self)


class Claims:
    """A collection of claims with JSON persistence."""

    def __init__(self, path: str | None = None):
        self.path = path
        self.claims: list[Claim] = []
        if path and os.path.exists(path):
            self.load()

    # -- basic registry ops ------------------------------------------
    def add(self, id, statement, status, proof="", evidence=None,
            caveat="") -> Claim:
        if any(c.id == id for c in self.claims):
            raise KeyError(f"claim id {id!r} already registered")
        c = Claim(id=id, statement=statement, status=status, proof=proof,
                  evidence=list(evidence or []), caveat=caveat)
        self.claims.append(c)
        return c

    def get(self, id) -> Claim:
        for c in self.claims:
            if c.id == id:
                return c
        raise KeyError(id)

    def settle(self, id, new_status, proof="", evidence=None, caveat=""):
        """Promote a claim; guards illegal jumps."""
        c = self.get(id)
        if new_status not in STATUSES:
            raise ValueError(f"bad status {new_status!r}")
        if c.status in SETTLED and new_status not in SETTLED:
            raise ValueError(
                f"cannot demote settled claim {id!r} to {new_status!r}")
        if new_status == "proved" and not proof:
            raise ValueError("proved claims need a proof reference")
        if new_status in ("verified", "machine") and not evidence:
            raise ValueError(
                f"{new_status} claims need experiment evidence ids")
        c.status = new_status
        if proof:
            c.proof = proof
        if evidence:
            c.evidence = list(evidence)
        if caveat:
            c.caveat = caveat
        return c

    # -- reporting ----------------------------------------------------
    def by_status(self, status) -> list[Claim]:
        return [c for c in self.claims if c.status == status]

    def summary(self) -> dict:
        out = {s: 0 for s in STATUSES}
        for c in self.claims:
            out[c.status] += 1
        out["total"] = len(self.claims)
        return out

    # -- persistence --------------------------------------------------
    def save(self, path: str | None = None):
        path = path or self.path
        if path is None:
            raise ValueError(
                "no path to save the claims registry to: pass a path "
                "or construct the registry with one")
        with open(path, "w") as f:
            json.dump([c.to_dict() for c in self.claims], f, indent=2)

    def load(self, path: str | None = None):
        path = path or self.path
        with open(path) as f:
            data = json.load(f)
        self.claims = [Claim(**d) for d in data]
