"""Open-problem catalog (the living matrix).

Problems carry: concept, algebraic object, information measure,
control analog, the open question, and a status code (P/V/C/O plus
combinations).  The catalog is versioned; every iteration bumps the
version and records which rows changed.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import date


@dataclass
class Problem:
    id: str                      # e.g. "S1", "R4"
    concept: str
    algebraic_object: str
    information_measure: str
    control_analog: str
    question: str
    status: str                  # combination of P/V/C/O
    history: list = field(default_factory=list)  # [(date, note)]

    def __post_init__(self):
        for tok in self.status.split("/"):
            if tok not in ("P", "V", "C", "O"):
                raise ValueError(
                    f"status tokens must be P/V/C/O, got {self.status!r}")

    def to_dict(self):
        return asdict(self)

    def resolve(self, new_status: str, note: str = ""):
        """Record a status change with today's date."""
        for tok in new_status.split("/"):
            if tok not in ("P", "V", "C", "O"):
                raise ValueError(f"bad status {new_status!r}")
        self.history.append((date.today().isoformat(),
                              f"{self.status} -> {new_status}"
                              + (f": {note}" if note else "")))
        self.status = new_status


class Catalog:
    """Versioned collection of open problems."""

    def __init__(self, version: int = 1, path: str | None = None):
        self.version = version
        self.path = path
        self.problems: list[Problem] = []
        if path and os.path.exists(path):
            self.load()

    def add(self, *args, **kwargs) -> Problem:
        p = Problem(*args, **kwargs)
        if any(q.id == p.id for q in self.problems):
            raise KeyError(f"duplicate problem id {p.id!r}")
        self.problems.append(p)
        return p

    def get(self, id) -> Problem:
        for p in self.problems:
            if p.id == id:
                return p
        raise KeyError(id)

    def bump(self, note: str = "") -> int:
        """Open a new version, recording the change."""
        self.version += 1
        self.changelog.append((date.today().isoformat(),
                                f"v{self.version}: {note}"))
        return self.version

    @property
    def changelog(self):
        if not hasattr(self, "_changelog"):
            self._changelog = []
        return self._changelog

    # -- reporting ----------------------------------------------------
    def open_problems(self) -> list[Problem]:
        return [p for p in self.problems if "O" in p.status]

    def settled(self) -> list[Problem]:
        return [p for p in self.problems if "O" not in p.status]

    def matrix_markdown(self) -> str:
        """Render the living matrix as a Markdown table."""
        rows = ["| # | Concept | Status | Question |",
                "|---|---------|--------|----------|"]
        for p in self.problems:
            rows.append(
                f"| {p.id} | {p.concept} | **{p.status}** "
                f"| {p.question} |")
        return "\n".join(rows)

    # -- persistence --------------------------------------------------
    def save(self, path: str | None = None):
        path = path or self.path
        if path is None:
            raise ValueError(
                "no path to save the catalog to: pass a path or "
                "construct the catalog with one")
        with open(path, "w") as f:
            json.dump({"version": self.version,
                       "changelog": self.changelog,
                       "problems": [p.to_dict() for p in self.problems]},
                      f, indent=2)

    def load(self, path: str | None = None):
        path = path or self.path
        with open(path) as f:
            data = json.load(f)
        self.version = data["version"]
        self._changelog = data.get("changelog", [])
        self.problems = [Problem(**d) for d in data["problems"]]
