"""freecps: a research workbench for free-probabilistic control.

Numerics (free probability on loop algebras), research-state engine
(claims registry, open-problem catalog, iteration reports), and
guardrails (charter linter) for the program

    Dynamical Algebra x Free Fisher Information x Cyber-Physical
    Control Loops.

Subpackages
----------
freecps.freeprob   -- one-variable free probability numerics
freecps.freepair   -- word-basis machinery for free pairs (channels)
freecps.simulate   -- finite-N Monte-Carlo cross-validation layer
freecps.control    -- control-theory experiments layer
freecps.plotting   -- flagship figures (matplotlib)
freecps.research   -- research state: claims, catalog, iterations
freecps.results    -- typed result records (a dataclass that is a dict)
freecps.examples   -- worked examples (the K-agent consensus loop)
freecps.linter     -- charter guardrails for reports and code
freecps.guard      -- guardrails v2: bibliography, CI gate
freecps.cli        -- command-line interface
"""

__version__ = "1.2.0"

__all__ = [
           "cli",
           "control",
           "examples",
           "freepair",
           "freeprob",
           "linter",
           "research",
           "results",
           "simulate",
]
