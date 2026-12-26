"""freecps.examples -- worked examples of the workbench.

Each module here is a self-contained, runnable example that exercises
several layers of the workbench at once and reports its own numbers
with their claim status.  The examples are importable
(``from freecps.examples.consensus_loop import run_consensus_demo``)
and runnable as scripts (``python -m freecps.examples.consensus_loop``);
the CLI reaches them through ``freecps demo --example <name>``.
"""

__all__ = ["consensus_loop"]
