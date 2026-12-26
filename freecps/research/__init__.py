"""freecps.research: research-state engine.

Operationalizes the program's methodology: a claims registry with
verification status, an open-problem catalog (living matrix), and a
seven-segment iteration report generator.
"""

from .catalog import Catalog, Problem
from .claims import Claim, Claims
from .experiments import (
           EXPERIMENTS,
           cascade_moments,
           gap_table,
           phi_star_of_law,
           verify_observation_theorem,
)
from .iterate import Iteration, run_iteration

__all__ = [
           "EXPERIMENTS",
           "Catalog",
           "Claim",
           "Claims",
           "Iteration",
           "Problem",
           "cascade_moments",
           "gap_table",
           "phi_star_of_law",
           "run_iteration",
           "verify_observation_theorem",
]
