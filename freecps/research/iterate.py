"""The iteration engine: seven-segment research iterations.

An Iteration bundles: a target problem, the experiments run against
it, the claims it settles or demotes, and produces the program's
seven-segment report structure:

    1. Executive Summary
    2. Formal Setup
    3. Main Results
    4. Sanity Checks and Counterexample Search
    5. Connections to Practice
    6. Open Problem Catalog (living matrix)
    7. Next Iteration Plan

``run_iteration`` executes the full loop: select target -> run
experiments -> render the report (claim updates are registered by the
researcher through the claims registry, not auto-promoted here).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import date

from .catalog import Catalog
from .experiments import EXPERIMENTS

SECTIONS = [
    "Executive Summary",
    "Formal Setup",
    "Main Results",
    "Sanity Checks and Counterexample Search",
    "Connections to Practice",
    "Open Problem Catalog",
    "Next Iteration Plan",
]


def extend_registry() -> dict:
    """Lazily register the simulate/control experiments into EXPERIMENTS.

    Done at call time, not import time: freecps.control imports this
    package's experiments module, so a module-level import would be
    circular.  Idempotent (setdefault), so calling it repeatedly is safe.
    """
    from .. import control, simulate
    for name in ("boxplus_moments_mc", "mp_moments_mc"):
        EXPERIMENTS.setdefault(name, getattr(simulate, name))
    # The convergence sweep is registered with a SHORT ladder: the
    # iteration engine runs every experiment by default, and the full
    # ladder (up to N = 1024) belongs to the CLI command.  The sweep
    # returns a dataclass, so it is converted to a plain dict for the
    # report renderer.
    EXPERIMENTS.setdefault(
        "convergence_sweep",
        lambda: simulate.convergence_sweep(Ns=(64, 128, 256),
                                            trials=4).to_dict())
    for name in ("dissipation_corridor", "consensus_margins",
                 "k_sensor_budget"):
        EXPERIMENTS.setdefault(name, getattr(control, name))
    return EXPERIMENTS


@dataclass
class Iteration:
    number: int
    target: str                     # catalog problem id ("S1", "R4", ...)
    experiments: list = field(default_factory=list)   # names run
    results: dict = field(default_factory=dict)       # name -> output
    notes: dict = field(default_factory=dict)         # section -> text
    claims_settled: list = field(default_factory=list)
    claims_demoted: list = field(default_factory=list)
    date: str = field(default_factory=lambda: date.today().isoformat())

    def run(self, experiment_names: list[str] | None = None) -> Iteration:
        """Run experiments and record their results.

        experiment_names: subset of EXPERIMENTS keys; default: all
        (the simulate/control experiments are registered lazily by
        ``extend_registry``).  Claim updates are made by the researcher
        through the Claims registry; record them on this iteration's
        ``claims_settled`` / ``claims_demoted`` fields for the report.
        """
        extend_registry()
        todo = experiment_names or list(EXPERIMENTS)
        for name in todo:
            fn = EXPERIMENTS[name]
            print(f"[iteration {self.number}] running {name} ...")
            self.results[name] = fn()
            self.experiments.append(name)
        return self

    # ------------------------------------------------------------------
    def render_markdown(self, catalog: Catalog | None = None) -> str:
        """Render the seven-segment report as Markdown."""
        L = []
        L.append(f"# Iteration {self.number}: target {self.target}")
        L.append(f"*{self.date}* — freecps workbench run\n")

        # 1. Executive Summary
        L.append(f"## 1. {SECTIONS[0]}\n")
        if "summary" in self.notes:
            L.append(self.notes["summary"] + "\n")
        else:
            L.append(f"Target: problem **{self.target}**. "
                     f"Experiments run: {', '.join(self.experiments)}. "
                     f"Claims settled: "
                     f"{len(self.claims_settled)}; demoted: "
                     f"{len(self.claims_demoted)}.\n")

        # 2. Setup
        L.append(f"## 2. {SECTIONS[1]}\n")
        L.append(self.notes.get("setup", "*One-variable free "
                     "probability: cumulants, Phi* by Chebyshev-"
                     "Gram-Schmidt; pairs by word-basis recursion.*\n"))

        # 3. Main Results
        L.append(f"## 3. {SECTIONS[2]}\n")
        if "results" in self.notes:
            L.append(self.notes["results"] + "\n")
        for name in self.experiments:
            L.append(f"### {name}\n")
            L.append("```json\n"
                     + json.dumps(self.results[name], indent=1,
                                  default=str)[:1500] + "\n```\n")

        # 4. Sanity checks
        L.append(f"## 4. {SECTIONS[3]}\n")
        L.append(self.notes.get("sanity",
                     "Residuals and diagnostics are reported with each "
                     "experiment above; degenerate-limit checks at the "
                     "boundaries of all parameters.\n"))

        # 5. Practice
        L.append(f"## 5. {SECTIONS[4]}\n")
        L.append(self.notes.get("practice", "*To be connected.*\n"))

        # 6. Catalog
        L.append(f"## 6. {SECTIONS[5]}\n")
        if catalog is not None:
            L.append(catalog.matrix_markdown() + "\n")
        else:
            L.append(self.notes.get("catalog", "*Not attached.*\n"))

        # 7. Next plan
        L.append(f"## 7. {SECTIONS[6]}\n")
        L.append(self.notes.get("next", "*To be planned.*\n"))
        return "\n".join(L)

    def save(self, outdir: str, catalog: Catalog | None = None):
        os.makedirs(outdir, exist_ok=True)
        md = self.render_markdown(catalog)
        with open(os.path.join(outdir,
                    f"iteration_{self.number}.md"), "w") as f:
            f.write(md)
        with open(os.path.join(outdir,
                    f"iteration_{self.number}.json"), "w") as f:
            json.dump({"number": self.number, "target": self.target,
                       "experiments": self.experiments,
                       "results": self.results,
                       "claims_settled": self.claims_settled,
                       "claims_demoted": self.claims_demoted,
                       "date": self.date}, f, indent=2, default=str)
        return os.path.join(outdir, f"iteration_{self.number}.md")


def run_iteration(number: int, target: str,
                  experiment_names: list[str] | None = None,
                  catalog: Catalog | None = None,
                  outdir: str = "research/iterations") -> Iteration:
    """Convenience: run a full iteration and persist its report."""
    it = Iteration(number=number, target=target)
    it.run(experiment_names)
    if catalog is not None:
        it.notes["catalog"] = "*see matrix below*"
    path = it.save(outdir, catalog)
    print(f"[iteration {number}] report -> {path}")
    return it
