"""Quickstart demo: a ten-minute tour of the freecps workbench.

Run:  python scripts/quickstart.py
"""

import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import freecps
from freecps import __version__
from freecps import freepair as fpp
from freecps import freeprob as fp
from freecps.control import consensus_margins, dissipation_corridor, k_sensor_budget
from freecps.examples.consensus_loop import run_consensus_demo
from freecps.linter import lint_text, report_findings
from freecps.research import Catalog, Claims
from freecps.research.experiments import cascade_moments, gap_table
from freecps.simulate import boxplus_moments_mc

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def banner(title):
    print("\n" + "=" * 62)
    print(title)
    print("=" * 62)


def main():
    print(f"freecps {__version__} — free-probabilistic control workbench")

    # 1) one-variable theory: Phi* of a semicircle is EXACTLY 1/v
    banner("[1] one-variable Phi* (machine-exact anchor)")
    r = fp.semicircle_cumulants(0.5, 50)
    m = fp.moments_from_cumulants(r, 50)
    ph = fp.chebyshev_phi_star(m, 2 * np.sqrt(0.5), 24)
    phi = ph["partial"][-1]
    print(f"    Phi*(S(0.5)) = {phi:.15f}   (exact: 2)  "
          f"err = {abs(phi - 2):.1e}")

    # 2) the observation channel (Theorem B)
    banner("[2] observation channel Y = X + sqrt(w) S  (Theorem B)")
    out = fpp.verify_observation_theorem({2: 0.5}, 2 * np.sqrt(0.5),
                                         w=0.6, max_deg=4)
    print(f"    word-identity residuals: {out['resX']:.1e}, "
          f"{out['resY']:.1e}")
    print(f"    Phi*(X,Y): direct {out['phi_pair_direct']:.9f}  "
          f"= Phi*(X) + 2/w = {out['phi_pair_formula']:.9f}")

    # 3) decentralization gap
    banner("[3] decentralization gap Delta = 2/w - Phi*(X boxplus S_w)")
    for row in gap_table([0.5, 1.0, 2.0], D=24):
        print(f"    w={row['w']:4.1f}  Delta={row['delta']:8.4f}  "
              f"floor 1/w={row['floor']:.3f}  "
              f"{'OK' if row['bound_ok'] else 'VIOLATED'}")

    # 4) cascade margins (E8 anchor)
    banner("[4] 3-stage cascade (S-transform product)")
    cas = cascade_moments([("wishart", 0.5), ("two_block", 2.5),
                           ("two_block", 1.8)], D=20)
    print(f"    mean loop gain m1 = {cas['mean']:.4f}  (exact 2.45)")

    # 5) finite-N Monte-Carlo cross-validation (E10, two-route rule S3)
    banner("[5] Monte-Carlo cross-validation at finite N")
    mc = boxplus_moments_mc(a=1.0, w=0.2, N=384, trials=6, seed=0)
    for k in (2, 4, 6):
        print(f"    m{k}: theory {mc['theory'][k-1]:.6f}  "
              f"MC {mc['mc'][k-1]:.6f}  rel err {mc['rel_err'][k-1]:.1e}")
    print(f"    max rel err = {mc['max_rel_err']:.1e}  (target < 0.03)")

    # 6) control experiments
    banner("[6] control layer: corridor, consensus, S1 explorer")
    cor = dissipation_corridor(w_grid=[0.5, 2.0, 8.0])
    for row in cor["rows"]:
        print(f"    w={row['w']:4.1f}  Phi*={row['phi_flow']:7.4f}  "
              f"w*Delta={row['w_delta']:.4f}  "
              f"{'in corridor' if row['in_corridor'] else 'OUT'}")
    con = consensus_margins()
    print(f"    consensus: mean {con['mean']:.2f}, "
          f"var {con['variance']:.2f}, Cantelli P(>=3.0) <= "
          f"{con['cantelli_p_ge_threshold']:.3f}")
    ks = k_sensor_budget(k=2, w=1.0)
    row = ks["rows"][0]
    print(f"    S1 explorer [{ks['statuses']['tuple_formula']}]: "
          f"budget(2, w=1) = {row['budget']:.1f}")

    # 7) research state + guardrails
    banner("[7] research engine + guardrails")
    # the research state ships inside the package
    state = os.path.join(os.path.dirname(os.path.abspath(freecps.__file__)),
                         "research", "state")
    reg = Claims(path=os.path.join(state, "claims.json"))
    print(f"    claims: {reg.summary()}")
    cat = Catalog(path=os.path.join(state, "catalog.json"))
    print(f"    catalog v{cat.version}: "
          f"{len(cat.open_problems())} open problems")
    findings = lint_text("This is clearly an obvious TODO with [Fake99].",
                         known_citations={"Voi98"})
    print("    linter demo:", report_findings(findings).splitlines()[0])

    # 8) typed results: a dataclass that IS a dict
    banner("[8] typed results (a dataclass that is also a dict)")
    out = cascade_moments(D=20)
    print(f"    dict access   : {out['mean']:.6f}")
    print(f"    attribute     : {out.mean:.6f}")
    print(f"    json          : {json.dumps({'mean': out['mean']})}")
    print(f"    still a dict  : {isinstance(out, dict)}")

    # 9) machine-readable output
    banner("[9] machine-readable output (--json)")
    payload = json.loads(subprocess.run(
        [sys.executable, "-m", "freecps", "selftest", "--json"],
        capture_output=True, text=True, check=True).stdout)
    print(f"    freecps selftest --json -> ok={payload['ok']}, "
          f"{len(payload['anchors'])} anchors")

    # 10) the worked example: the K-agent consensus loop
    banner("[10] the K-agent consensus loop (freecps demo)")
    demo = run_consensus_demo(K=2, w=0.5, N=256, trials=6)
    print(f"    per-agent Theorem-B budget 2/w = "
          f"{demo['agents']['per_agent_budget']:.4f}  "
          f"[{demo['agents']['per_agent_budget_status']}]")
    print(f"    Delta(w) = {demo['gap']['single_agent_delta']:.4f} >= 1/w = "
          f"{demo['gap']['single_agent_delta_floor']:.4f}  "
          f"[{demo['gap']['status']}]")
    print(f"    pooling identity, cumulant route error = "
          f"{demo['pooled']['cumulant_max_abs_error']:.1e}  "
          f"[{demo['pooled']['status']}]")
    print(f"    k-tuple budget = "
          f"{demo['agents']['conjectured_tuple_budget']:.4f}  "
          f"[{demo['agents']['conjectured_tuple_status']}]")
    print(f"    exact identities agree: "
          f"{demo['cross_validation']['exact_identities_agree']}")
    print(f"    finite-N route within the E10 tolerance: "
          f"{demo['cross_validation']['finite_n_routes_agree']} "
          f"(max rel dev "
          f"{demo['cross_validation']['max_relative_deviation']:.1e})")

    print("\nThe machine-exact anchors agree with the delivered iteration "
          "reports.")
    print("Next: freecps check | freecps demo --example consensus | "
          "freecps plot | freecps iterate")


if __name__ == "__main__":
    main()
