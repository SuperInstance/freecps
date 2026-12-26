"""freecps CLI: command-line interface to the workbench.

Commands
--------
  phi       -- Phi* of a named law
  gap       -- decentralization gap table (Theorem B / Corollary D)
  theoremb  -- word-basis verification of the observation theorem
  cascade   -- free cascade moment prediction (k stages)
  simulate  -- Monte-Carlo cross-validation of boxplus/MP predictions
  corridor  -- dissipation corridor for the observation-channel flow
  consensus -- random-gain consensus margins (Cantelli bound)
  ksensors  -- k-sensor coordination budget (S1 CONJECTURE explorer)
  iterate   -- run a full research iteration and write the report
  plot      -- render the flagship figures (PNG)
  demo      -- run a worked example (the K-agent consensus loop)
  check     -- aggregate guardrail check (CI gate)
  lint      -- charter-lint a markdown/LaTeX report or a claims JSON
  selftest  -- anchor checks on the core numerics
  claims    -- show / add claims in a registry JSON
  catalog   -- show the open-problem catalog

Run ``python -m freecps <cmd> --help`` for options.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

from . import __version__
from . import freepair as fpp
from . import freeprob as fp
from .linter import lint_claims, lint_text, report_findings
from .research import Catalog, Claims, run_iteration


def _require_finite(name, value):
    try:
        ok = math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        ok = False
    if not ok:
        raise ValueError(f"{name} must be finite, got {value!r}")


def _require_positive(name, value):
    try:
        v = float(value)
        ok = math.isfinite(v) and v > 0
    except (TypeError, ValueError, OverflowError):
        ok = False
    if not ok:
        raise ValueError(f"{name} must be finite and positive, "
                         f"got {value!r}")


def _parse_stages(specs):
    stages = []
    for spec in specs:
        if ":" not in spec:
            raise ValueError(f"stage {spec!r} must be of the form "
                             f"'kind:param'")
        kind, _, raw = spec.partition(":")
        if kind not in ("wishart", "two_block"):
            raise ValueError(f"unknown stage kind {kind!r}; expected "
                             f"'wishart' or 'two_block'")
        try:
            p = float(raw)
        except ValueError:
            raise ValueError(f"stage parameter in {spec!r} must be a "
                             f"number") from None
        _require_positive("stage parameter", p)
        stages.append((kind, p))
    return stages


def cmd_phi(args):
    from .research.experiments import phi_star_of_law
    _require_positive("v", args.v)
    _require_positive("D", args.D)
    out = phi_star_of_law(args.law, args.v, args.D)
    print(json.dumps(out, indent=2, default=str))
    if "exact" in out:
        ok = out["error"] < 1e-3
        print(f"\nexact = {out['exact']}  |  error = {out['error']:.2e}"
              f"  -> {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1
    return 0


def cmd_gap(args):
    from .research.experiments import gap_table
    _require_positive("D", args.D)
    for w in args.w or []:
        _require_positive("w", w)
    rows = gap_table([float(x) for x in (args.w or [])] or None, args.D)
    ok = all(r["bound_ok"] for r in rows)
    if args.json:
        print(json.dumps({"command": "gap",
                          "rows": [dict(r) for r in rows],
                          "ok": bool(ok),
                          "bound": "Delta >= 1/w"},
                         indent=2, default=str))
        return 0 if ok else 1
    print(f"{'w':>6} {'Phi*(flow)':>12} {'Delta':>10} {'1/w':>8} "
          f"{'w*Delta':>8} bound")
    for r in rows:
        print(f"{r['w']:6.2f} {r['phi_flow']:12.4f} {r['delta']:10.4f} "
              f"{r['floor']:8.3f} {r['w_delta']:8.3f} "
              f"{'ok' if r['bound_ok'] else 'VIOLATED'}")
    ok = all(r["bound_ok"] for r in rows)
    print("\nDelta >= 1/w:", "PASS on grid" if ok else "FAIL")
    return 0 if ok else 1


def cmd_theoremb(args):
    from .research.experiments import verify_observation_theorem
    _require_positive("w", args.w)
    _require_positive("maxdeg", args.maxdeg)
    _require_positive("D", args.D)
    _require_positive("hdeg", args.hdeg)
    out = verify_observation_theorem(args.w, args.maxdeg, args.D,
                                     args.hdeg)
    res = max(out["resX"], out["resY"])
    ok = res < 1e-8
    if args.json:
        payload = dict(out)
        payload["command"] = "theoremb"
        payload["max_residual"] = float(res)
        payload["ok"] = bool(ok)
        print(json.dumps(payload, indent=2, default=str))
        return 0 if ok else 1
    for k, v in out.items():
        print(f"{k}: {v}")
    print(f"\nmax identity residual = {res:.2e} -> "
          f"{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def cmd_cascade(args):
    from .research.experiments import cascade_moments
    _require_positive("D", args.D)
    stages = _parse_stages(args.stages)
    out = cascade_moments(stages, args.D)
    print(f"stages: {out['stages']}")
    print(f"mean (m1) = {out['mean']:.4f}")
    print("moments:", [round(x, 4) for x in out["moments"][:9]])
    return 0


def cmd_iterate(args):
    _require_positive("number", args.number)
    if not str(args.target).strip():
        raise ValueError("target must be non-empty")
    run_iteration(args.number, args.target,
                  experiment_names=args.experiments or None,
                  outdir=args.outdir)
    return 0


def cmd_simulate(args):
    from .simulate import boxplus_moments_mc, mp_moments_mc
    _require_positive("N", args.N)
    _require_positive("trials", args.trials)
    _require_positive("kmax", args.kmax)
    if args.law == "marchenko_pastur":
        _require_positive("lam", args.lam)
        out = mp_moments_mc(args.lam, args.N, args.trials, args.seed,
                            args.kmax)
        name = f"MP(lam={args.lam})"
    else:
        _require_positive("w", args.w)
        _require_finite("a", args.a)
        if args.a == 0:
            raise ValueError("a must be nonzero")
        out = boxplus_moments_mc(args.a, args.w, args.N, args.trials,
                                 args.seed, args.kmax)
        name = f"two_point({args.a}) boxplus S({args.w})"
    ok = out["max_rel_err"] < 0.03
    if args.json:
        payload = dict(out)
        payload["command"] = "simulate"
        payload["ok"] = bool(ok)
        print(json.dumps(payload, indent=2, default=str))
        return 0 if ok else 1
    print(f"{name}  |  N={args.N}, trials={args.trials}, "
          f"seed={args.seed}")
    print(f"{'k':>2} {'theory':>14} {'monte carlo':>14} {'rel err':>10}")
    for k, (t, x, e) in enumerate(zip(out["theory"], out["mc"],
                                      out["rel_err"], strict=True), start=1):
        print(f"{k:2d} {t:14.6f} {x:14.6f} {e:10.6f}")
    print(f"\nmax rel err = {out['max_rel_err']:.6f}  (target < 0.03)"
          f"  -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def cmd_converge(args):
    """The convergence sweep of the Monte-Carlo route.

    Measures how the finite-N error of the boxplus experiment decays
    with N: the runtime per trial and the least-squares slope of
    log(max relative error) against log(N).  The expected N^(-1/2)
    rate is a heuristic target, not a proved result, and the report
    says so.
    """
    from .simulate import convergence_sweep
    _require_positive("a", args.a)
    _require_positive("w", args.w)
    _require_positive("trials", args.trials)
    _require_positive("kmax", args.kmax)
    for n in args.Ns:
        _require_positive("N", n)
    report = convergence_sweep(a=args.a, w=args.w, Ns=tuple(args.Ns),
                               trials=args.trials, seed=args.seed,
                               kmax=args.kmax)
    payload = report.to_dict()
    if args.json:
        payload["command"] = "converge"
        print(json.dumps(payload, indent=2, default=str))
        return 0
    print(f"{payload['law']}: a = {payload['a']:g}, w = {payload['w']:g}, "
          f"trials = {payload['trials']:g}, seed = {payload['seed']:g}")
    print(f"{'N':>7} {'max rel err':>14} {'s/trial':>10}")
    for p in payload["points"]:
        print(f"{p['N']:7d} {p['max_rel_err']:14.6e} "
              f"{p['seconds_per_trial']:10.4f}")
    print(f"\nfitted slope = {payload['slope']:.4f} "
          f"(R^2 = {payload['r_squared']:.4f}); the heuristic target is "
          f"{payload['expected_slope']:g}")
    print(payload["note"])
    return 0


def cmd_corridor(args):
    from .control import dissipation_corridor
    _require_positive("v0", args.v0)
    _require_positive("D", args.D)
    for w in args.w or []:
        _require_positive("w", w)
    out = dissipation_corridor(args.v0, args.w or None, args.D)
    print(f"base law: two-point +/-sqrt({out['v0']})   "
          f"[{out['statuses']['corridor']}]")
    print(f"{'w':>6} {'Phi*(flow)':>12} {'CR floor':>10} {'Blachman':>10} "
          f"{'w*Delta':>9} {'in corr':>8}")
    for r in out["rows"]:
        print(f"{r['w']:6.2f} {r['phi_flow']:12.6f} {r['cr_floor']:10.6f} "
              f"{r['blachman_ceiling']:10.6f} {r['w_delta']:9.4f} "
              f"{'ok' if r['in_corridor'] else 'OUT':>8}")
    ok = all(r["in_corridor"] for r in out["rows"])
    print(f"\nw*Delta -> {out['w_delta_limit']:.4f} at the grid edge "
          f"(limit 1 as w grows)")
    print("corridor:", "PASS on grid" if ok else "FAIL")
    return 0 if ok else 1


def cmd_consensus(args):
    from .control import consensus_margins
    _require_finite("threshold", args.threshold)
    stages = _parse_stages(args.stages)
    out = consensus_margins(stages, args.threshold, args.D)
    print(f"stages: {out['stages']}")
    print(f"loop gain: mean = {out['mean']:.4f}, "
          f"variance = {out['variance']:.4f}  "
          f"[{out['statuses']['moment_prediction']}]")
    print(f"Cantelli P(gain >= {out['threshold']:.2f}) <= "
          f"{out['cantelli_p_ge_threshold']:.4f}  "
          f"[{out['statuses']['cantelli']}]")
    return 0


def cmd_ksensors(args):
    from .control import k_sensor_budget
    _require_positive("k", args.k)
    _require_positive("D", args.D)
    if args.w is not None:
        _require_positive("w", args.w)
    for w in args.wgrid or []:
        _require_positive("w", w)
    out = k_sensor_budget(args.k, args.w, args.wgrid or None, args.D)
    if args.json:
        payload = dict(out)
        payload["command"] = "ksensors"
        payload["rows"] = [dict(r) for r in out["rows"]]
        payload["ok"] = True
        print(json.dumps(payload, indent=2, default=str))
        return 0
    print("=" * 64)
    print(f"CONJECTURE EXPLORER -- catalog problem {out['target']}")
    print("=" * 64)
    print(out["note"] + "\n")
    print(f"{'w':>6} {'Phi*(X)':>10} {'conj. tuple':>12} {'budget':>8} "
          f"{'floor':>8}")
    for r in out["rows"]:
        print(f"{r['w']:6.2f} {r['phi_star_X']:10.4f} "
              f"{r['conjectured_phi_tuple']:12.4f} {r['budget']:8.4f} "
              f"{r['candidate_floor']:8.4f}")
    print(f"\nstatus: {out['statuses']['tuple_formula']}")
    print(f"        {out['statuses']['theorem_B_k1']}")
    return 0


def cmd_plot(args):
    from . import plotting as pl
    _require_positive("D", args.D)
    _require_positive("v0", args.v0)
    _require_positive("w", args.w)
    _require_positive("N", args.N)
    _require_positive("trials", args.trials)
    _require_positive("kmax", args.kmax)
    _require_finite("a", args.a)
    if args.a == 0:
        raise ValueError("a must be nonzero")
    outdir = args.out
    os.makedirs(outdir, exist_ok=True)
    todo = ([args.figure] if args.figure != "all"
             else ["phi", "gap", "corridor", "sim"])
    results = {}
    if "phi" in todo:
        results["phi"] = pl.plot_phi_convergence(
            os.path.join(outdir, "phi_convergence.png"), D=args.D)
    if "gap" in todo:
        results["gap"] = pl.plot_gap_curve(
            os.path.join(outdir, "gap_curve.png"), D=args.D)
    if "corridor" in todo:
        results["corridor"] = pl.plot_dissipation_corridor(
            os.path.join(outdir, "dissipation_corridor.png"),
            v0=args.v0, D=args.D)
    if "sim" in todo:
        results["sim"] = pl.plot_theory_vs_simulation(
            os.path.join(outdir, "theory_vs_simulation.png"),
            a=args.a, w=args.w, N=args.N, trials=args.trials,
            seed=args.seed, kmax=args.kmax)
    if "consensus" in todo:
        # The figure draws the budget ladder and the measured corridor;
        # it does not need the finite-N Monte-Carlo route, and that
        # route is the expensive one (its cost is dominated by the
        # BLAS thread count).  It is skipped here on purpose.
        from .examples.consensus_loop import run_consensus_demo
        results["consensus"] = pl.plot_consensus_loop(
            os.path.join(outdir, "consensus_loop.png"),
            run_consensus_demo(w=args.w, v0=args.v0, K=args.K,
                               D=args.D, monte_carlo=False))
    for name, res in results.items():
        print(f"{name:9s} -> {res['path']}")
        for k, v in res.items():
            if k != "path":
                print(f"{'':11s}{k} = {v}")
    return 0


def cmd_check(args):
    from .guard import aggregate_check, check_bibliography, lint_text_v2, load_bibliography
    from .linter import report_findings
    findings = []
    bib = load_bibliography(args.bib) if args.bib else None
    if bib is not None:
        findings += check_bibliography(bib)
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            text = f.read()
        reg_path = _default_registry("claims.json")
        reg = Claims(path=reg_path) if os.path.exists(reg_path) else None
        findings += lint_text_v2(text, bibliography=bib,
                                 claims_registry=reg)
    if findings or args.file or args.bib:
        if not args.json:
            print(report_findings(findings))
        if findings:
            if args.json:
                print(json.dumps({"command": "check", "ok": False,
                                  "findings": findings}, indent=2,
                                 default=str))
            return 1
    agg = aggregate_check()
    if args.json:
        payload = dict(agg)
        payload["command"] = "check"
        payload["findings"] = findings
        print(json.dumps(payload, indent=2, default=str))
        return 0 if agg["ok"] else 1
    for c in agg["checks"]:
        print(f"[{'PASS' if c['ok'] else 'FAIL'}] {c['name']}: "
              f"{c['detail']}")
    print("\nCHECK:", "PASS" if agg["ok"] else "FAIL")
    return 0 if agg["ok"] else 1


def cmd_lint(args):
    findings = []
    if not args.file and not args.claims:
        print("error: nothing to lint -- pass --file and/or --claims")
        return 2
    reg = None
    if args.claims:
        if not os.path.exists(args.claims):
            raise FileNotFoundError(
                f"claims registry not found: {args.claims}")
        reg = Claims(path=args.claims)
        findings += lint_claims(reg)
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            text = f.read()
        known = None
        if args.citations:
            known = {k.strip() for k in args.citations.split(",")
                     if k.strip()}
        findings += lint_text(text, known, claims_registry=reg)
    print(report_findings(findings))
    return 1 if findings else 0


def cmd_selftest(args):
    """The three machine-exact anchors (also available as JSON)."""
    ok = True
    anchors = []
    # anchor 1: Phi*(semicircle(v)) = 1/v exactly at every order
    r = fp.semicircle_cumulants(0.5, 50)
    m = fp.moments_from_cumulants(r, 50)
    ph = fp.chebyshev_phi_star(m, 2 * 0.5 ** 0.5, 24)
    e1 = abs(ph["partial"][-1] - 2.0)
    anchors.append({"name": "Phi*(S(0.5)) = 2 exactly",
                    "value": float(ph["partial"][-1]), "expected": 2.0,
                    "error": float(e1), "tolerance": 1e-9,
                    "ok": bool(e1 < 1e-9)})
    ok &= e1 < 1e-9
    # anchor 2: word machinery free Wick
    rX = {2: 0.5}
    t = fpp.tau_word(tuple("xsxs"), rX)
    anchors.append({"name": "tau(xsxs) = 0 (free Wick)",
                    "value": float(t), "expected": 0.0,
                    "error": float(abs(t)), "tolerance": 1e-12,
                    "ok": bool(abs(t) < 1e-12)})
    ok &= abs(t) < 1e-12
    # anchor 3: S-transform of mean-1 MP: S(z) = 1/(1+lam*z)
    lam = 0.5
    r = np.zeros(30)
    for n in range(1, 30):
        r[n] = lam ** (n - 1)
    m = fp.moments_from_cumulants(r, 30)
    S = fp.S_from_moments(m, 28)
    e3 = abs(S[0] - 1.0) + abs(S[1] - (-lam))
    anchors.append({"name": "S_MP(0) = 1 and S_MP'(0) = -lambda",
                    "value": [float(S[0]), float(S[1])],
                    "expected": [1.0, -lam],
                    "error": float(e3), "tolerance": 1e-9,
                    "ok": bool(e3 < 1e-9)})
    ok &= e3 < 1e-9
    if getattr(args, "json", False):
        print(json.dumps({"command": "selftest", "ok": bool(ok),
                          "anchors": anchors}, indent=2, default=str))
        return 0 if ok else 1
    print(f"anchor 1  Phi*(S(0.5)) = {ph['partial'][-1]:.12f} "
          f"(expect 2)        err {e1:.1e}")
    print(f"anchor 2  tau(xsxs) = {t:.12f} (expect 0)              "
          f"err {abs(t):.1e}")
    print(f"anchor 3  S_MP: S0={S[0]:.9f} (expect 1), S1={S[1]:.9f} "
          f"(expect {-lam})  err {e3:.1e}")
    print("\nSELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def _default_registry(*names):
    """Default to the shipped research state.

    The state ships as package data (freecps/research/state), so a pip
    install reads the same registry the source checkout does.
    """
    import os
    root = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(root, "research", "state", *names)


def cmd_claims(args):
    path = args.registry or _default_registry("claims.json")
    if args.registry and not args.add and not os.path.exists(path):
        raise FileNotFoundError(f"claims registry not found: {path}")
    reg = Claims(path=path)
    if args.add:
        cid, status, statement = args.add
        reg.add(cid, statement, status)
        if args.registry:
            reg.save()
        print(f"added claim {cid} [{status}]")
    print(json.dumps(reg.summary(), indent=0))
    for c in reg.claims:
        print(f"  {c.id:8s} {c.status:12s} {c.statement[:60]}")
    return 0


def cmd_catalog(args):
    path = args.registry or _default_registry("catalog.json")
    if args.registry and not args.add and not os.path.exists(path):
        raise FileNotFoundError(f"catalog registry not found: {path}")
    cat = Catalog(path=path)
    if args.add:
        cid, concept, status = args.add
        cat.add(id=cid, concept=concept, algebraic_object="-",
                information_measure="-", control_analog="-",
                question="(added via CLI)", status=status)
        if args.registry:
            cat.save()
    print(f"version {cat.version}")
    print(cat.matrix_markdown())
    return 0


def cmd_demo(args):
    """Run a worked example of the workbench.

    The example is importable (``freecps.examples.consensus_loop``) and
    runnable as a script; the CLI is the convenient front door.  The
    example's own claim status travels with every number it prints.
    """
    from .examples import consensus_loop
    if args.example != consensus_loop.EXAMPLE_NAME:
        raise ValueError(f"unknown example {args.example!r}; "
                         f"expected {consensus_loop.EXAMPLE_NAME!r}")
    _require_positive("w", args.w)
    _require_positive("v0", args.v0)
    _require_positive("D", args.D)
    _require_positive("N", args.N)
    _require_positive("trials", args.trials)
    _require_positive("kmax", args.kmax)
    if args.K < 1:
        raise ValueError("K must be at least 1")
    result = consensus_loop.run_consensus_demo(
        K=args.K, w=args.w, v0=args.v0, D=args.D, max_deg=args.maxdeg,
        h_deg=args.hdeg, monte_carlo=not args.no_monte_carlo,
        N=args.N, trials=args.trials, seed=args.seed, kmax=args.kmax)
    figure = None
    if not args.no_figure:
        from .plotting import plot_consensus_loop
        os.makedirs(args.out, exist_ok=True)
        figure = plot_consensus_loop(
            os.path.join(args.out, "consensus_loop.png"), result)
    if args.json:
        payload = dict(result)
        payload["command"] = "demo"
        payload["figure"] = figure
        print(json.dumps(payload, indent=2, default=str))
        return 0
    print(consensus_loop.format_report(result))
    if figure is not None:
        print(f"figure -> {figure['path']}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="freecps",
                                description=__doc__.splitlines()[0])
    p.add_argument("--version", action="version",
                   version=f"freecps {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("phi", help="Phi* of a named law")
    s.add_argument("--law", default="semicircle",
                   choices=["semicircle", "two_point_soft",
                            "arcsine_soft"])
    s.add_argument("--v", type=float, default=0.5)
    s.add_argument("--D", type=int, default=24)
    s.set_defaults(fn=cmd_phi)

    s = sub.add_parser("gap", help="decentralization gap table")
    s.add_argument("--w", nargs="*", type=float)
    s.add_argument("--D", type=int, default=32)
    s.add_argument("--json", action="store_true",
                   help="emit a JSON document instead of the table")
    s.set_defaults(fn=cmd_gap)

    s = sub.add_parser("theoremb", help="verify the observation theorem")
    s.add_argument("--w", type=float, default=0.6)
    s.add_argument("--maxdeg", type=int, default=4)
    s.add_argument("--D", type=int, default=24)
    s.add_argument("--hdeg", type=int, default=10)
    s.add_argument("--json", action="store_true",
                   help="emit a JSON document instead of the report")
    s.set_defaults(fn=cmd_theoremb)

    s = sub.add_parser("cascade", help="cascade moment prediction")
    s.add_argument("--stages", nargs="+",
                   default=["wishart:0.5", "two_block:2.5",
                            "two_block:1.8"],
                   help="kind:param pairs")
    s.add_argument("--D", type=int, default=24)
    s.set_defaults(fn=cmd_cascade)

    s = sub.add_parser("iterate", help="run a research iteration")
    s.add_argument("--number", type=int, required=True)
    s.add_argument("--target", required=True)
    s.add_argument("--experiments", nargs="*")
    s.add_argument("--outdir", default="research/iterations")
    s.set_defaults(fn=cmd_iterate)

    s = sub.add_parser("simulate",
                       help="Monte-Carlo cross-validation (finite N)")
    s.add_argument("--law", default="two_point_boxplus",
                   choices=["two_point_boxplus", "marchenko_pastur"])
    s.add_argument("--a", type=float, default=1.0)
    s.add_argument("--w", type=float, default=0.2)
    s.add_argument("--lam", type=float, default=0.5)
    s.add_argument("--N", type=int, default=512)
    s.add_argument("--trials", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--kmax", type=int, default=6)
    s.add_argument("--json", action="store_true",
                   help="emit a JSON document instead of the table")
    s.set_defaults(fn=cmd_simulate)

    s = sub.add_parser("converge",
                       help="convergence sweep of the Monte-Carlo route")
    s.add_argument("--a", type=float, default=1.0)
    s.add_argument("--w", type=float, default=0.2)
    s.add_argument("--Ns", nargs="+", type=int,
                   default=[128, 256, 512, 1024])
    s.add_argument("--trials", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--kmax", type=int, default=6)
    s.add_argument("--json", action="store_true",
                   help="emit a JSON document instead of the report")
    s.set_defaults(fn=cmd_converge)

    s = sub.add_parser("corridor",
                       help="dissipation corridor of the channel flow")
    s.add_argument("--v0", type=float, default=1.0)
    s.add_argument("--w", nargs="*", type=float)
    s.add_argument("--D", type=int, default=32)
    s.set_defaults(fn=cmd_corridor)

    s = sub.add_parser("consensus",
                       help="random-gain consensus margins")
    s.add_argument("--stages", nargs="+",
                   default=["wishart:0.5", "two_block:2.5",
                            "two_block:1.8"])
    s.add_argument("--threshold", type=float, default=3.0)
    s.add_argument("--D", type=int, default=24)
    s.set_defaults(fn=cmd_consensus)

    s = sub.add_parser("ksensors",
                       help="k-sensor budget (S1 conjecture explorer)")
    s.add_argument("--k", type=int, default=2)
    s.add_argument("--w", type=float, default=None)
    s.add_argument("--wgrid", nargs="*", type=float)
    s.add_argument("--D", type=int, default=24)
    s.add_argument("--json", action="store_true",
                   help="emit a JSON document instead of the table")
    s.set_defaults(fn=cmd_ksensors)

    s = sub.add_parser("plot", help="render the flagship figures (PNG)")
    s.add_argument("--figure", default="all",
                   choices=["phi", "gap", "corridor", "sim", "consensus",
                            "all"])
    s.add_argument("--out", default="figures")
    s.add_argument("--D", type=int, default=24)
    s.add_argument("--v0", type=float, default=1.0)
    s.add_argument("--a", type=float, default=1.0)
    s.add_argument("--w", type=float, default=0.2)
    s.add_argument("--K", type=int, default=3,
                   help="number of agents in the consensus figure")
    s.add_argument("--N", type=int, default=512)
    s.add_argument("--trials", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--kmax", type=int, default=6)
    s.set_defaults(fn=cmd_plot)

    s = sub.add_parser("check",
                       help="aggregate guardrail check (CI gate)")
    s.add_argument("--bib",
                   help="bibliography JSON to check / lint against")
    s.add_argument("--file", help="extra report file to lint (v2 rules)")
    s.add_argument("--json", action="store_true",
                   help="emit a JSON document instead of the report")
    s.set_defaults(fn=cmd_check)

    s = sub.add_parser("lint", help="charter-lint a report / registry")
    s.add_argument("--file")
    s.add_argument("--claims")
    s.add_argument("--citations",
                   help="comma-separated known citation keys")
    s.set_defaults(fn=cmd_lint)

    s = sub.add_parser("selftest", help="anchor checks")
    s.add_argument("--json", action="store_true",
                   help="emit a JSON document instead of the report")
    s.set_defaults(fn=cmd_selftest)

    s = sub.add_parser("claims", help="claims registry")
    s.add_argument("--registry")
    s.add_argument("--add", nargs=3, metavar=("ID", "STATUS", "STMT"))
    s.set_defaults(fn=cmd_claims)

    s = sub.add_parser("catalog", help="open-problem catalog")
    s.add_argument("--registry")
    s.add_argument("--add", nargs=3, metavar=("ID", "CONCEPT", "STATUS"))
    s.set_defaults(fn=cmd_catalog)

    s = sub.add_parser("demo", help="run a worked example")
    s.add_argument("--example", default="consensus", choices=["consensus"],
                   help="the example to run")
    s.add_argument("--K", type=int, default=3,
                   help="number of agents in the consensus loop")
    s.add_argument("--w", type=float, default=0.5,
                   help="per-agent observation budget")
    s.add_argument("--v0", type=float, default=1.0,
                   help="variance of the base (plant) state")
    s.add_argument("--D", type=int, default=24)
    s.add_argument("--maxdeg", type=int, default=4)
    s.add_argument("--hdeg", type=int, default=10)
    s.add_argument("--out", default="figures",
                   help="directory the figure is written to")
    s.add_argument("--no-figure", action="store_true",
                   help="do not render the figure")
    s.add_argument("--no-monte-carlo", action="store_true",
                   help="skip the finite-N Monte-Carlo route")
    s.add_argument("--N", type=int, default=512)
    s.add_argument("--trials", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--kmax", type=int, default=6)
    s.add_argument("--json", action="store_true",
                   help="emit a JSON document instead of the report")
    s.set_defaults(fn=cmd_demo)

    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except (ValueError, KeyError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
