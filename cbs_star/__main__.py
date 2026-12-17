"""Command-line interface for Complete Conflict-Based Search (CBS*)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .benchmarks import (
    UNSOLVABLE_CLASSES,
    UnsolvableInstanceGenerator,
    get_benchmark_preset,
    run_solvable_benchmark,
    run_unsolvable_benchmark,
)
from .cbs_star import CBSStarSolver, PrioritizedPlanner, StandardCBSSolver
from .diagnostics import explain_deadlock_core, format_solve_result
from .mapf_types import Objective, verify_solution


def _cmd_demo(args: argparse.Namespace) -> int:
    """Run a concise demonstration contrasting solvable priority inversions and unsolvable deadlocks."""
    showcase = [
        ("Solvable priority inversion (passing bay)", get_benchmark_preset("passing_bay_priority_inversion")),
        ("Solvable open crossing (bypass gain)", get_benchmark_preset("open_5x5_cross_4")),
        ("Unsolvable corridor swap (k=4 distractors)", UnsolvableInstanceGenerator.corridor_swap(4)),
        ("Unsolvable cycle-leaf swap (k=4 distractors)", UnsolvableInstanceGenerator.cycle_leaf_swap(4)),
    ]
    for title, inst in showcase:
        print(f"=== {title} ===")
        res_star = CBSStarSolver(objective="sol", max_expansions=5000).solve(inst)
        print(format_solve_result(inst, res_star))
        if res_star.status == "SOLVED" and res_star.paths is not None:
            ok, msg = verify_solution(inst, res_star.paths, objective="sol", expected_cost=res_star.cost)
            print(f"Verified       : {ok} ({msg})")
            res_prio = PrioritizedPlanner(objective="sol").solve(inst)
            print(f"Prioritized    : {res_prio.status} (cost={res_prio.cost})")
        else:
            res_cbs = StandardCBSSolver(objective="sol", max_expansions=200).solve(inst)
            print(
                f"Standard CBS   : {res_cbs.status} "
                f"(expansions={res_cbs.stats.high_level_expansions})"
            )
        print()
    return 0


def _cmd_bench_unsolvable(args: argparse.Namespace) -> int:
    if args.k_min < 1 or args.k_max < args.k_min:
        raise ValueError(
            f"Invalid distractor range k_min={args.k_min}, k_max={args.k_max} (require 1 <= k_min <= k_max)."
        )
    summary = run_unsolvable_benchmark(
        k_values=range(args.k_min, args.k_max + 1),
        cbs_expansion_cap=args.cbs_cap,
        objective=args.objective,
        cbs_star_max_expansions=args.cbs_star_cap,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0

    print(
        f"Unsolvable 6-Class Sweep (k={args.k_min}..{args.k_max}, objective={args.objective.upper()}, "
        f"CBS* cap={args.cbs_star_cap}, Standard CBS cap={args.cbs_cap})"
    )
    print("-" * 102)
    print(
        f"{'Class':<30} {'Count':>5} {'CBS* Cert':>9} {'MaxMeta':>7} "
        f"{'AvgExp':>7} {'CBS CapHit':>10}"
    )
    print("-" * 102)
    rows = summary["rows"]
    assert isinstance(rows, list)
    for cls_name in UNSOLVABLE_CLASSES:
        cls_rows = [r for r in rows if r["class"] == cls_name]
        cert = sum(1 for r in cls_rows if r["cbs_star_status"] == "NO_SOLUTION")
        cap_hit = sum(1 for r in cls_rows if r["standard_cbs_status"] == "NODE_LIMIT")
        max_meta = max((int(r["cbs_star_max_meta"]) for r in cls_rows), default=0)
        avg_exp = (
            sum(int(r["cbs_star_expansions"]) for r in cls_rows) / len(cls_rows)
            if cls_rows
            else 0.0
        )
        print(
            f"{cls_name:<30} {len(cls_rows):>5} {cert:>9} {max_meta:>7} "
            f"{avg_exp:>7.1f} {cap_hit:>10}"
        )
    print("-" * 102)
    print(
        f"Total certified NO_SOLUTION by CBS*: {summary['cbs_star_certified']}/{summary['total_instances']} | "
        f"Max meta-agent size: {summary['max_meta_agent_size']} | "
        f"Standard CBS cap hits: {summary['standard_cbs_hit_cap']}/{summary['total_instances']}"
    )
    if args.objective == "makespan" and summary["cbs_star_certified"] != summary["total_instances"]:
        print(
            "Note: Under exact makespan optimization, large connected cycles "
            "(scalable_cycle_transposition) exhibit flat equal-makespan distractor plateaus "
            "before loop detection triggers; use --objective sol or soc for full 6-class certification."
        )
    return 0


def _cmd_bench_solvable(args: argparse.Namespace) -> int:
    summary = run_solvable_benchmark(
        objective=args.objective,
        max_expansions=args.max_expansions,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0

    print(f"Solvable Grid Benchmark Suite ({summary['total_instances']} instances, objective={args.objective.upper()})")
    print("-" * 108)
    print(
        f"{'Instance':<32} {'Ag':>2} {'CBS* Cost':>9} {'CBS* Exp':>8} {'Byp':>4} "
        f"{'CBS Cost':>8} {'CBS Exp':>8} {'Prio':>11}"
    )
    print("-" * 108)
    rows = summary["rows"]
    assert isinstance(rows, list)
    for r in rows:
        prio_str = (
            f"OK ({r['prioritized_cost']})"
            if r["prioritized_status"] == "SOLVED"
            else "FAILED"
        )
        print(
            f"{str(r['name']):<32} {int(r['agents']):>2} "
            f"{str(r['cbs_star_cost']):>9} {int(r['cbs_star_expansions']):>8} "
            f"{int(r['cbs_star_bypasses']):>4} {str(r['standard_cbs_cost']):>8} "
            f"{int(r['standard_cbs_expansions']):>8} {prio_str:>11}"
        )
    print("-" * 108)
    print(
        f"Solved: CBS*={summary['cbs_star_solved']}/{summary['total_instances']}, "
        f"Standard CBS={summary['standard_cbs_solved']}/{summary['total_instances']}, "
        f"Prioritized={summary['prioritized_solved']}/{summary['total_instances']} | "
        f"Exact optimal cost matches: {summary['exact_cost_matches']}/{summary['total_instances']}"
    )
    print(
        f"Total CT expansions: CBS*={summary['total_cbs_star_expansions']} "
        f"(bypasses={summary['total_bypasses_accepted']}) vs "
        f"Standard CBS={summary['total_standard_cbs_expansions']}"
    )
    return 0


def _cmd_solve(args: argparse.Namespace) -> int:
    inst = get_benchmark_preset(args.preset)
    objective: Objective = args.objective
    if args.solver == "cbs_star":
        solver = CBSStarSolver(
            objective=objective,
            use_bypass=not args.no_bypass,
            max_expansions=args.max_expansions,
        )
    elif args.solver == "cbs":
        solver = StandardCBSSolver(
            objective=objective,
            use_bypass=not args.no_bypass,
            max_expansions=args.max_expansions,
        )
    else:
        solver = PrioritizedPlanner(objective=objective)

    result = solver.solve(inst)
    verified = False
    verify_msg = "N/A"
    if result.status == "SOLVED" and result.paths is not None:
        verified, verify_msg = verify_solution(
            inst, result.paths, objective=objective, expected_cost=result.cost
        )

    if args.json:
        payload = {
            "preset": inst.name,
            "solver": args.solver,
            "objective": objective,
            "status": result.status,
            "cost": result.cost,
            "verified": verified,
            "verify_msg": verify_msg,
            "deadlock_core": list(result.deadlock_core) if result.deadlock_core else None,
            "diagnosis": (
                explain_deadlock_core(inst, result.deadlock_core)
                if result.deadlock_core
                else None
            ),
            "meta_partition": [list(m) for m in result.meta_partition],
            "stats": {
                "high_level_expansions": result.stats.high_level_expansions,
                "high_level_generated": result.stats.high_level_generated,
                "bypasses_accepted": result.stats.bypasses_accepted,
                "repeated_signature_checks": result.stats.repeated_signature_checks,
                "loops_detected": result.stats.loops_detected,
                "merges_performed": result.stats.merges_performed,
                "max_meta_agent_size": result.stats.max_meta_agent_size,
                "low_level_calls": result.stats.low_level_calls,
                "low_level_phase1_expansions": result.stats.low_level_phase1_expansions,
                "low_level_phase2_expansions": result.stats.low_level_phase2_expansions,
                "elapsed_ms": round(result.stats.elapsed_ms, 3),
            },
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(format_solve_result(inst, result))
    if result.status == "SOLVED":
        print(f"Verified       : {verified} ({verify_msg})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cbs_star",
        description="Complete Conflict-Based Search (CBS*) MAPF solver and benchmark suite.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run a concise solvable + unsolvable solver showcase.")
    p_demo.set_defaults(func=_cmd_demo)

    p_unsolv = sub.add_parser(
        "bench-unsolvable",
        help="Run all 6 unsolvable MAPF deadlock classes across distractor counts k.",
    )
    p_unsolv.add_argument("--k-min", type=int, default=2, help="Minimum distractor count (default: 2).")
    p_unsolv.add_argument("--k-max", type=int, default=12, help="Maximum distractor count (default: 12).")
    p_unsolv.add_argument(
        "--cbs-cap",
        type=int,
        default=400,
        help="High-level expansion cap for Standard CBS baseline (default: 400).",
    )
    p_unsolv.add_argument(
        "--cbs-star-cap",
        type=int,
        default=5000,
        help="High-level expansion cap for CBS* (default: 5000).",
    )
    p_unsolv.add_argument(
        "--objective",
        choices=("sol", "soc", "makespan"),
        default="sol",
        help="Optimization objective (default: sol).",
    )
    p_unsolv.add_argument("--json", action="store_true", help="Emit JSON summary.")
    p_unsolv.set_defaults(func=_cmd_bench_unsolvable)

    p_solv = sub.add_parser(
        "bench-solvable",
        help="Run all solvable grid benchmarks comparing CBS*, Standard CBS, and PrioritizedPlanner.",
    )
    p_solv.add_argument(
        "--objective",
        choices=("sol", "soc", "makespan"),
        default="sol",
        help="Optimization objective (default: sol).",
    )
    p_solv.add_argument(
        "--max-expansions",
        type=int,
        default=5000,
        help="High-level expansion cap for CBS/CBS* (default: 5000).",
    )
    p_solv.add_argument("--json", action="store_true", help="Emit JSON summary.")
    p_solv.set_defaults(func=_cmd_bench_solvable)

    p_solve = sub.add_parser("solve", help="Solve a single named benchmark preset.")
    p_solve.add_argument(
        "--preset",
        required=True,
        help="Preset name (e.g., passing_bay_priority_inversion, open_5x5_cross_4, corridor_swap_k4).",
    )
    p_solve.add_argument(
        "--solver",
        choices=("cbs_star", "cbs", "prioritized"),
        default="cbs_star",
        help="Solver to run (default: cbs_star).",
    )
    p_solve.add_argument(
        "--objective",
        choices=("sol", "soc", "makespan"),
        default="sol",
        help="Optimization objective (default: sol).",
    )
    p_solve.add_argument(
        "--max-expansions",
        type=int,
        default=5000,
        help="High-level expansion cap (default: 5000).",
    )
    p_solve.add_argument(
        "--no-bypass",
        action="store_true",
        help="Disable helpful-bypass replanning (CBS*/CBS only).",
    )
    p_solve.add_argument("--json", action="store_true", help="Emit JSON summary.")
    p_solve.set_defaults(func=_cmd_solve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (KeyError, ValueError) as exc:
        msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
        print(f"Error: {msg}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
