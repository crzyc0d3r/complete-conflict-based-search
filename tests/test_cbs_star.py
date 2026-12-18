"""Unit tests for DetectJointLoop, ReplanAndBypass, Merge-and-Restart, invariance, and determinism."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from cbs_star.__main__ import main as cli_main
from cbs_star.benchmarks import UnsolvableInstanceGenerator, get_benchmark_preset
from cbs_star.cbs_star import (
    CBSStarSolver,
    CTNode,
    PrioritizedPlanner,
    StandardCBSSolver,
    _replan_and_bypass,
    detect_joint_loop,
)
from cbs_star.diagnostics import explain_deadlock_core, format_ascii_grid, format_solve_result
from cbs_star.low_level import TwoPhaseJointAStar
from cbs_star.mapf_types import Conflict, Constraint, GridMap, MAPFInstance, verify_solution


class TestDetectJointLoopExactSemantics(unittest.TestCase):
    def test_vertex_t_max_is_t_minus_1_and_edge_t_max_is_t(self) -> None:
        partition = ((0,), (1,))

        # Vertex conflict at t = 3 with tau = 1: scans s in [1, 2].
        # Combined configs: s=1 -> ((0,0),(0,2)), s=2 -> ((0,1),(0,2)), s=3 -> ((0,1),(0,1)).
        # No repeat in [1, 2], so DetectJointLoop MUST return None.
        v_conflict = Conflict(kind="vertex", time=3, agent_i=0, agent_j=1, v_i=(0, 1), v_j=(0, 1))
        paths_no_repeat = {
            0: ((0, 0), (0, 0), (0, 1), (0, 1)),
            1: ((0, 3), (0, 2), (0, 2), (0, 1)),
        }
        history = {v_conflict.signature(): 1}
        self.assertIsNone(detect_joint_loop(paths_no_repeat, partition, history, v_conflict))

        # Critical boundary check for vertex t_max = t - 1 (kills mutation t_max = t):
        # Here Q_1 == Q_3 == (((0, 1),), ((0, 1),)) while Q_1 != Q_2.
        # Because s = t = 3 MUST be excluded for vertex conflicts, DetectJointLoop MUST return None.
        paths_qt_eq_qtau = {
            0: ((0, 0), (0, 1), (0, 0), (0, 1)),
            1: ((0, 2), (0, 1), (0, 2), (0, 1)),
        }
        self.assertIsNone(detect_joint_loop(paths_qt_eq_qtau, partition, history, v_conflict))

        # If s=1 and s=2 both have ((0,0), (0,2)), repeat occurs inside [1, 2] -> merges ((0,), (1,)).
        paths_repeat = {
            0: ((0, 0), (0, 0), (0, 0), (0, 1)),
            1: ((0, 2), (0, 2), (0, 2), (0, 1)),
        }
        self.assertEqual(
            detect_joint_loop(paths_repeat, partition, history, v_conflict),
            ((0,), (1,)),
        )

        # Edge-swap conflict at t = 3 with tau = 1: scans s in [1, 3] (t_max = t = 3).
        # Oscillation: s=1 -> ((0,1),(0,0)), s=2 -> ((0,0),(0,1)), s=3 -> ((0,1),(0,0))!
        # No repeat in [1, 2], ONLY repeats when including s = t = 3!
        e_conflict = Conflict(
            kind="edge",
            time=3,
            agent_i=0,
            agent_j=1,
            u_i=(0, 0),
            v_i=(0, 1),
            u_j=(0, 1),
            v_j=(0, 0),
        )
        paths_edge_osc = {
            0: ((0, 0), (0, 1), (0, 0), (0, 1)),
            1: ((0, 1), (0, 0), (0, 1), (0, 0)),
        }
        history_e = {e_conflict.signature(): 1}
        self.assertEqual(
            detect_joint_loop(paths_edge_osc, partition, history_e, e_conflict),
            ((0,), (1,)),
        )

        # Unseen signature (default +inf) or tau >= t must return None.
        self.assertIsNone(detect_joint_loop(paths_repeat, partition, {}, v_conflict))
        self.assertIsNone(
            detect_joint_loop(paths_repeat, partition, {v_conflict.signature(): 3}, v_conflict)
        )

    def test_goal_clamped_configuration_tracking(self) -> None:
        # Agent 1 finished early at t = 0 (path length 1 -> clamped to (0, 1) for all s >= 0).
        # Agent 0 waits at (0, 0) for s = 1 and s = 2 before colliding at (0, 1) at t = 3.
        # Clamped Q_1 == Q_2 == (((0, 0),), ((0, 1),)) -> DetectJointLoop MUST detect loop!
        partition = ((0,), (1,))
        v_conflict = Conflict(kind="vertex", time=3, agent_i=0, agent_j=1, v_i=(0, 1), v_j=(0, 1))
        paths = {
            0: ((0, 0), (0, 0), (0, 0), (0, 1)),
            1: ((0, 1),),
        }
        history = {v_conflict.signature(): 1}
        self.assertEqual(
            detect_joint_loop(paths, partition, history, v_conflict),
            ((0,), (1,)),
        )


class TestReplanAndBypassInvariants(unittest.TestCase):
    def test_bypass_preserves_H_C_M_and_prioritizes_heap(self) -> None:
        inst = get_benchmark_preset("open_5x5_cross_2")
        ll = TwoPhaseJointAStar(inst)
        p0 = ll.search((0,), (), "sol")
        p1 = ll.search((1,), (), "sol")
        assert p0 is not None and p1 is not None

        orig_c = frozenset({Constraint.vertex_constraint(0, (4, 0), 10)})
        orig_h = {("vertex", 0, 1, (9, 9)): 1}
        orig_m = ((0,), (1,))
        node = CTNode(
            cost=16,
            is_bypass=False,
            conflict_count=1,
            node_id=0,
            constraints=orig_c,
            paths={0: p0.paths[0], 1: p1.paths[1]},
            meta_partition=orig_m,
            split_history=dict(orig_h),
        )
        # Find actual conflict on root.
        from cbs_star.mapf_types import first_conflict

        chi = first_conflict(node.paths, 2)
        assert chi is not None
        c_i, c_j = chi.split_constraints()

        bypass_node, _, _ = _replan_and_bypass(
            instance=inst,
            low_level=ll,
            node=node,
            m_i=(0,),
            m_j=(1,),
            c_i=c_i,
            c_j=c_j,
            objective="sol",
            next_node_id=1,
            max_low_level_expansions=None,
        )
        self.assertIsNotNone(bypass_node)
        assert bypass_node is not None
        # Zero-cost and strictly reduced conflicts.
        self.assertEqual(bypass_node.cost, node.cost)
        self.assertLess(bypass_node.conflict_count, node.conflict_count)
        # H, C, M preserved completely unchanged.
        self.assertEqual(bypass_node.constraints, orig_c)
        self.assertEqual(bypass_node.split_history, orig_h)
        self.assertEqual(bypass_node.meta_partition, orig_m)
        self.assertEqual(node.split_history, orig_h)
        # Bypass node prioritizes strictly ahead of equal-cost non-bypass OPEN node.
        sibling = CTNode(
            cost=16,
            is_bypass=False,
            conflict_count=0,
            node_id=0,
            constraints=orig_c,
            paths=node.paths,
            meta_partition=orig_m,
            split_history={},
        )
        self.assertLess(bypass_node.heap_key(), sibling.heap_key())

    def test_bypass_reduces_ct_generated_and_expansions(self) -> None:
        inst = get_benchmark_preset("solvable_cycle_leaf_3")
        with_byp = CBSStarSolver(objective="sol", use_bypass=True).solve(inst)
        no_byp = CBSStarSolver(objective="sol", use_bypass=False).solve(inst)
        self.assertEqual(with_byp.status, "SOLVED")
        self.assertEqual(no_byp.status, "SOLVED")
        self.assertEqual(with_byp.cost, no_byp.cost)
        self.assertGreater(with_byp.stats.bypasses_accepted, 0)
        self.assertLess(
            with_byp.stats.high_level_expansions, no_byp.stats.high_level_expansions
        )
        self.assertLess(
            with_byp.stats.high_level_generated, no_byp.stats.high_level_generated
        )


class TestSolvableInvarianceAndEdgeCases(unittest.TestCase):
    def test_repeated_signature_non_loop_stays_unmerged(self) -> None:
        inst = get_benchmark_preset("repeated_sig_non_loop")
        res = CBSStarSolver(objective="sol").solve(inst)
        self.assertEqual(res.status, "SOLVED")
        assert res.paths is not None
        ok, msg = verify_solution(inst, res.paths, objective="sol", expected_cost=res.cost)
        self.assertTrue(ok, msg)
        self.assertGreaterEqual(res.stats.repeated_signature_checks, 1)
        self.assertEqual(res.stats.loops_detected, 0)
        self.assertEqual(res.stats.merges_performed, 0)
        self.assertEqual(res.stats.max_meta_agent_size, 1)

    def test_zero_agent_single_agent_zero_conflict_and_root_infeasible(self) -> None:
        # 0-agent trivial instance.
        empty = MAPFInstance(GridMap(2, 2), starts=[], goals=[], name="empty")
        for solver in (CBSStarSolver(), StandardCBSSolver(), PrioritizedPlanner()):
            r = solver.solve(empty)
            self.assertEqual(r.status, "SOLVED")
            self.assertEqual(r.cost, 0)
            self.assertEqual(r.paths, {})

        # Single-agent maze.
        single = get_benchmark_preset("single_agent_maze")
        r_single = CBSStarSolver().solve(single)
        self.assertEqual(r_single.status, "SOLVED")
        self.assertEqual(r_single.stats.high_level_expansions, 1)
        assert r_single.paths is not None
        self.assertTrue(verify_solution(single, r_single.paths, expected_cost=r_single.cost)[0])

        # Zero-conflict parallel agents.
        zero_conf = get_benchmark_preset("zero_conflict_parallel_4")
        r_zc = CBSStarSolver().solve(zero_conf)
        self.assertEqual(r_zc.status, "SOLVED")
        self.assertEqual(r_zc.stats.high_level_expansions, 1)
        self.assertEqual(r_zc.stats.merges_performed, 0)

        # Immediate root infeasibility (disconnected component).
        disconn = MAPFInstance(
            GridMap.from_ascii([".#.", ".#."]),
            starts=[(0, 0), (1, 0)],
            goals=[(0, 2), (1, 2)],
            name="disconnected",
        )
        r_dis = CBSStarSolver().solve(disconn)
        self.assertEqual(r_dis.status, "NO_SOLUTION")
        self.assertEqual(r_dis.stats.high_level_expansions, 0)
        self.assertEqual(r_dis.deadlock_core, (0,))
        self.assertIn("disconnected", explain_deadlock_core(disconn, (0,)).lower())

    def test_merge_and_restart_reuses_unaffected_paths_optimally(self) -> None:
        # Passing-bay priority inversion PLUS an independent unaffected distractor lane.
        grid = GridMap.from_ascii(
            [
                "....",
                "#.##",
                "####",
                "....",
            ]
        )
        inst = MAPFInstance(
            grid,
            starts=[(0, 0), (0, 2), (3, 0)],
            goals=[(0, 1), (0, 0), (3, 3)],
            name="bay_plus_distractor",
        )
        for obj in ("sol", "soc", "makespan"):
            called_metas: list[tuple[int, ...]] = []
            orig_search = TwoPhaseJointAStar.search

            def tracked_search(self_ll, meta_agent, constraints=(), objective="sol", max_expansions=None):  # type: ignore[no-untyped-def]
                called_metas.append(tuple(sorted(meta_agent)))
                return orig_search(self_ll, meta_agent, constraints, objective, max_expansions)

            TwoPhaseJointAStar.search = tracked_search  # type: ignore[method-assign]
            try:
                r_star = CBSStarSolver(objective=obj).solve(inst)  # type: ignore[arg-type]
            finally:
                TwoPhaseJointAStar.search = orig_search  # type: ignore[method-assign]

            r_cbs = StandardCBSSolver(objective=obj).solve(inst)  # type: ignore[arg-type]
            self.assertEqual(r_star.status, "SOLVED")
            self.assertEqual(r_cbs.status, "SOLVED")
            self.assertEqual(r_star.cost, r_cbs.cost)
            assert r_star.paths is not None
            self.assertTrue(verify_solution(inst, r_star.paths, objective=obj, expected_cost=r_star.cost)[0])  # type: ignore[arg-type]
            # Unaffected distractor agent (2,) stays singleton and is searched ONLY ONCE (at root).
            self.assertIn((2,), r_star.meta_partition)
            self.assertEqual(called_metas.count((2,)), 1)
            if obj in ("sol", "soc"):
                self.assertGreaterEqual(r_star.stats.merges_performed, 1)
                self.assertIn((0, 1), r_star.meta_partition)

    def test_no_state_leakage_and_cross_hashseed_determinism(self) -> None:
        inst = UnsolvableInstanceGenerator.star_leaf_permutation(3)
        solver = CBSStarSolver(objective="sol")
        r1 = solver.solve(inst)
        r2 = solver.solve(inst)
        self.assertEqual(r1.status, r2.status)
        self.assertEqual(r1.deadlock_core, r2.deadlock_core)
        self.assertEqual(r1.stats.high_level_expansions, r2.stats.high_level_expansions)
        self.assertEqual(r1.stats.merges_performed, r2.stats.merges_performed)

        # Diagnostics rendering sanity checks.
        report = format_solve_result(inst, r1)
        self.assertIn("NO_SOLUTION", report)
        self.assertIn("Deadlock Core", report)
        ascii_map = format_ascii_grid(inst)
        self.assertIn("#", ascii_map)

        # Subprocess PYTHONHASHSEED invariance check.
        repo_root = Path(__file__).resolve().parents[1]
        outputs: list[dict[str, object]] = []
        for seed in ("1", "42"):
            env = dict(os.environ)
            for key in (
                "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY",
                "GEMINI_API_KEY",
                "GOOGLE_API_KEY",
                "AZURE_OPENAI_API_KEY",
            ):
                env.pop(key, None)
            env["PYTHONHASHSEED"] = seed
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONUTF8"] = "1"
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "cbs_star", "solve", "--preset", "open_6x6_cross_6", "--json"],
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            payload = json.loads(proc.stdout)
            payload["stats"].pop("elapsed_ms", None)
            outputs.append(payload)
        self.assertEqual(outputs[0], outputs[1])

    def test_solver_parameter_validation(self) -> None:
        with self.assertRaises(ValueError):
            CBSStarSolver(max_expansions=0)
        with self.assertRaises(ValueError):
            CBSStarSolver(max_expansions=True)  # type: ignore[arg-type]
        for bad_t in (-1.0, 0.0, float("nan"), float("inf"), float("-inf"), True):
            with self.assertRaises(ValueError):
                CBSStarSolver(time_limit_sec=bad_t)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                StandardCBSSolver(time_limit_sec=bad_t)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CBSStarSolver(max_low_level_expansions=0)
        with self.assertRaises(ValueError):
            CBSStarSolver(max_low_level_expansions=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CBSStarSolver(objective="bogus")  # type: ignore[arg-type]
        inst_2 = MAPFInstance(GridMap(1, 2), [(0, 0), (0, 1)], [(0, 1), (0, 0)])
        for bad_order in ([0, 0], [False, True], [0, 1.0], [-1, 0]):
            with self.assertRaises(ValueError):
                PrioritizedPlanner(priority_order=bad_order).solve(inst_2)  # type: ignore[arg-type]

    def test_low_level_limit_returns_node_limit_never_false_unsat_or_suboptimal(self) -> None:
        # 1) Root truncation on solvable single_agent_maze.
        maze = get_benchmark_preset("single_agent_maze")
        for solver_cls in (CBSStarSolver, StandardCBSSolver):
            res = solver_cls(max_low_level_expansions=2).solve(maze)
            self.assertEqual(res.status, "NODE_LIMIT")
            self.assertIsNone(res.deadlock_core)
            self.assertIsNone(res.paths)
            self.assertIsNone(res.cost)

        # 2) Post-root truncation on solvable bay_plus_distractor.
        bay_dist = MAPFInstance(
            GridMap.from_ascii(["....", "#.##", "####", "...."]),
            starts=[(0, 0), (0, 2), (3, 0)],
            goals=[(0, 1), (0, 0), (3, 3)],
            name="bay_plus_distractor",
        )
        for solver_cls in (CBSStarSolver, StandardCBSSolver):
            res = solver_cls(max_low_level_expansions=3).solve(bay_dist)
            self.assertEqual(res.status, "NODE_LIMIT")
            self.assertIsNone(res.deadlock_core)

        # 3) Makespan incumbent truncation: true optimal makespan is 10; cap=40/20 must return
        # NODE_LIMIT (never suboptimal SOLVED with cost 12 and never NO_SOLUTION).
        gk = GridMap.from_ascii(
            [
                ".....#####",
                ".....#...#",
                "..........",
                ".....##.##",
                ".....#####",
            ]
        )
        ik = MAPFInstance(gk, starts=[(0, 0), (2, 9)], goals=[(2, 8), (2, 7)], name="cbs_subopt_killer")
        opt = CBSStarSolver(objective="makespan").solve(ik)
        self.assertEqual(opt.status, "SOLVED")
        self.assertEqual(opt.cost, 10)
        for cap in (20, 40):
            for solver_cls in (CBSStarSolver, StandardCBSSolver):
                res = solver_cls(objective="makespan", max_low_level_expansions=cap).solve(ik)
                self.assertEqual(res.status, "NODE_LIMIT")
                self.assertIsNone(res.deadlock_core)
                self.assertIsNone(res.cost)

    def test_prioritized_planner_failure_has_no_deadlock_core_and_no_false_diagnosis(self) -> None:
        inst = get_benchmark_preset("passing_bay_priority_inversion")
        res = PrioritizedPlanner(objective="sol").solve(inst)
        self.assertEqual(res.status, "NO_SOLUTION")
        self.assertIsNone(res.deadlock_core)
        report = format_solve_result(inst, res)
        self.assertNotIn("Deadlock Core", report)
        self.assertNotIn("Phase-2", report)

        # Also verify format_ascii_grid renders path traces truthfully when paths are passed.
        solved = CBSStarSolver(objective="sol").solve(inst)
        assert solved.paths is not None
        rendered = format_ascii_grid(inst, paths=solved.paths)
        self.assertIn("+", rendered)
        self.assertIn("solution contains 2 agent paths", rendered)

    def test_cli_invalid_args_return_clean_error_without_traceback(self) -> None:
        bad_invocations = [
            ["solve", "--preset", "does_not_exist"],
            ["solve", "--preset", "scalable_cycle_transposition_k0"],
            ["bench-unsolvable", "--k-min", "5", "--k-max", "2"],
            ["bench-unsolvable", "--k-min", "0", "--k-max", "2"],
            ["bench-solvable", "--max-expansions", "0"],
        ]
        for argv in bad_invocations:
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 2, f"Expected exit code 2 for {argv}, got {rc}")
            self.assertIn("Error:", err_buf.getvalue())
            self.assertNotIn("Traceback", err_buf.getvalue())
            self.assertNotIn("Traceback", out_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
