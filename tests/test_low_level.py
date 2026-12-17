"""Unit tests for TwoPhaseJointAStar (Algorithm 3), SafeTerminal, SOL/SOC/makespan, and brute-force BFS."""

from __future__ import annotations

import unittest

from cbs_star.low_level import (
    LowLevelLimitExceeded,
    TwoPhaseJointAStar,
    brute_force_joint_bfs,
    constraint_horizon,
    has_future_constraint,
    safe_terminal,
)
from cbs_star.mapf_types import Constraint, GridMap, MAPFInstance, Objective


class TestTwoPhaseLowLevelAStar(unittest.TestCase):
    def test_horizon_and_safe_terminal_guards(self) -> None:
        goals = [(0, 1), (1, 1)]
        c_goal_5 = Constraint.vertex_constraint(0, (0, 1), 5)
        c_other_7 = Constraint.vertex_constraint(0, (0, 0), 7)
        c_other_agent = Constraint.vertex_constraint(1, (1, 1), 9)

        self.assertEqual(constraint_horizon((0,), ()), -1)
        self.assertFalse(has_future_constraint((0,), 0, ()))

        self.assertEqual(constraint_horizon((0,), [c_goal_5, c_other_agent]), 5)
        self.assertTrue(has_future_constraint((0,), 5, [c_goal_5]))
        self.assertFalse(has_future_constraint((0,), 6, [c_goal_5]))

        # SafeTerminal rejects any <a_i, g_i, tau> with tau >= t.
        self.assertFalse(safe_terminal((0,), 1, [c_goal_5], goals))
        self.assertFalse(safe_terminal((0,), 5, [c_goal_5], goals))
        self.assertTrue(safe_terminal((0,), 6, [c_goal_5], goals))

        # Constraint on non-goal cell at tau = 7 does NOT block SafeTerminal at t = 1.
        self.assertTrue(safe_terminal((0,), 1, [c_other_7], goals))
        # Constraint on agent 1 does NOT block SafeTerminal for meta-agent (0,).
        self.assertTrue(safe_terminal((0,), 1, [c_other_agent], goals))
        # But it DOES block SafeTerminal for joint meta-agent (0, 1).
        self.assertFalse(safe_terminal((0, 1), 9, [c_other_agent], goals))
        self.assertTrue(safe_terminal((0, 1), 10, [c_other_agent], goals))

    def test_delayed_goal_constraint_forces_wait_and_step_off(self) -> None:
        # Agent 0 starts at (0, 0), goal is (0, 1), delayed constraint <(0), (0, 1), 5>.
        # Under SOL: arrive at (0, 1) at t=1 (cost 1), wait at goal t=2,3,4 (cost 0),
        # step off at t=5 (cost 1), return at t=6 (cost 1) => exact optimal SOL = 3.
        # Under SOC: permanent arrival at t=6 => exact optimal SOC = 6.
        # Under makespan: completion time = 6.
        grid = GridMap.from_ascii([".."])
        inst = MAPFInstance(grid, starts=[(0, 0)], goals=[(0, 1)])
        constraints = [Constraint.vertex_constraint(0, (0, 1), 5)]

        planner = TwoPhaseJointAStar(inst)
        for obj, expected_cost in (("sol", 3), ("soc", 6), ("makespan", 6)):
            res = planner.search((0,), constraints, objective=obj)  # type: ignore[arg-type]
            bf = brute_force_joint_bfs(inst, (0,), constraints, objective=obj, max_time=12)  # type: ignore[arg-type]
            self.assertIsNotNone(res)
            self.assertIsNotNone(bf)
            assert res is not None and bf is not None
            self.assertEqual(res.cost, expected_cost)
            self.assertEqual(res.cost, bf[0])
            # Path must NOT occupy goal (0, 1) at t = 5.
            self.assertNotEqual(res.paths[0][5], (0, 1))
            self.assertEqual(res.paths[0][-1], (0, 1))

    def test_start_at_goal_with_delayed_goal_constraint(self) -> None:
        grid = GridMap.from_ascii([".."])
        inst = MAPFInstance(grid, starts=[(0, 0)], goals=[(0, 0)])
        constraints = [Constraint.vertex_constraint(0, (0, 0), 4)]
        planner = TwoPhaseJointAStar(inst)

        res_sol = planner.search((0,), constraints, objective="sol")
        bf_sol = brute_force_joint_bfs(inst, (0,), constraints, objective="sol", max_time=10)
        self.assertIsNotNone(res_sol)
        self.assertIsNotNone(bf_sol)
        assert res_sol is not None and bf_sol is not None
        self.assertEqual(res_sol.cost, 2)
        self.assertEqual(res_sol.cost, bf_sol[0])

        res_soc = planner.search((0,), constraints, objective="soc")
        bf_soc = brute_force_joint_bfs(inst, (0,), constraints, objective="soc", max_time=10)
        self.assertIsNotNone(res_soc)
        self.assertIsNotNone(bf_soc)
        assert res_soc is not None and bf_soc is not None
        self.assertEqual(res_soc.cost, 5)
        self.assertEqual(res_soc.cost, bf_soc[0])

    def test_cross_check_two_phase_astar_against_brute_force_bfs(self) -> None:
        scenarios: list[tuple[str, list[str], list[tuple[int, int]], list[tuple[int, int]], tuple[int, ...], list[Constraint]]] = [
            (
                "single_detour_vertex_and_edge",
                ["...", "...", "..."],
                [(0, 0)],
                [(0, 2)],
                (0,),
                [
                    Constraint.vertex_constraint(0, (0, 1), 1),
                    Constraint.edge_constraint(0, (0, 0), (1, 0), 1),
                    Constraint.vertex_constraint(0, (0, 2), 4),
                ],
            ),
            (
                "two_agent_passing_bay_unconstrained",
                ["...", "#.#"],
                [(0, 0), (0, 2)],
                [(0, 2), (0, 0)],
                (0, 1),
                [],
            ),
            (
                "two_agent_passing_bay_constrained_incumbent",
                ["...", "#.#"],
                [(0, 0), (0, 2)],
                [(0, 2), (0, 0)],
                (0, 1),
                [
                    Constraint.vertex_constraint(0, (0, 1), 1),
                    Constraint.vertex_constraint(1, (1, 1), 2),
                ],
            ),
            (
                "two_agent_delayed_goal_step_off",
                ["....", "##.#"],
                [(0, 2), (0, 0)],
                [(0, 2), (0, 3)],
                (0, 1),
                [Constraint.vertex_constraint(1, (0, 1), 1)],
            ),
            (
                "two_agent_4cycle_edge_constraint",
                ["..", ".."],
                [(0, 0), (0, 1)],
                [(0, 1), (0, 0)],
                (0, 1),
                [Constraint.edge_constraint(0, (0, 0), (1, 0), 1)],
            ),
            (
                "three_agent_star_permutation",
                ["#.#", "...", "#.#"],
                [(0, 1), (2, 1), (1, 0)],
                [(2, 1), (0, 1), (1, 2)],
                (0, 1, 2),
                [Constraint.vertex_constraint(0, (1, 1), 1)],
            ),
        ]

        objectives: tuple[Objective, ...] = ("sol", "soc", "makespan")
        for label, ascii_rows, starts, goals, meta, cons in scenarios:
            inst = MAPFInstance(GridMap.from_ascii(ascii_rows), starts=starts, goals=goals, name=label)
            planner = TwoPhaseJointAStar(inst)
            for obj in objectives:
                with self.subTest(scenario=label, objective=obj):
                    res = planner.search(meta, cons, objective=obj)
                    bf = brute_force_joint_bfs(inst, meta, cons, objective=obj, max_time=12)
                    self.assertIsNotNone(res)
                    self.assertIsNotNone(bf)
                    assert res is not None and bf is not None
                    self.assertEqual(res.cost, bf[0])

    def test_phase2_completeness_on_unsolvable_meta_agents(self) -> None:
        # 1. Corridor swap (2 agents on 4-cell corridor).
        corridor = MAPFInstance(GridMap.from_ascii(["...."]), [(0, 0), (0, 3)], [(0, 3), (0, 0)])
        self.assertIsNone(TwoPhaseJointAStar(corridor).search((0, 1), ()))

        # 2. Fully occupied 4-cycle + leaf (5 agents on 5 cells).
        cycle_leaf = MAPFInstance(
            GridMap.from_ascii(["...", "..#"]),
            starts=[(0, 1), (0, 2), (0, 0), (1, 0), (1, 1)],
            goals=[(0, 2), (0, 1), (0, 0), (1, 0), (1, 1)],
        )
        self.assertIsNone(TwoPhaseJointAStar(cycle_leaf).search((0, 1, 2, 3, 4), ()))

        # 3. 4-leaf star with 4 agents (5 cells, 1 free cell).
        star = MAPFInstance(
            GridMap.from_ascii(["#.#", "...", "#.#"]),
            starts=[(0, 1), (2, 1), (1, 0), (1, 2)],
            goals=[(2, 1), (0, 1), (1, 2), (1, 0)],
        )
        self.assertIsNone(TwoPhaseJointAStar(star).search((0, 1, 2, 3), ()))

        # 4. Disconnected static grid component & t=0 start constraint.
        disconn = MAPFInstance(GridMap.from_ascii([".#."]), [(0, 0)], [(0, 2)])
        self.assertIsNone(TwoPhaseJointAStar(disconn).search((0,), ()))

        start_blocked = MAPFInstance(GridMap.from_ascii([".."]), [(0, 0)], [(0, 1)])
        self.assertIsNone(
            TwoPhaseJointAStar(start_blocked).search(
                (0,), [Constraint.vertex_constraint(0, (0, 0), 0)]
            )
        )

    def test_phase2_incumbent_waits_until_c_best_leq_min_open_f(self) -> None:
        # Agents 0 and 1 swap on a 4-cell corridor with a passing bay at (1, 1).
        # With constraint <(0), (0, 1), 1> (H_m = 1), Phase-1 reaches t = 2 > H_m in
        # multiple joint configurations: a face-to-face configuration has lower f = g + h_SIC
        # but higher true Phase-2 cost than a configuration already aligned with the bay.
        # TwoPhaseJointAStar must NOT stop on the first Phase-2 incumbent and must match BFS.
        grid = GridMap.from_ascii(["....", "#.##"])
        inst = MAPFInstance(grid, starts=[(0, 0), (0, 3)], goals=[(0, 3), (0, 0)])
        constraints = [Constraint.vertex_constraint(0, (0, 1), 1)]
        planner = TwoPhaseJointAStar(inst)
        for obj in ("sol", "soc", "makespan"):
            res = planner.search((0, 1), constraints, objective=obj)  # type: ignore[arg-type]
            bf = brute_force_joint_bfs(inst, (0, 1), constraints, objective=obj, max_time=12)  # type: ignore[arg-type]
            self.assertIsNotNone(res)
            self.assertIsNotNone(bf)
            assert res is not None and bf is not None
            self.assertEqual(res.cost, bf[0])
            self.assertGreater(res.phase1_expansions, 0)
            self.assertGreater(res.phase2_expansions, 0)

    def test_caches_and_parameter_validation(self) -> None:
        inst = MAPFInstance(GridMap.from_ascii(["...", "#.#"]), [(0, 0), (0, 2)], [(0, 2), (0, 0)])
        planner = TwoPhaseJointAStar(inst)
        c1 = [Constraint.vertex_constraint(0, (0, 1), 1)]
        r1 = planner.search((0, 1), c1, objective="sol")
        r2 = planner.search((0, 1), c1, objective="sol")
        self.assertIsNotNone(r1)
        self.assertIsNotNone(r2)
        assert r1 is not None and r2 is not None
        self.assertEqual(r1.cost, r2.cost)
        self.assertGreaterEqual(planner.stats.result_cache_hits, 1)

        with self.assertRaises(ValueError):
            planner.search((0,), (), max_expansions=0)
        with self.assertRaises(ValueError):
            planner.search((0,), (), objective="invalid")  # type: ignore[arg-type]

        # Strict validation on max_expansions, meta_agent, and start_q.
        for bad_cap in (0, -1, True, False, 1.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                planner.search((0,), (), max_expansions=bad_cap)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                planner.shortest_path_no_time((0,), ((0, 0),), max_expansions=bad_cap)  # type: ignore[arg-type]

        for bad_meta in ((), (-1,), (0, 0), (True,), (99,), "0"):
            with self.assertRaises(ValueError):
                planner.search(bad_meta, ())  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                planner.shortest_path_no_time(bad_meta, ((0, 0),))  # type: ignore[arg-type]

        # shortest_path_no_time validates start_q length and cell passability/bounds.
        with self.assertRaises(ValueError):
            planner.shortest_path_no_time((0, 1), ((0, 0),))
        with self.assertRaises(ValueError):
            planner.shortest_path_no_time((0,), ((1, 0),))  # obstacle cell
        with self.assertRaises(ValueError):
            planner.shortest_path_no_time((0,), ((9, 9),))  # out-of-bounds cell

    def test_low_level_truncation_raises_instead_of_suboptimal_or_false_none(self) -> None:
        # 1) Direct search(..., max_expansions=11) on ['.....', '#.#.#']:
        # True optimal SOL cost is 9; truncating at 11 must raise LowLevelLimitExceeded
        # instead of returning unverified suboptimal incumbent cost 11 or caching it.
        g4 = GridMap.from_ascii([".....", "#.#.#"])
        i4 = MAPFInstance(g4, starts=[(0, 1), (0, 4)], goals=[(0, 4), (0, 0)])
        c4 = [Constraint.vertex_constraint(0, (0, 0), 1)]
        planner = TwoPhaseJointAStar(i4)

        with self.assertRaises(LowLevelLimitExceeded):
            planner.search((0, 1), c4, objective="sol", max_expansions=11)

        # Truncated search must not poison result_cache or suffix_cache.
        exact = planner.search((0, 1), c4, objective="sol")
        self.assertIsNotNone(exact)
        assert exact is not None
        self.assertEqual(exact.cost, 9)

        # 2) shortest_path_no_time raises LowLevelLimitExceeded on tight max_expansions (SOL & SOC).
        for obj in ("sol", "soc", "makespan"):
            fresh = TwoPhaseJointAStar(i4)
            with self.assertRaises(LowLevelLimitExceeded):
                fresh.shortest_path_no_time(
                    (0, 1), ((0, 1), (0, 4)), objective=obj, max_expansions=2  # type: ignore[arg-type]
                )
            res_full = fresh.shortest_path_no_time((0, 1), ((0, 1), (0, 4)), objective=obj)  # type: ignore[arg-type]
            self.assertIsNotNone(res_full)


if __name__ == "__main__":
    unittest.main()
