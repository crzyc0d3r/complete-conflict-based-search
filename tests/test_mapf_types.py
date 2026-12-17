"""Tests for GridMap, MAPFInstance, Constraints, Conflicts, and SOL/SOC/makespan evaluators."""

from __future__ import annotations

import unittest

from cbs_star.mapf_types import (
    Conflict,
    Constraint,
    GridMap,
    MAPFInstance,
    agent_makespan,
    agent_soc_cost,
    agent_sol_cost,
    count_conflicts,
    evaluate_solution_cost,
    first_conflict,
    loc_agent,
    loc_meta,
    sol_step_cost,
    trim_path,
    verify_solution,
)


class TestGridAndInstanceValidation(unittest.TestCase):
    def test_grid_validation_and_deterministic_neighbors(self) -> None:
        g = GridMap.from_ascii(["...", ".#.", "..."])
        self.assertEqual(g.height, 3)
        self.assertEqual(g.width, 3)
        self.assertEqual(g.num_passable, 8)
        self.assertEqual(g.neighbors((0, 0)), ((0, 1), (1, 0)))
        self.assertEqual(g.neighbors_and_self((0, 0)), ((0, 0), (0, 1), (1, 0)))

        with self.assertRaises(ValueError):
            GridMap(0, 3)
        with self.assertRaises(ValueError):
            GridMap(True, 3)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            GridMap(2, 2, obstacles=[(2, 0)])
        with self.assertRaises(ValueError):
            GridMap.from_ascii(["..", "..."])

        # Leading/trailing Windows CRLF string input parses cleanly.
        g_crlf = GridMap.from_ascii("\r\n...\r\n#.#\r\n")
        self.assertEqual(g_crlf.height, 2)
        self.assertEqual(g_crlf.width, 3)
        self.assertEqual(g_crlf.obstacles, frozenset({(1, 0), (1, 2)}))

    def test_instance_distinct_starts_goals_and_bounds(self) -> None:
        g = GridMap.from_ascii(["...", ".#."])
        inst = MAPFInstance(g, starts=[(0, 0), (0, 2)], goals=[(0, 2), (0, 0)], name="ok")
        self.assertEqual(inst.num_agents, 2)
        self.assertEqual(inst.dist_to_goal[0][(0, 0)], 2)

        # Metadata deep-copy immutability (input mutation and getter mutation both isolated).
        nested_in: dict[str, object] = {"tags": ["a", "b"], "cfg": {"depth": 1}}
        inst_meta = MAPFInstance(
            g, starts=[(0, 0), (0, 2)], goals=[(0, 2), (0, 0)], name="meta_iso", metadata=nested_in
        )
        nested_in["tags"].append("mutated_in")  # type: ignore[union-attr]
        nested_in["cfg"]["depth"] = 99  # type: ignore[index]
        meta = inst_meta.metadata
        self.assertEqual(meta["tags"], ["a", "b"])
        self.assertEqual(meta["cfg"], {"depth": 1})
        meta["tampered"] = True
        meta["tags"].append("mutated_out")  # type: ignore[union-attr]
        meta["cfg"]["depth"] = 42  # type: ignore[index]
        self.assertNotIn("tampered", inst_meta.metadata)
        self.assertEqual(inst_meta.metadata["tags"], ["a", "b"])
        self.assertEqual(inst_meta.metadata["cfg"], {"depth": 1})

        # Duplicate starts rejected.
        with self.assertRaises(ValueError):
            MAPFInstance(g, starts=[(0, 0), (0, 0)], goals=[(0, 1), (0, 2)])
        # Duplicate goals rejected.
        with self.assertRaises(ValueError):
            MAPFInstance(g, starts=[(0, 0), (0, 1)], goals=[(0, 2), (0, 2)])
        # Obstacle start rejected.
        with self.assertRaises(ValueError):
            MAPFInstance(g, starts=[(1, 1)], goals=[(0, 0)])
        # Out-of-bounds goal rejected.
        with self.assertRaises(ValueError):
            MAPFInstance(g, starts=[(0, 0)], goals=[(5, 5)])
        # Mismatched length rejected.
        with self.assertRaises(ValueError):
            MAPFInstance(g, starts=[(0, 0)], goals=[(0, 1), (0, 2)])


class TestConflictAndCostSemantics(unittest.TestCase):
    def test_canonical_signatures_and_constraints(self) -> None:
        vc = Conflict(kind="vertex", time=3, agent_i=0, agent_j=2, v_i=(1, 1), v_j=(1, 1))
        self.assertEqual(vc.signature(), ("vertex", 0, 2, (1, 1)))
        c_i, c_j = vc.split_constraints()
        self.assertEqual(c_i, Constraint.vertex_constraint(0, (1, 1), 3))
        self.assertEqual(c_j, Constraint.vertex_constraint(2, (1, 1), 3))

        ec = Conflict(
            kind="edge",
            time=2,
            agent_i=1,
            agent_j=4,
            u_i=(0, 0),
            v_i=(0, 1),
            u_j=(0, 1),
            v_j=(0, 0),
        )
        self.assertEqual(ec.signature(), ("edge", (1, (0, 0), (0, 1)), (4, (0, 1), (0, 0))))
        ec_i, ec_j = ec.split_constraints()
        self.assertEqual(ec_i, Constraint.edge_constraint(1, (0, 0), (0, 1), 2))
        self.assertEqual(ec_j, Constraint.edge_constraint(4, (0, 1), (0, 0), 2))

        with self.assertRaises(ValueError):
            Conflict(kind="vertex", time=1, agent_i=2, agent_j=1, v_i=(0, 0), v_j=(0, 0))
        # Reject invalid coordinate types/shapes in Conflict.
        for bad_coord in ("bad", (True, 0), (0, 1.0), (0,), (0, 1, 2)):
            with self.assertRaises(ValueError):
                Conflict(kind="vertex", time=1, agent_i=0, agent_j=1, v_i=bad_coord, v_j=bad_coord)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Conflict(kind="vertex", time=1, agent_i=0, agent_j=1, v_i=(0, 0), v_j=(0, 0), u_i=(0, 1))
        with self.assertRaises(ValueError):
            Conflict(
                kind="edge",
                time=1,
                agent_i=0,
                agent_j=1,
                u_i="bad",  # type: ignore[arg-type]
                v_i=(0, 1),
                u_j=(0, 1),
                v_j="bad",  # type: ignore[arg-type]
            )

    def test_first_conflict_vertex_before_edge_and_lexicographic(self) -> None:
        # At t = 1: agents (0, 1) have an edge-swap conflict, while agents (2, 3) have a vertex conflict.
        # FirstConflict MUST report the vertex conflict at t = 1 before the edge-swap conflict at t = 1.
        paths = {
            0: ((0, 0), (0, 1)),
            1: ((0, 1), (0, 0)),
            2: ((2, 0), (2, 1)),
            3: ((2, 2), (2, 1)),
        }
        fc = first_conflict(paths, 4)
        self.assertIsNotNone(fc)
        assert fc is not None
        self.assertEqual(fc.kind, "vertex")
        self.assertEqual(fc.time, 1)
        self.assertEqual((fc.agent_i, fc.agent_j), (2, 3))
        self.assertEqual(count_conflicts(paths, 4), 2)

        # Lexicographic tie-breaking among two vertex conflicts at the same timestep t = 1.
        paths_tie = {
            0: ((0, 0), (0, 1)),
            1: ((1, 0), (1, 1)),
            2: ((0, 2), (0, 1)),
            3: ((1, 2), (1, 1)),
        }
        fc2 = first_conflict(paths_tie, 4)
        self.assertIsNotNone(fc2)
        assert fc2 is not None
        self.assertEqual((fc2.agent_i, fc2.agent_j), (0, 2))

    def test_goal_clamping_and_sol_vs_soc_vs_makespan(self) -> None:
        # Agent waits at goal for 3 steps, steps off at t=4, returns at t=5.
        goal = (0, 4)
        path = ((0, 4), (0, 4), (0, 4), (0, 4), (1, 4), (0, 4))
        self.assertEqual(loc_agent(path, 0), (0, 4))
        self.assertEqual(loc_agent(path, 4), (1, 4))
        self.assertEqual(loc_agent(path, 99), (0, 4))

        # SOL: 3 goal waits cost 0; step-off (0,4)->(1,4) costs 1; return (1,4)->(0,4) costs 1 => SOL = 2.
        self.assertEqual(agent_sol_cost(path, goal), 2)
        # SOC: permanent arrival is at t = 5 => SOC = 5.
        self.assertEqual(agent_soc_cost(path, goal), 5)
        self.assertEqual(agent_makespan(path, goal), 5)

        # Waiting away from goal incurs cost 1 in SOL.
        away_wait = ((0, 0), (0, 0), (0, 1))
        self.assertEqual(agent_sol_cost(away_wait, (0, 1)), 2)
        self.assertEqual(
            sol_step_cost(((0, 4), (0, 0)), ((0, 4), (0, 0)), ((0, 4), (0, 1))),
            1,
        )
        self.assertEqual(
            sol_step_cost(((0, 4), (0, 1)), ((0, 4), (0, 1)), ((0, 4), (0, 1))),
            0,
        )
        self.assertEqual(
            sol_step_cost(((0, 4), (0, 1)), ((1, 4), (0, 1)), ((0, 4), (0, 1))),
            1,
        )

        self.assertEqual(trim_path(((0, 0), (0, 1), (0, 1), (0, 1)), (0, 1)), ((0, 0), (0, 1)))
        self.assertEqual(loc_meta({0: ((0, 0), (0, 1)), 1: ((1, 0),)}, (0, 1), 10), ((0, 1), (1, 0)))

    def test_verify_solution_detects_invalid_plans(self) -> None:
        g = GridMap.from_ascii(["...", "..."])
        inst = MAPFInstance(g, starts=[(0, 0), (0, 2)], goals=[(0, 2), (0, 0)])
        good = {0: ((0, 0), (0, 1), (0, 2)), 1: ((0, 2), (1, 2), (1, 1), (1, 0), (0, 0))}
        ok, _ = verify_solution(inst, good, objective="sol", expected_cost=6)
        self.assertTrue(ok)
        self.assertEqual(evaluate_solution_cost(inst, good, "sol"), 6)
        self.assertEqual(evaluate_solution_cost(inst, good, "makespan"), 4)

        # Edge-swap violation detected.
        bad_swap = {0: ((0, 0), (0, 1), (0, 2)), 1: ((0, 2), (0, 1), (0, 0))}
        ok_swap, msg = verify_solution(inst, bad_swap)
        self.assertFalse(ok_swap)
        self.assertIn("conflict", msg.lower())

        # Teleportation jump detected.
        bad_jump = {0: ((0, 0), (0, 2)), 1: ((0, 2), (1, 2), (1, 0), (0, 0))}
        ok_jump, msg_jump = verify_solution(inst, bad_jump)
        self.assertFalse(ok_jump)
        self.assertIn("jump", msg_jump.lower())


if __name__ == "__main__":
    unittest.main()
