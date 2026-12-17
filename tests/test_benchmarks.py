"""End-to-end benchmark tests covering all 6 unsolvable deadlock classes (k=2..12) and all 29 solvable grids."""

from __future__ import annotations

import unittest

from cbs_star.benchmarks import (
    UNSOLVABLE_CLASSES,
    UnsolvableInstanceGenerator,
    generate_solvable_benchmarks,
    get_benchmark_preset,
    run_solvable_benchmark,
    run_unsolvable_benchmark,
)
from cbs_star.cbs_star import CBSStarSolver
from cbs_star.low_level import TwoPhaseJointAStar
from cbs_star.mapf_types import MAPFInstance, Objective


class TestUnsolvableSixClassBenchmarks(unittest.TestCase):
    def test_all_six_classes_k2_to_k12_certified_with_bounded_meta_size(self) -> None:
        summary = run_unsolvable_benchmark(
            k_values=range(2, 13),
            cbs_expansion_cap=250,
            objective="sol",
        )
        self.assertEqual(summary["total_instances"], 6 * 11)
        self.assertEqual(summary["cbs_star_certified"], 66)
        self.assertEqual(summary["standard_cbs_hit_cap"], 66)
        self.assertLessEqual(int(summary["max_meta_agent_size"]), 5)

    def test_scalable_cycle_transposition_rejects_k0(self) -> None:
        with self.assertRaises(ValueError):
            UnsolvableInstanceGenerator.scalable_cycle_transposition(0)
        with self.assertRaises(ValueError):
            get_benchmark_preset("scalable_cycle_transposition_k0")
        # k = 1 has 3 agents on the cycle and must certify NO_SOLUTION.
        inst_k1 = UnsolvableInstanceGenerator.scalable_cycle_transposition(1)
        res_k1 = CBSStarSolver(objective="sol").solve(inst_k1)
        self.assertEqual(res_k1.status, "NO_SOLUTION")
        self.assertEqual(res_k1.deadlock_core, (0, 1, 2))

    def test_unsolvable_certification_under_soc_and_makespan(self) -> None:
        # SOC certifies all 6 classes across k = 2..4 (18/18) with bounded meta-agent size <= 5.
        soc_summary = run_unsolvable_benchmark(
            k_values=range(2, 5),
            cbs_expansion_cap=150,
            objective="soc",
        )
        self.assertEqual(soc_summary["total_instances"], 18)
        self.assertEqual(soc_summary["cbs_star_certified"], 18)
        self.assertLessEqual(int(soc_summary["max_meta_agent_size"]), 5)

        # Makespan certifies the 5 non-plateau deadlock classes across k = 2..4 (15/15).
        makespan_classes = [c for c in UNSOLVABLE_CLASSES if c != "scalable_cycle_transposition"]
        for cls_name in makespan_classes:
            for k in range(2, 5):
                inst = UnsolvableInstanceGenerator.generate(cls_name, k)
                res = CBSStarSolver(objective="makespan", max_expansions=2000).solve(inst)
                self.assertEqual(
                    res.status,
                    "NO_SOLUTION",
                    f"Expected NO_SOLUTION for {inst.name} under makespan, got {res.status}",
                )
                self.assertLessEqual(res.stats.max_meta_agent_size, 5)

    def test_unsolvable_instances_are_not_trivially_root_infeasible_and_subsets_solvable(self) -> None:
        # Every individual agent in every deadlock class must have an unconstrained path.
        for cls_name in UNSOLVABLE_CLASSES:
            inst = UnsolvableInstanceGenerator.generate(cls_name, 2)
            ll = TwoPhaseJointAStar(inst)
            for a in range(inst.num_agents):
                self.assertIsNotNone(
                    ll.search((a,), (), objective="sol"),
                    f"Agent {a} unexpectedly root-infeasible in {inst.name}",
                )

        # Verify proper subsets of multi-agent deadlock cores ARE solvable (non-trivial coupling):
        # 1. Capacity-limited passing bay: {0, 1} alone can swap using the bay.
        bay = UnsolvableInstanceGenerator.capacity_limited_passing_bay(0)
        bay_sub = MAPFInstance(bay.grid, bay.starts[:2], bay.goals[:2])
        self.assertEqual(CBSStarSolver().solve(bay_sub).status, "SOLVED")

        # 2. Cycle-leaf swap: any 4 of the 5 agents are solvable (1 free cell).
        cl = UnsolvableInstanceGenerator.cycle_leaf_swap(0)
        cl_sub = MAPFInstance(cl.grid, cl.starts[:4], cl.goals[:4])
        self.assertEqual(CBSStarSolver().solve(cl_sub).status, "SOLVED")

        # 3. Star leaf permutation: 3 of the 4 agents are solvable (2 free cells).
        star = UnsolvableInstanceGenerator.star_leaf_permutation(0)
        star_sub = MAPFInstance(star.grid, star.starts[:3], star.goals[:3])
        self.assertEqual(CBSStarSolver().solve(star_sub).status, "SOLVED")


class TestSolvableGridBenchmarks(unittest.TestCase):
    def test_solvable_suite_has_at_least_25_instances(self) -> None:
        suite = generate_solvable_benchmarks()
        self.assertGreaterEqual(len(suite), 25)
        names = [inst.name for inst in suite]
        self.assertEqual(len(names), len(set(names)))

    def test_solvable_benchmarks_exact_optimality_completeness_and_bypass_gain(self) -> None:
        objectives: tuple[Objective, ...] = ("sol", "soc", "makespan")
        for obj in objectives:
            with self.subTest(objective=obj):
                summary = run_solvable_benchmark(objective=obj, max_expansions=5000)
                total = int(summary["total_instances"])
                self.assertGreaterEqual(total, 25)
                # CBS* solves 100% and matches Standard CBS exact optimal cost on 100%.
                self.assertEqual(summary["cbs_star_solved"], total)
                self.assertEqual(summary["standard_cbs_solved"], total)
                self.assertEqual(summary["exact_cost_matches"], total)
                # CBS* strictly outperforms decoupled prioritized planning on completeness.
                self.assertLess(int(summary["prioritized_solved"]), total)
                # CBS* accepts bypasses and strictly reduces total CT expansions vs Standard CBS.
                self.assertGreater(int(summary["total_bypasses_accepted"]), 0)
                self.assertLess(
                    int(summary["total_cbs_star_expansions"]),
                    int(summary["total_standard_cbs_expansions"]),
                )


if __name__ == "__main__":
    unittest.main()
