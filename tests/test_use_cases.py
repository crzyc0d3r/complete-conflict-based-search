"""Comprehensive mutation-resistant unit tests for practical CBS* use cases and offline benchmarks."""

from __future__ import annotations

import copy
import io
import json
import math
import os
import subprocess
import sys
import tracemalloc
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from benchmarks.bench_use_cases import main as bench_cli_main
from benchmarks.bench_use_cases import run_benchmarks
from cbs_star import (
    CBSStarSolver,
    GridMap,
    MAPFInstance,
    SolveResult,
    agent_makespan,
    evaluate_solution_cost,
    first_conflict,
    verify_solution,
)
from use_cases import (
    AMRMission,
    CourierOrder,
    FabRailLayout,
    FOUPTransfer,
    HospitalWingLayout,
    USE_CASE_REGISTRY,
    USE_CASE_SLUGS,
    WarehouseFloor,
    audit_and_remediate_warehouse_batch,
    audit_oht_rail_saturation,
    build_default_fab_scenarios,
    build_default_hospital_scenarios,
    build_default_warehouse_scenarios,
    compare_courier_objectives,
    coordinate_dock_yield,
    get_use_case_runner,
    plan_warehouse_dispatch,
    run_all_use_cases,
    run_fab_oht_interchange,
    run_hospital_courier_staging,
    run_use_case,
    run_warehouse_amr_dispatch,
    schedule_oht_interchange,
    stage_airlock_waves,
)
from use_cases.__main__ import main as use_cases_cli_main
from use_cases._common import run_prioritized_multi_order, verify_plan_oracle


def _clean_subprocess_env(hash_seed: str = "42") -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AZURE_OPENAI_API_KEY",
    ):
        env.pop(key, None)
    env["PYTHONHASHSEED"] = hash_seed
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"
    return env


def _decode_paths(
    ids: list[str],
    serialized: dict[str, list[list[int]]],
) -> dict[int, tuple[tuple[int, int], ...]]:
    return {
        i: tuple((int(r), int(c)) for r, c in serialized[aid])
        for i, aid in enumerate(ids)
    }


def _assert_meta_partition_singleton_isolation(
    test_case: unittest.TestCase,
    meta_partition: list[list[str]],
    expected_all_ids: list[str],
    isolated_ids: list[str],
) -> None:
    seen: list[str] = []
    singletons: set[str] = set()
    for group in meta_partition:
        test_case.assertGreater(len(group), 0)
        seen.extend(group)
        if len(group) == 1:
            singletons.add(group[0])
    test_case.assertEqual(len(seen), len(set(seen)))
    test_case.assertEqual(set(seen), set(expected_all_ids))
    for aid in isolated_ids:
        test_case.assertIn(aid, singletons, f"Agent {aid!r} was not isolated as a singleton in {meta_partition}")


class TestWarehouseAMRDispatch(unittest.TestCase):
    def test_default_workflow_exact_outcomes_and_oracle_verification(self) -> None:
        out = run_warehouse_amr_dispatch(distractor_aisles=3, compare_baselines=True)
        self.assertEqual(out["slug"], "warehouse_amr_dispatch")
        m = out["metrics"]
        self.assertEqual(m["solvable_status"], "SOLVED")
        self.assertEqual(m["solvable_optimal_sol"], 36)
        self.assertTrue(m["solvable_verified"])
        self.assertGreater(m["solvable_bypasses_accepted"], 0)
        self.assertGreater(m["solvable_passing_bay_visits"], 0)
        self.assertEqual(m["solvable_passing_bays_used"], 2)
        self.assertLess(m["solvable_cbs_star_expansions"], m["standard_cbs_solvable_expansions"])
        self.assertEqual(m["prioritized_orders_solved"], 0)

        # Deadlock audit: certified NO_SOLUTION, bounded core size 3, zero distractor coupling.
        self.assertTrue(m["deadlock_certified"])
        self.assertEqual(m["deadlock_core_size"], 3)
        self.assertEqual(m["deadlock_max_meta_size"], 3)
        self.assertTrue(m["distractors_isolated"])
        self.assertEqual(m["standard_cbs_deadlock_status"], "NODE_LIMIT")
        self.assertEqual(m["remediations_verified"], 2)

        solv = out["result"]["solvable_dispatch"]
        bay_stats = solv["passing_bay_stats"]
        self.assertEqual(bay_stats["configured_passing_bays"], [[1, 3], [2, 3]])
        self.assertEqual(bay_stats["passing_bays_used"], [[1, 3], [2, 3]])
        self.assertEqual(bay_stats["passing_bay_visits"], 4)
        self.assertEqual(bay_stats["passing_bay_utilization_ratio"], 1.0)

        audit = out["result"]["deadlock_audit"]
        self.assertEqual(audit["deadlock_core_amrs"], ["AMR-L1", "AMR-L2", "AMR-L3"])
        self.assertEqual(audit["distractor_amrs_coupled"], [])
        self.assertEqual(audit["distractor_amrs"], ["AMR-P1", "AMR-P2", "AMR-P3"])
        self.assertIsInstance(audit["diagnosis"], str)
        self.assertIn("AMR-L1", audit["diagnosis"])
        self.assertIn("AMR-L2", audit["diagnosis"])
        self.assertIn("AMR-L3", audit["diagnosis"])

        # Independently verify solvable plan and BOTH remediated plans via verify_solution + exact cost.
        scenarios = build_default_warehouse_scenarios(distractor_aisles=3)
        solv_floor, solv_missions = scenarios["solvable_dispatch"]
        solv_inst = MAPFInstance(
            solv_floor.to_grid(),
            starts=[x.start for x in solv_missions],
            goals=[x.goal for x in solv_missions],
        )
        solv_paths = _decode_paths([x.amr_id for x in solv_missions], solv["paths"])
        ok, msg = verify_solution(solv_inst, solv_paths, objective="sol", expected_cost=36)
        self.assertTrue(ok, msg)
        self.assertEqual(evaluate_solution_cost(solv_inst, solv_paths, "sol"), 36)

        audit_floor, audit_missions = scenarios["deadlock_audit"]
        _assert_meta_partition_singleton_isolation(
            self,
            audit["meta_partition"],
            [x.amr_id for x in audit_missions],
            ["AMR-P1", "AMR-P2", "AMR-P3"],
        )
        remed_open = audit["remediations"]["open_blocked_bay"]
        self.assertEqual(remed_open["opened_bay"], [0, 3])
        self.assertEqual(remed_open["attempted_bays"], [[0, 3]])
        self.assertEqual(remed_open["status"], "SOLVED")
        reopened_floor = audit_floor.with_opened_bay((0, 3))
        reopened_inst = MAPFInstance(
            reopened_floor.to_grid(),
            starts=[x.start for x in audit_missions],
            goals=[x.goal for x in audit_missions],
        )
        open_paths = _decode_paths([x.amr_id for x in audit_missions], remed_open["paths"])
        ok_open, msg_open = verify_solution(
            reopened_inst, open_paths, objective="sol", expected_cost=remed_open["cost"]
        )
        self.assertTrue(ok_open, msg_open)
        self.assertEqual(evaluate_solution_cost(reopened_inst, open_paths, "sol"), remed_open["cost"])

        remed_defer = audit["remediations"]["defer_core_amr"]
        self.assertEqual(remed_defer["deferred_amr_id"], "AMR-L3")
        self.assertEqual(remed_defer["attempted_deferrals"], ["AMR-L3"])
        self.assertEqual(remed_defer["status"], "SOLVED")
        rem_missions = [x for x in audit_missions if x.amr_id != "AMR-L3"]
        rem_inst = MAPFInstance(
            audit_floor.to_grid(),
            starts=[x.start for x in rem_missions],
            goals=[x.goal for x in rem_missions],
        )
        defer_paths = _decode_paths([x.amr_id for x in rem_missions], remed_defer["paths"])
        ok_def, msg_def = verify_solution(
            rem_inst, defer_paths, objective="sol", expected_cost=remed_defer["cost"]
        )
        self.assertTrue(ok_def, msg_def)
        self.assertEqual(evaluate_solution_cost(rem_inst, defer_paths, "sol"), remed_defer["cost"])

    def test_multi_blocked_bay_scan_finds_later_resolving_bay(self) -> None:
        # First blocked bay (0, 5) is disconnected/non-resolving; second bay (0, 3) resolves deadlock.
        base_floor, base_missions = build_default_warehouse_scenarios(distractor_aisles=1)[
            "deadlock_audit"
        ]
        multi_bay_floor = WarehouseFloor(
            name="multi_blocked_bay_test",
            ascii_rows=base_floor.ascii_rows,
            passing_bays=base_floor.passing_bays,
            blocked_bays=((0, 5), (0, 3)),
        )
        audit = audit_and_remediate_warehouse_batch(
            multi_bay_floor, base_missions, compare_baselines=False
        )
        self.assertTrue(audit["certified_deadlock"])
        remed_open = audit["remediations"]["open_blocked_bay"]
        self.assertEqual(remed_open["attempted_bays"], [[0, 5], [0, 3]])
        self.assertEqual(remed_open["opened_bay"], [0, 3])
        self.assertEqual(remed_open["status"], "SOLVED")
        self.assertTrue(remed_open["verified"])

        reopened = multi_bay_floor.with_opened_bay((0, 3))
        inst = MAPFInstance(
            reopened.to_grid(),
            starts=[m.start for m in base_missions],
            goals=[m.goal for m in base_missions],
        )
        ok, msg = verify_solution(
            inst,
            _decode_paths([m.amr_id for m in base_missions], remed_open["paths"]),
            objective="sol",
            expected_cost=remed_open["cost"],
        )
        self.assertTrue(ok, msg)

        # When NO blocked bay resolves the deadlock, fallback returns first bay's NO_SOLUTION
        # while recording every attempted bay.
        unresolvable_bays_floor = WarehouseFloor(
            name="unresolvable_bays_test",
            ascii_rows=base_floor.ascii_rows,
            passing_bays=base_floor.passing_bays,
            blocked_bays=((0, 5), (0, 6)),
        )
        audit_none = audit_and_remediate_warehouse_batch(
            unresolvable_bays_floor, base_missions, compare_baselines=False
        )
        remed_none = audit_none["remediations"]["open_blocked_bay"]
        self.assertEqual(remed_none["attempted_bays"], [[0, 5], [0, 6]])
        self.assertEqual(remed_none["opened_bay"], [0, 5])
        self.assertEqual(remed_none["status"], "NO_SOLUTION")
        self.assertFalse(remed_none["verified"])

    def test_distractor_isolation_scales_and_solvable_or_node_limit_audits(self) -> None:
        # Scaling distractor aisles keeps deadlock core strictly size 3 with 0 coupled distractors.
        for k in (0, 5):
            floor, missions = build_default_warehouse_scenarios(distractor_aisles=k)["deadlock_audit"]
            res = audit_and_remediate_warehouse_batch(floor, missions, compare_baselines=False)
            self.assertTrue(res["certified_deadlock"])
            self.assertEqual(res["deadlock_core_size"], 3)
            self.assertEqual(res["stats"]["max_meta_agent_size"], 3)
            self.assertTrue(res["distractors_isolated"])
            self.assertEqual(len(res["distractor_amrs"]), k)
            _assert_meta_partition_singleton_isolation(
                self,
                res["meta_partition"],
                [m.amr_id for m in missions],
                [m.amr_id for m in missions if m.zone != "loading_aisle"],
            )

        # Auditing an already-solvable floor (including one that triggers CBS* merging) returns
        # SOLVED with distractors_isolated=None and empty distractor lists.
        solv_floor, solv_missions = build_default_warehouse_scenarios(distractor_aisles=2)[
            "solvable_dispatch"
        ]
        feasible_audit = audit_and_remediate_warehouse_batch(
            solv_floor, solv_missions, compare_baselines=False
        )
        self.assertEqual(feasible_audit["status"], "SOLVED")
        self.assertFalse(feasible_audit["certified_deadlock"])
        self.assertTrue(feasible_audit["solvable_verification"]["verified"])
        self.assertIsNone(feasible_audit["distractors_isolated"])
        self.assertEqual(feasible_audit["distractor_amrs"], [])
        self.assertEqual(feasible_audit["distractor_amrs_coupled"], [])
        self.assertIsNone(feasible_audit["remediations"]["open_blocked_bay"])
        self.assertIsNone(feasible_audit["remediations"]["defer_core_amr"])

        # Auditing under NODE_LIMIT (no certified deadlock core) must NOT report distractors_isolated=True.
        dead_floor, dead_missions = build_default_warehouse_scenarios(distractor_aisles=2)[
            "deadlock_audit"
        ]
        nl_audit = audit_and_remediate_warehouse_batch(
            dead_floor, dead_missions, max_expansions=2, compare_baselines=False
        )
        self.assertEqual(nl_audit["status"], "NODE_LIMIT")
        self.assertFalse(nl_audit["certified_deadlock"])
        self.assertIsNone(nl_audit["distractors_isolated"])
        self.assertEqual(nl_audit["distractor_amrs"], [])
        self.assertEqual(nl_audit["distractor_amrs_coupled"], [])
        self.assertIsNone(nl_audit["remediations"]["open_blocked_bay"])
        self.assertIsNone(nl_audit["remediations"]["defer_core_amr"])

    def test_defer_core_amr_scans_all_core_members_when_top_ranked_fails(self) -> None:
        # 4-agent T-aisle: CBS* returns core ['AMR-1', 'AMR-2', 'AMR-4']. Top-ranked lowest-priority
        # AMR-4 fails deferral (NO_SOLUTION), so scanning continues and resolves via AMR-2 (SOL=8).
        floor = WarehouseFloor("t_aisle_core_scan", ("##.###", "##...#", "##.###"))
        missions = (
            AMRMission("AMR-1", (1, 3), (1, 4), "t_aisle", priority=1),
            AMRMission("AMR-2", (1, 4), (1, 3), "t_aisle", priority=2),
            AMRMission("AMR-3", (0, 2), (2, 2), "t_aisle", priority=3),
            AMRMission("AMR-4", (2, 2), (0, 2), "t_aisle", priority=4),
        )
        audit = audit_and_remediate_warehouse_batch(floor, missions, compare_baselines=False)
        self.assertTrue(audit["certified_deadlock"])
        self.assertEqual(audit["deadlock_core_amrs"], ["AMR-1", "AMR-2", "AMR-4"])
        remed = audit["remediations"]["defer_core_amr"]
        self.assertEqual(remed["attempted_deferrals"], ["AMR-4", "AMR-2"])
        self.assertEqual(remed["deferred_amr_id"], "AMR-2")
        self.assertEqual(remed["status"], "SOLVED")
        self.assertEqual(remed["cost"], 8)
        self.assertTrue(remed["verified"])

        rem_missions = [m for m in missions if m.amr_id != "AMR-2"]
        rem_inst = MAPFInstance(
            floor.to_grid(),
            starts=[m.start for m in rem_missions],
            goals=[m.goal for m in rem_missions],
        )
        dec = _decode_paths([m.amr_id for m in rem_missions], remed["paths"])
        self.assertEqual(verify_solution(rem_inst, dec, objective="sol", expected_cost=8), (True, "ok"))
        self.assertEqual(evaluate_solution_cost(rem_inst, dec, "sol"), 8)

    def test_defer_core_amr_counter_lexicographic_priority_tiebreak_and_unresolvable(self) -> None:
        # 1. Counter-lexicographic priority: AMR-L1 has highest priority number (lowest operational
        #    priority=3) while lexicographically last AMR-L3 has priority=1. Must defer AMR-L1.
        base_floor, base_missions = build_default_warehouse_scenarios(distractor_aisles=0)[
            "deadlock_audit"
        ]
        inverted_priorities = {"AMR-L1": 3, "AMR-L2": 2, "AMR-L3": 1}
        inverted_missions = tuple(
            AMRMission(m.amr_id, m.start, m.goal, m.zone, priority=inverted_priorities[m.amr_id])
            for m in base_missions
        )
        inv_audit = audit_and_remediate_warehouse_batch(
            base_floor, inverted_missions, compare_baselines=False
        )
        self.assertTrue(inv_audit["certified_deadlock"])
        self.assertEqual(inv_audit["deadlock_core_amrs"], ["AMR-L1", "AMR-L2", "AMR-L3"])
        remed_inv = inv_audit["remediations"]["defer_core_amr"]
        self.assertEqual(remed_inv["deferred_amr_id"], "AMR-L1")
        self.assertEqual(remed_inv["attempted_deferrals"], ["AMR-L1"])
        self.assertEqual(remed_inv["status"], "SOLVED")
        self.assertTrue(remed_inv["verified"])
        rem_inv = [m for m in inverted_missions if m.amr_id != "AMR-L1"]
        rem_inv_inst = MAPFInstance(
            base_floor.to_grid(),
            starts=[m.start for m in rem_inv],
            goals=[m.goal for m in rem_inv],
        )
        inv_dec = _decode_paths([m.amr_id for m in rem_inv], remed_inv["paths"])
        self.assertEqual(
            verify_solution(rem_inv_inst, inv_dec, objective="sol", expected_cost=remed_inv["cost"]),
            (True, "ok"),
        )
        self.assertEqual(evaluate_solution_cost(rem_inv_inst, inv_dec, "sol"), remed_inv["cost"])

        # 2. Equal-priority tie-break: all core AMRs priority=2 -> descending amr_id picks AMR-L3.
        tied_missions = tuple(
            AMRMission(m.amr_id, m.start, m.goal, m.zone, priority=2) for m in base_missions
        )
        tied_audit = audit_and_remediate_warehouse_batch(
            base_floor, tied_missions, compare_baselines=False
        )
        remed_tied = tied_audit["remediations"]["defer_core_amr"]
        self.assertEqual(remed_tied["deferred_amr_id"], "AMR-L3")
        self.assertEqual(remed_tied["attempted_deferrals"], ["AMR-L3"])
        self.assertTrue(remed_tied["verified"])

        # 3. Unresolvable single-AMR deferral (two disjoint deadlocked corridors): fails closed
        #    while attempting every member of the detected deadlock core.
        dual_floor = WarehouseFloor("dual_dead_corridors", ("..#..",))
        dual_missions = (
            AMRMission("AMR-A", (0, 0), (0, 1), "west", priority=1),
            AMRMission("AMR-B", (0, 1), (0, 0), "west", priority=2),
            AMRMission("AMR-C", (0, 3), (0, 4), "east", priority=3),
            AMRMission("AMR-D", (0, 4), (0, 3), "east", priority=4),
        )
        dual_audit = audit_and_remediate_warehouse_batch(
            dual_floor, dual_missions, compare_baselines=False
        )
        self.assertTrue(dual_audit["certified_deadlock"])
        remed_dual = dual_audit["remediations"]["defer_core_amr"]
        self.assertEqual(remed_dual["status"], "NO_SOLUTION")
        self.assertFalse(remed_dual["verified"])
        self.assertEqual(set(remed_dual["attempted_deferrals"]), set(dual_audit["deadlock_core_amrs"]))

        # 4. High-priority-number background distractor AMR must NEVER be attempted during core deferral.
        bg_floor, bg_missions = build_default_warehouse_scenarios(distractor_aisles=1)[
            "deadlock_audit"
        ]
        high_prio_bg = tuple(
            AMRMission(m.amr_id, m.start, m.goal, m.zone, priority=99)
            if m.zone != "loading_aisle"
            else m
            for m in bg_missions
        )
        bg_audit = audit_and_remediate_warehouse_batch(
            bg_floor, high_prio_bg, compare_baselines=False
        )
        self.assertTrue(bg_audit["certified_deadlock"])
        self.assertEqual(bg_audit["remediations"]["defer_core_amr"]["attempted_deferrals"], ["AMR-L3"])
        self.assertEqual(bg_audit["remediations"]["defer_core_amr"]["deferred_amr_id"], "AMR-L3")
        self.assertTrue(bg_audit["remediations"]["defer_core_amr"]["verified"])


class TestFabOHTInterchange(unittest.TestCase):
    def test_default_workflow_pareto_objectives_slas_saturation_and_lot_split(self) -> None:
        out = run_fab_oht_interchange(background_bays=3, compare_baselines=True)
        self.assertEqual(out["slug"], "fab_oht_interchange")
        m = out["metrics"]

        self.assertTrue(m["interchange_sol_verified"])
        self.assertTrue(m["interchange_makespan_verified"])
        self.assertTrue(m["interchange_objectives_distinct"])
        self.assertEqual(m["interchange_sol_cost"], 24)
        self.assertEqual(m["interchange_sol_makespan_cost"], 9)
        self.assertEqual(m["interchange_makespan_cost"], 8)
        self.assertEqual(m["interchange_makespan_sol_cost"], 26)
        self.assertGreater(m["sol_bypasses_accepted"], 0)
        self.assertGreater(m["makespan_bypasses_accepted"], 0)
        self.assertGreater(m["sol_expansion_savings"], 0)
        self.assertGreater(m["makespan_expansion_savings"], 0)
        # Authentic fab SLA trade-off: MAKESPAN meets all 5/5 SLAs while SOL misses OHT-01's tight SLA=8.
        self.assertFalse(m["interchange_sol_all_slas_met"])
        self.assertEqual(m["interchange_sol_slas_met"], 4)
        self.assertTrue(m["interchange_makespan_all_slas_met"])
        self.assertEqual(m["interchange_makespan_slas_met"], 5)

        # Independently verify BOTH interchange_sol AND interchange_makespan serialized paths!
        scenarios = build_default_fab_scenarios(background_bays=3)
        inter_layout, inter_transfers = scenarios["bay_interchange"]
        inter_inst = MAPFInstance(
            inter_layout.to_grid(),
            starts=[t.start for t in inter_transfers],
            goals=[t.goal for t in inter_transfers],
        )
        inter_ids = [t.oht_id for t in inter_transfers]
        sol_res = out["result"]["interchange_sol"]
        ms_res = out["result"]["interchange_makespan"]
        self.assertNotEqual(sol_res["paths"], ms_res["paths"])

        sol_dec = _decode_paths(inter_ids, sol_res["paths"])
        ms_dec = _decode_paths(inter_ids, ms_res["paths"])
        ok_sol, msg_sol = verify_solution(inter_inst, sol_dec, objective="sol", expected_cost=24)
        ok_ms, msg_ms = verify_solution(inter_inst, ms_dec, objective="makespan", expected_cost=8)
        self.assertTrue(ok_sol, msg_sol)
        self.assertTrue(ok_ms, msg_ms)
        self.assertEqual(evaluate_solution_cost(inter_inst, sol_dec, "sol"), 24)
        self.assertEqual(evaluate_solution_cost(inter_inst, sol_dec, "makespan"), 9)
        self.assertEqual(evaluate_solution_cost(inter_inst, ms_dec, "makespan"), 8)
        self.assertEqual(evaluate_solution_cost(inter_inst, ms_dec, "sol"), 26)
        self.assertEqual(
            sum(1 for i, tr in enumerate(inter_transfers) if agent_makespan(ms_dec[i], tr.goal) <= tr.sla_steps),
            5,
        )
        # Verify exact worst_sla_margin and per-FOUP SLA report against decoded trajectories.
        self.assertEqual(sol_res["worst_sla_margin"], -1)
        self.assertEqual(ms_res["worst_sla_margin"], 0)
        for sched_res, dec_paths in ((sol_res, sol_dec), (ms_res, ms_dec)):
            report = sched_res["foup_sla_report"]
            self.assertEqual([r["oht_id"] for r in report], sorted(inter_ids))
            by_oht = {r["oht_id"]: r for r in report}
            for i, tr in enumerate(inter_transfers):
                exp_arr = int(agent_makespan(dec_paths[i], tr.goal))
                row = by_oht[tr.oht_id]
                self.assertEqual(row["arrival_steps"], exp_arr)
                self.assertEqual(row["sla_margin"], tr.sla_steps - exp_arr)
                self.assertEqual(row["sla_met"], exp_arr <= tr.sla_steps)

        # Closed-loop saturation deadlock certified with core size 3 and 0 background loops coupled.
        self.assertTrue(m["saturation_deadlock_certified"])
        self.assertEqual(m["saturation_core_size"], 3)
        self.assertEqual(m["saturation_max_meta_size"], 3)
        self.assertTrue(m["background_bays_isolated"])
        self.assertEqual(m["standard_cbs_saturation_status"], "NODE_LIMIT")
        self.assertTrue(m["lot_split_recovery_verified"])

        sat = out["result"]["saturation_audit"]
        self.assertEqual(sat["deadlock_core_ohts"], ["OHT-S1", "OHT-S2", "OHT-S3"])
        self.assertEqual(sat["background_ohts"], ["OHT-B1", "OHT-B2", "OHT-B3"])
        self.assertEqual(sat["background_ohts_coupled"], [])
        self.assertIn("OHT-S1", sat["diagnosis"])
        self.assertIn("OHT-S3", sat["diagnosis"])
        rec = sat["lot_split_recovery"]
        # True SLA slack deferral: OHT-S3 ((2,2)->(2,1), dist=1) has raw sla_steps=10 < 11 yet slack 9 > 8.
        self.assertEqual(rec["deferred_oht_id"], "OHT-S3")
        self.assertEqual(rec["deferred_lot_id"], "LOT-203")
        self.assertEqual(rec["attempted_deferrals"], ["OHT-S3"])
        self.assertEqual(rec["unconstrained_dist"], 1)
        self.assertEqual(rec["sla_slack"], 9)
        self.assertEqual(rec["active_ohts"], 5)

        # Independently verify meta_partition singleton isolation and recovered schedule via verify_solution.
        sat_layout, sat_transfers = scenarios["rail_saturation_audit"]
        _assert_meta_partition_singleton_isolation(
            self,
            sat["meta_partition"],
            [t.oht_id for t in sat_transfers],
            ["OHT-B1", "OHT-B2", "OHT-B3"],
        )
        active = [t for t in sat_transfers if t.oht_id != "OHT-S3"]
        rec_inst = MAPFInstance(
            sat_layout.to_grid(),
            starts=[t.start for t in active],
            goals=[t.goal for t in active],
        )
        rec_dec = _decode_paths([t.oht_id for t in active], rec["paths"])
        ok_rec, msg_rec = verify_solution(
            rec_inst, rec_dec, objective="sol", expected_cost=rec["cost"]
        )
        self.assertTrue(ok_rec, msg_rec)
        self.assertEqual(evaluate_solution_cost(rec_inst, rec_dec, "sol"), rec["cost"])

    def test_true_sla_slack_disagrees_with_raw_sla_steps_and_bay_zones_enforced(self) -> None:
        # Custom 5-cell cycle+spur where OHT-LONG has higher raw sla_steps=11 (dist=3 -> slack=8)
        # while lexicographically EARLIEST OHT-A0 has lower raw sla_steps=10 (dist=0 -> slack=10).
        # True slack MUST defer OHT-A0 (kills BOTH raw-SLA and zero-slack/lexicographic mutants!).
        layout = FabRailLayout(
            name="slack_regression_fab",
            ascii_rows=("...##", "..###"),
            bay_zones=("litho_spur",),
        )
        transfers = (
            FOUPTransfer("OHT-1", "L1", (0, 1), (0, 2), bay="litho_spur", sla_steps=8),
            FOUPTransfer("OHT-LONG", "L2", (0, 2), (1, 0), bay="litho_spur", sla_steps=11),
            FOUPTransfer("OHT-3", "L3", (0, 0), (0, 1), bay="litho_spur", sla_steps=8),
            FOUPTransfer("OHT-4", "L4", (1, 0), (0, 0), bay="litho_spur", sla_steps=8),
            FOUPTransfer("OHT-A0", "L5", (1, 1), (1, 1), bay="litho_spur", sla_steps=10),
        )
        res = audit_oht_rail_saturation(layout, transfers, compare_baselines=False)
        self.assertTrue(res["certified_deadlock"])
        rec = res["lot_split_recovery"]
        self.assertEqual(rec["deferred_oht_id"], "OHT-A0")
        self.assertEqual(rec["attempted_deferrals"], ["OHT-A0"])
        self.assertEqual(rec["unconstrained_dist"], 0)
        self.assertEqual(rec["sla_slack"], 10)
        self.assertTrue(rec["verified"])

        active_s = [t for t in transfers if t.oht_id != "OHT-A0"]
        s_inst = MAPFInstance(
            layout.to_grid(),
            starts=[t.start for t in active_s],
            goals=[t.goal for t in active_s],
        )
        s_dec = _decode_paths([t.oht_id for t in active_s], rec["paths"])
        self.assertEqual(
            verify_solution(s_inst, s_dec, objective="sol", expected_cost=rec["cost"]),
            (True, "ok"),
        )

        # Counter-lexicographic closed-loop rail: rename OHT-S3 -> OHT-A0 (earliest ID, raw sla=10,
        # dist=1 -> slack=9 > 8 for OHT-S1/S2). Real code defers OHT-A0; zero-slack mutant picks OHT-S2.
        sat_layout, sat_transfers = build_default_fab_scenarios(background_bays=0)[
            "rail_saturation_audit"
        ]
        counter_lex_sat = tuple(
            FOUPTransfer("OHT-A0", t.lot_id, t.start, t.goal, t.bay, t.sla_steps)
            if t.oht_id == "OHT-S3"
            else t
            for t in sat_transfers
        )
        cl_res = audit_oht_rail_saturation(sat_layout, counter_lex_sat, compare_baselines=False)
        self.assertTrue(cl_res["certified_deadlock"])
        self.assertEqual(cl_res["deadlock_core_ohts"], ["OHT-A0", "OHT-S1", "OHT-S2"])
        cl_rec = cl_res["lot_split_recovery"]
        self.assertEqual(cl_rec["deferred_oht_id"], "OHT-A0")
        self.assertEqual(cl_rec["attempted_deferrals"], ["OHT-A0"])
        self.assertEqual(cl_rec["unconstrained_dist"], 1)
        self.assertEqual(cl_rec["sla_slack"], 9)
        self.assertTrue(cl_rec["verified"])
        active_cl = [t for t in counter_lex_sat if t.oht_id != "OHT-A0"]
        cl_inst = MAPFInstance(
            sat_layout.to_grid(),
            starts=[t.start for t in active_cl],
            goals=[t.goal for t in active_cl],
        )
        cl_dec = _decode_paths([t.oht_id for t in active_cl], cl_rec["paths"])
        self.assertEqual(
            verify_solution(cl_inst, cl_dec, objective="sol", expected_cost=cl_rec["cost"]),
            (True, "ok"),
        )
        self.assertEqual(evaluate_solution_cost(cl_inst, cl_dec, "sol"), cl_rec["cost"])

        # Equal-slack tie-break: give OHT-A0 sla=9 (dist=1 -> slack=8) matching OHT-S1/OHT-S2 (slack=8)
        # so descending oht_id tie-breaker selects OHT-S2.
        tied_slack_sat = tuple(
            FOUPTransfer("OHT-A0", t.lot_id, t.start, t.goal, t.bay, sla_steps=9)
            if t.oht_id == "OHT-S3"
            else t
            for t in sat_transfers
        )
        tied_res = audit_oht_rail_saturation(sat_layout, tied_slack_sat, compare_baselines=False)
        self.assertEqual(tied_res["lot_split_recovery"]["deferred_oht_id"], "OHT-S2")
        self.assertEqual(tied_res["lot_split_recovery"]["sla_slack"], 8)
        self.assertTrue(tied_res["lot_split_recovery"]["verified"])

        # Enforcing FabRailLayout.bay_zones rejects undeclared transfer bays.
        bad_bay_transfers = (
            FOUPTransfer("OHT-X", "LX", (0, 0), (0, 1), bay="undeclared_zone", sla_steps=5),
        )
        with self.assertRaises(ValueError):
            schedule_oht_interchange(layout, bad_bay_transfers)
        with self.assertRaises(ValueError):
            audit_oht_rail_saturation(layout, bad_bay_transfers)

    def test_tight_sla_violation_detected_and_solvable_audit_stays_unrecovered(self) -> None:
        layout, transfers = build_default_fab_scenarios(background_bays=0)["bay_interchange"]
        tight = list(transfers)
        tight[0] = FOUPTransfer(
            "OHT-01", "LOT-101", (2, 0), (2, 8), bay="upper_litho_loop", sla_steps=1
        )
        sched = schedule_oht_interchange(layout, tight, objective="makespan")
        self.assertEqual(sched["status"], "SOLVED")
        self.assertTrue(sched["verification"]["verified"])
        self.assertFalse(sched["all_slas_met"])
        self.assertLess(sched["worst_sla_margin"], 0)
        self.assertEqual(sched["sla_met_count"], len(transfers) - 1)

        # Auditing a solvable layout (even with CBS* merges) reports SOLVED with isolated=None.
        feasible = audit_oht_rail_saturation(layout, transfers, compare_baselines=False)
        self.assertEqual(feasible["status"], "SOLVED")
        self.assertFalse(feasible["certified_deadlock"])
        self.assertTrue(feasible["solvable_verification"]["verified"])
        self.assertIsNone(feasible["background_bays_isolated"])
        self.assertEqual(feasible["background_ohts"], [])
        self.assertEqual(feasible["background_ohts_coupled"], [])
        self.assertIsNone(feasible["lot_split_recovery"])

        # Auditing under NODE_LIMIT returns background_bays_isolated=None and empty background lists.
        sat_layout, sat_transfers = build_default_fab_scenarios(background_bays=2)[
            "rail_saturation_audit"
        ]
        nl_audit = audit_oht_rail_saturation(
            sat_layout, sat_transfers, max_expansions=2, compare_baselines=False
        )
        self.assertEqual(nl_audit["status"], "NODE_LIMIT")
        self.assertFalse(nl_audit["certified_deadlock"])
        self.assertIsNone(nl_audit["background_bays_isolated"])
        self.assertEqual(nl_audit["background_ohts"], [])
        self.assertEqual(nl_audit["background_ohts_coupled"], [])
        self.assertIsNone(nl_audit["lot_split_recovery"])

    def test_lot_split_scans_core_members_and_reports_disconnected_oht_none_slack(self) -> None:
        # 1. 4-agent T-spur where top-slack OHT-4 fails deferral and next-ranked OHT-2 solves (SOL=8).
        t_layout = FabRailLayout("fab_t_spur_scan", ("##.###", "##...#", "##.###"), ("t_bay",))
        t_transfers = (
            FOUPTransfer("OHT-1", "L1", (1, 3), (1, 4), "t_bay", sla_steps=6),
            FOUPTransfer("OHT-2", "L2", (1, 4), (1, 3), "t_bay", sla_steps=8),
            FOUPTransfer("OHT-3", "L3", (0, 2), (2, 2), "t_bay", sla_steps=7),
            FOUPTransfer("OHT-4", "L4", (2, 2), (0, 2), "t_bay", sla_steps=12),
        )
        t_res = audit_oht_rail_saturation(t_layout, t_transfers, compare_baselines=False)
        self.assertTrue(t_res["certified_deadlock"])
        self.assertEqual(t_res["deadlock_core_ohts"], ["OHT-1", "OHT-2", "OHT-4"])
        rec = t_res["lot_split_recovery"]
        self.assertEqual(rec["attempted_deferrals"], ["OHT-4", "OHT-2"])
        self.assertEqual(rec["deferred_oht_id"], "OHT-2")
        self.assertEqual(rec["unconstrained_dist"], 1)
        self.assertEqual(rec["sla_slack"], 7)
        self.assertEqual(rec["status"], "SOLVED")
        self.assertEqual(rec["cost"], 8)
        self.assertTrue(rec["verified"])

        active_t = [t for t in t_transfers if t.oht_id != "OHT-2"]
        t_inst = MAPFInstance(
            t_layout.to_grid(),
            starts=[t.start for t in active_t],
            goals=[t.goal for t in active_t],
        )
        t_dec = _decode_paths([t.oht_id for t in active_t], rec["paths"])
        self.assertEqual(verify_solution(t_inst, t_dec, objective="sol", expected_cost=8), (True, "ok"))
        self.assertEqual(evaluate_solution_cost(t_inst, t_dec, "sol"), 8)

        # 2. Disconnected rail OHT must report unconstrained_dist=None and sla_slack=None (never 0).
        disc_layout = FabRailLayout("disconnected_fab", ("..#..",), ("bay_a",))
        disc_transfers = (
            FOUPTransfer("OHT-DISC", "L-DISC", (0, 0), (0, 4), "bay_a", sla_steps=10),
            FOUPTransfer("OHT-OK", "L-OK", (0, 4), (0, 3), "bay_a", sla_steps=6),
        )
        disc_res = audit_oht_rail_saturation(disc_layout, disc_transfers, compare_baselines=False)
        self.assertTrue(disc_res["certified_deadlock"])
        self.assertEqual(disc_res["deadlock_core_ohts"], ["OHT-DISC"])
        disc_rec = disc_res["lot_split_recovery"]
        self.assertEqual(disc_rec["deferred_oht_id"], "OHT-DISC")
        self.assertEqual(disc_rec["attempted_deferrals"], ["OHT-DISC"])
        self.assertIsNone(disc_rec["unconstrained_dist"])
        self.assertIsNone(disc_rec["sla_slack"])
        self.assertEqual(disc_rec["status"], "SOLVED")
        self.assertEqual(disc_rec["cost"], 1)
        self.assertTrue(disc_rec["verified"])
        ok_inst = MAPFInstance(disc_layout.to_grid(), starts=[(0, 4)], goals=[(0, 3)])
        ok_dec = _decode_paths(["OHT-OK"], disc_rec["paths"])
        self.assertEqual(verify_solution(ok_inst, ok_dec, objective="sol", expected_cost=1), (True, "ok"))

    def test_lot_split_restricts_deferral_to_deadlock_core_and_bypass_flag_symmetry(self) -> None:
        # 1. Background bay OHT with strictly higher SLA slack (20 - 2 = 18 > 9) must NEVER be
        #    attempted when deferring from the certified deadlock core.
        sat_layout, sat_transfers = build_default_fab_scenarios(background_bays=1)[
            "rail_saturation_audit"
        ]
        high_slack_bg = tuple(
            FOUPTransfer(t.oht_id, t.lot_id, t.start, t.goal, t.bay, sla_steps=20)
            if t.bay != "litho_closed_loop"
            else t
            for t in sat_transfers
        )
        bg_res = audit_oht_rail_saturation(sat_layout, high_slack_bg, compare_baselines=False)
        self.assertTrue(bg_res["certified_deadlock"])
        self.assertEqual(bg_res["deadlock_core_ohts"], ["OHT-S1", "OHT-S2", "OHT-S3"])
        bg_rec = bg_res["lot_split_recovery"]
        self.assertEqual(bg_rec["attempted_deferrals"], ["OHT-S3"])
        self.assertEqual(bg_rec["deferred_oht_id"], "OHT-S3")
        self.assertTrue(bg_rec["verified"])
        active_bg = [t for t in high_slack_bg if t.oht_id != "OHT-S3"]
        bg_inst = MAPFInstance(
            sat_layout.to_grid(),
            starts=[t.start for t in active_bg],
            goals=[t.goal for t in active_bg],
        )
        bg_dec = _decode_paths([t.oht_id for t in active_bg], bg_rec["paths"])
        self.assertEqual(
            verify_solution(bg_inst, bg_dec, objective="sol", expected_cost=bg_rec["cost"]),
            (True, "ok"),
        )

        # 2. Unresolvable dual-bay deadlock where non-core bay transfers have higher SLA slack:
        #    every attempted deferral and the fallback deferred_oht_id must stay inside deadlock_core.
        dual_layout = FabRailLayout("dual_fab_dead", ("..#..",), bay_zones=("west_bay", "east_bay"))
        dual_transfers = (
            FOUPTransfer("OHT-W1", "LW1", (0, 0), (0, 1), "west_bay", sla_steps=6),
            FOUPTransfer("OHT-W2", "LW2", (0, 1), (0, 0), "west_bay", sla_steps=6),
            FOUPTransfer("OHT-E1", "LE1", (0, 3), (0, 4), "east_bay", sla_steps=20),
            FOUPTransfer("OHT-E2", "LE2", (0, 4), (0, 3), "east_bay", sla_steps=20),
        )
        dual_res = audit_oht_rail_saturation(dual_layout, dual_transfers, compare_baselines=False)
        self.assertTrue(dual_res["certified_deadlock"])
        dual_rec = dual_res["lot_split_recovery"]
        self.assertEqual(dual_rec["status"], "NO_SOLUTION")
        self.assertFalse(dual_rec["verified"])
        self.assertEqual(set(dual_rec["attempted_deferrals"]), set(dual_res["deadlock_core_ohts"]))
        self.assertIn(dual_rec["deferred_oht_id"], dual_res["deadlock_core_ohts"])

        # 3. Symmetric use_bypass=False comparison in schedule_oht_interchange.
        inter_layout, inter_transfers = build_default_fab_scenarios(background_bays=0)[
            "bay_interchange"
        ]
        no_byp = schedule_oht_interchange(
            inter_layout,
            inter_transfers,
            objective="sol",
            use_bypass=False,
            compare_standard_cbs=True,
        )
        self.assertEqual(no_byp["status"], "SOLVED")
        self.assertFalse(no_byp["use_bypass"])
        self.assertEqual(no_byp["stats"]["bypasses_accepted"], 0)
        self.assertFalse(no_byp["standard_cbs_comparison"]["use_bypass"])
        self.assertTrue(no_byp["standard_cbs_comparison"]["exact_optimal_match"])


class TestHospitalCourierStaging(unittest.TestCase):
    def test_default_workflow_three_way_objectives_dock_yield_and_two_wave_staging(self) -> None:
        out = run_hospital_courier_staging(ward_wings=3, compare_baselines=True)
        self.assertEqual(out["slug"], "hospital_courier_staging")
        m = out["metrics"]

        # 1. Strict 3-way objective separation: SOL=24, SOC=26, MAKESPAN=7.
        self.assertTrue(m["all_three_objectives_verified"])
        self.assertTrue(m["objectives_strictly_separated"])
        self.assertEqual(m["optimal_sol_cost"], 24)
        self.assertEqual(m["optimal_soc_cost"], 26)
        self.assertEqual(m["optimal_makespan_cost"], 7)

        scenarios = build_default_hospital_scenarios(ward_wings=3)
        mo_layout, mo_orders = scenarios["multi_objective"]
        mo_inst = MAPFInstance(
            mo_layout.to_grid(),
            starts=[o.start for o in mo_orders],
            goals=[o.goal for o in mo_orders],
        )
        mo_ids = [o.courier_id for o in mo_orders]

        mo = out["result"]["multi_objective"]
        expected_mo_costs = {"sol": 24, "soc": 26, "makespan": 7}
        decoded_mo: dict[str, dict[int, tuple[tuple[int, int], ...]]] = {}
        for obj, exp_cost in expected_mo_costs.items():
            pol = mo["policies"][obj]
            self.assertTrue(pol["exact_standard_cbs_match"])
            dec = _decode_paths(mo_ids, pol["paths"])
            ok, msg = verify_solution(mo_inst, dec, objective=obj, expected_cost=exp_cost)  # type: ignore[arg-type]
            self.assertTrue(ok, f"Hospital multi_objective[{obj}] failed verify_solution: {msg}")
            self.assertIsNone(first_conflict(dec, mo_inst.num_agents))
            self.assertEqual(evaluate_solution_cost(mo_inst, dec, obj), exp_cost)  # type: ignore[arg-type]
            # Independently verify STAT arrival times & max_stat_arrival directly from decoded paths.
            exp_stat_arr = {
                o.courier_id: int(agent_makespan(dec[idx], o.goal))
                for idx, o in enumerate(mo_orders)
                if o.stat_priority
            }
            self.assertEqual(pol["stat_arrival_times"], exp_stat_arr)
            self.assertEqual(pol["max_stat_arrival"], max(exp_stat_arr.values()))
            decoded_mo[obj] = dec

        # Verify strict 3-way separation directly from decoded trajectories (not self-reported dicts!).
        self.assertLess(
            evaluate_solution_cost(mo_inst, decoded_mo["sol"], "sol"),
            evaluate_solution_cost(mo_inst, decoded_mo["soc"], "sol"),
        )
        self.assertLess(
            evaluate_solution_cost(mo_inst, decoded_mo["sol"], "sol"),
            evaluate_solution_cost(mo_inst, decoded_mo["makespan"], "sol"),
        )
        self.assertLess(
            evaluate_solution_cost(mo_inst, decoded_mo["soc"], "soc"),
            evaluate_solution_cost(mo_inst, decoded_mo["sol"], "soc"),
        )
        self.assertLess(
            evaluate_solution_cost(mo_inst, decoded_mo["soc"], "soc"),
            evaluate_solution_cost(mo_inst, decoded_mo["makespan"], "soc"),
        )
        self.assertLess(
            evaluate_solution_cost(mo_inst, decoded_mo["makespan"], "makespan"),
            evaluate_solution_cost(mo_inst, decoded_mo["sol"], "makespan"),
        )
        self.assertLess(
            evaluate_solution_cost(mo_inst, decoded_mo["makespan"], "makespan"),
            evaluate_solution_cost(mo_inst, decoded_mo["soc"], "makespan"),
        )

        # 2. SafeTerminal parked-dock dual step-off yield: independently verify BOTH paths_sol & paths_soc!
        self.assertTrue(m["dock_yield_verified"])
        self.assertEqual(m["dock_step_off_events"], 2)
        self.assertEqual(m["prioritized_dock_default_status"], "NO_SOLUTION")
        dock = out["result"]["dock_yield"]
        self.assertEqual(dock["sol_cost"], 18)
        self.assertEqual(dock["soc_cost"], 23)
        self.assertEqual(dock["dock_step_off_events"], {"CR-DOCK-01": 2})
        self.assertLess(
            dock["stats_sol"]["high_level_expansions"],
            dock["baselines"]["standard_cbs_sol"]["high_level_expansions"],
        )

        dock_layout, dock_orders = scenarios["dock_yield"]
        dock_inst = MAPFInstance(
            dock_layout.to_grid(),
            starts=[o.start for o in dock_orders],
            goals=[o.goal for o in dock_orders],
        )
        dock_ids = [o.courier_id for o in dock_orders]
        dock_sol_dec = _decode_paths(dock_ids, dock["paths_sol"])
        ok_dsol, msg_dsol = verify_solution(dock_inst, dock_sol_dec, objective="sol", expected_cost=18)
        self.assertTrue(ok_dsol, msg_dsol)
        self.assertEqual(evaluate_solution_cost(dock_inst, dock_sol_dec, "sol"), 18)
        dock_path_0 = dock_sol_dec[0]
        actual_step_offs = sum(
            1
            for t in range(len(dock_path_0) - 1)
            if dock_path_0[t] == dock_orders[0].goal and dock_path_0[t + 1] != dock_orders[0].goal
        )
        self.assertEqual(actual_step_offs, 2)

        dock_soc_dec = _decode_paths(dock_ids, dock["paths_soc"])
        ok_dsoc, msg_dsoc = verify_solution(dock_inst, dock_soc_dec, objective="soc", expected_cost=23)
        self.assertTrue(ok_dsoc, msg_dsoc)
        self.assertEqual(evaluate_solution_cost(dock_inst, dock_soc_dec, "soc"), 23)

        # 3. Sterile airlock deadlock & minimal two-wave staging: independently verify BOTH waves!
        self.assertTrue(m["airlock_deadlock_certified"])
        self.assertEqual(m["airlock_core_size"], 3)
        self.assertEqual(m["airlock_max_meta_size"], 3)
        self.assertTrue(m["ward_wings_isolated"])
        self.assertEqual(m["standard_cbs_airlock_status"], "NODE_LIMIT")
        self.assertTrue(m["two_wave_staging_verified"])
        self.assertEqual(m["wave1_couriers"], 6)
        self.assertEqual(m["wave2_couriers"], 1)

        air = out["result"]["airlock_staging"]
        self.assertEqual(air["deadlock_core_couriers"], ["CR-AIR-E", "CR-AIR-S", "CR-AIR-V"])
        self.assertEqual(air["ward_couriers_coupled"], [])
        self.assertIn("CR-AIR-E", air["diagnosis"])
        self.assertIn("CR-AIR-V", air["diagnosis"])

        air_layout, air_orders = scenarios["airlock_staging"]
        _assert_meta_partition_singleton_isolation(
            self,
            air["meta_partition"],
            [o.courier_id for o in air_orders],
            ["CR-WARD-1", "CR-WARD-2", "CR-WARD-3"],
        )
        order_by_id = {o.courier_id: o for o in air_orders}
        two_wave = air["two_wave_staging"]
        self.assertEqual(
            two_wave["inter_wave_assumption"],
            "Wave 2 begins after all Wave 1 couriers finish and vacate the airlock",
        )
        self.assertTrue(two_wave["all_independent_wards_in_wave1"])
        w1_ids = list(two_wave["wave1"]["courier_ids"])
        w2_ids = list(two_wave["wave2"]["courier_ids"])
        # Non-STAT courier CR-AIR-E is selected for Wave 2 while all STAT couriers & wards stay in Wave 1.
        self.assertEqual(w2_ids, ["CR-AIR-E"])
        self.assertEqual(len(set(w1_ids)), len(w1_ids))
        self.assertEqual(len(set(w2_ids)), len(w2_ids))
        self.assertTrue(set(w1_ids).isdisjoint(set(w2_ids)))
        self.assertEqual(set(w1_ids) | set(w2_ids), set(order_by_id))
        for order in air_orders:
            if order.stat_priority:
                self.assertIn(order.courier_id, w1_ids)
        for cid in w2_ids:
            self.assertFalse(order_by_id[cid].stat_priority)

        for wave_name, wave_ids, wave_payload in (
            ("wave1", w1_ids, two_wave["wave1"]),
            ("wave2", w2_ids, two_wave["wave2"]),
        ):
            w_inst = MAPFInstance(
                air_layout.to_grid(),
                starts=[order_by_id[cid].start for cid in wave_ids],
                goals=[order_by_id[cid].goal for cid in wave_ids],
            )
            w_dec = _decode_paths(wave_ids, wave_payload["paths"])
            ok_w, msg_w = verify_solution(
                w_inst, w_dec, objective="sol", expected_cost=wave_payload["cost"]
            )
            self.assertTrue(ok_w, f"Hospital {wave_name} failed verify_solution: {msg_w}")
            self.assertIsNone(first_conflict(w_dec, w_inst.num_agents))
            self.assertEqual(evaluate_solution_cost(w_inst, w_dec, "sol"), wave_payload["cost"])

    def test_solvable_airlock_runs_in_single_wave_without_staging(self) -> None:
        scenarios = build_default_hospital_scenarios(ward_wings=1)
        layout, orders = scenarios["airlock_staging"]
        feasible_orders = [o for o in orders if o.courier_id != "CR-AIR-E"]
        res = stage_airlock_waves(layout, feasible_orders, compare_baselines=False)
        self.assertEqual(res["single_wave_status"], "SOLVED")
        self.assertFalse(res["certified_deadlock"])
        self.assertTrue(res["single_wave_verification"]["verified"])
        self.assertIsNone(res["ward_wings_isolated"])
        self.assertEqual(res["independent_ward_couriers"], [])
        self.assertEqual(res["ward_couriers_coupled"], [])
        self.assertIsNone(res["two_wave_staging"])

        # Decode and independently verify single_wave_paths directly via verify_solution (kills path mutants).
        inst = MAPFInstance(
            layout.to_grid(),
            starts=[o.start for o in feasible_orders],
            goals=[o.goal for o in feasible_orders],
        )
        decoded = _decode_paths([o.courier_id for o in feasible_orders], res["single_wave_paths"])
        self.assertEqual(
            verify_solution(inst, decoded, objective="sol", expected_cost=res["single_wave_cost"]),
            (True, "ok"),
        )
        self.assertIsNone(first_conflict(decoded, inst.num_agents))
        self.assertEqual(evaluate_solution_cost(inst, decoded, "sol"), res["single_wave_cost"])

        # Also verify solvable audit with CBS* merges (dock_yield) and NODE_LIMIT audit return isolated=None.
        dock_layout, dock_orders = scenarios["dock_yield"]
        dock_audit = stage_airlock_waves(dock_layout, dock_orders, compare_baselines=False)
        self.assertEqual(dock_audit["single_wave_status"], "SOLVED")
        self.assertIsNone(dock_audit["ward_wings_isolated"])
        self.assertEqual(dock_audit["independent_ward_couriers"], [])
        self.assertEqual(dock_audit["ward_couriers_coupled"], [])
        dock_inst = MAPFInstance(
            dock_layout.to_grid(),
            starts=[o.start for o in dock_orders],
            goals=[o.goal for o in dock_orders],
        )
        dock_dec = _decode_paths([o.courier_id for o in dock_orders], dock_audit["single_wave_paths"])
        self.assertEqual(
            verify_solution(
                dock_inst, dock_dec, objective="sol", expected_cost=dock_audit["single_wave_cost"]
            ),
            (True, "ok"),
        )

        nl_air = stage_airlock_waves(layout, orders, max_expansions=2, compare_baselines=False)
        self.assertEqual(nl_air["single_wave_status"], "NODE_LIMIT")
        self.assertFalse(nl_air["certified_deadlock"])
        self.assertIsNone(nl_air["ward_wings_isolated"])
        self.assertEqual(nl_air["independent_ward_couriers"], [])
        self.assertEqual(nl_air["ward_couriers_coupled"], [])
        self.assertIsNone(nl_air["two_wave_staging"])

    def test_stage_airlock_waves_finds_minimal_non_prefix_subsets(self) -> None:
        # 1. 3-courier corridor non-prefix trap: core is ['CR-0', 'CR-2']; deferring only prefix
        #    'CR-0' leaves CR-1 & CR-2 deadlocked, while deferring 'CR-2' resolves in 2 waves.
        corr_layout = HospitalWingLayout("corridor_non_prefix", ("....",))
        corr_orders = (
            CourierOrder("CR-0", "O0", (0, 2), (0, 3), "corridor", stat_priority=False),
            CourierOrder("CR-1", "O1", (0, 0), (0, 1), "corridor", stat_priority=True),
            CourierOrder("CR-2", "O2", (0, 3), (0, 0), "corridor", stat_priority=False),
        )
        corr_res = stage_airlock_waves(corr_layout, corr_orders, compare_baselines=False)
        self.assertTrue(corr_res["certified_deadlock"])
        self.assertEqual(corr_res["deadlock_core_couriers"], ["CR-0", "CR-2"])
        tw = corr_res["two_wave_staging"]
        self.assertIsNotNone(tw)
        self.assertTrue(tw["both_waves_verified"])
        self.assertEqual(tw["wave1"]["courier_ids"], ["CR-0", "CR-1"])
        self.assertEqual(tw["wave2"]["courier_ids"], ["CR-2"])
        corr_by_id = {o.courier_id: o for o in corr_orders}
        for wkey in ("wave1", "wave2"):
            wids = tw[wkey]["courier_ids"]
            w_inst = MAPFInstance(
                corr_layout.to_grid(),
                starts=[corr_by_id[c].start for c in wids],
                goals=[corr_by_id[c].goal for c in wids],
            )
            w_dec = _decode_paths(wids, tw[wkey]["paths"])
            self.assertEqual(
                verify_solution(w_inst, w_dec, objective="sol", expected_cost=tw[wkey]["cost"]),
                (True, "ok"),
            )

        # 2. Default T-airlock with 2 non-STAT core couriers (CR-AIR-A & CR-AIR-E): Wave 2 MUST
        #    have minimal cardinality 1 (['CR-AIR-E']), never 2.
        air_layout, air_orders = build_default_hospital_scenarios(ward_wings=0)["airlock_staging"]
        two_nonstat_orders = tuple(
            CourierOrder("CR-AIR-A", o.order_id, o.start, o.goal, o.ward, stat_priority=False)
            if o.courier_id == "CR-AIR-S"
            else o
            for o in air_orders
        )
        res_2nonstat = stage_airlock_waves(air_layout, two_nonstat_orders, compare_baselines=False)
        self.assertTrue(res_2nonstat["certified_deadlock"])
        tw2 = res_2nonstat["two_wave_staging"]
        self.assertIsNotNone(tw2)
        self.assertEqual(len(tw2["wave2"]["courier_ids"]), 1)
        self.assertEqual(tw2["wave2"]["courier_ids"], ["CR-AIR-E"])
        self.assertEqual(tw2["wave1"]["courier_ids"], ["CR-AIR-A", "CR-AIR-N", "CR-AIR-V"])
        by_id2 = {o.courier_id: o for o in two_nonstat_orders}
        for wkey in ("wave1", "wave2"):
            wids = tw2[wkey]["courier_ids"]
            w_inst = MAPFInstance(
                air_layout.to_grid(),
                starts=[by_id2[c].start for c in wids],
                goals=[by_id2[c].goal for c in wids],
            )
            w_dec = _decode_paths(wids, tw2[wkey]["paths"])
            self.assertEqual(
                verify_solution(w_inst, w_dec, objective="sol", expected_cost=tw2[wkey]["cost"]),
                (True, "ok"),
            )

        # 3. Default T-airlock with only CR-AIR-S non-STAT and CR-AIR-E/V STAT: deferring CR-AIR-S
        #    fails, so minimal cardinality-1 search defers ['CR-AIR-E'] (not 2 couriers).
        s_nonstat_orders = tuple(
            CourierOrder(
                o.courier_id,
                o.order_id,
                o.start,
                o.goal,
                o.ward,
                stat_priority=(o.courier_id != "CR-AIR-S"),
            )
            for o in air_orders
        )
        res_s = stage_airlock_waves(air_layout, s_nonstat_orders, compare_baselines=False)
        self.assertTrue(res_s["certified_deadlock"])
        tw3 = res_s["two_wave_staging"]
        self.assertIsNotNone(tw3)
        self.assertEqual(len(tw3["wave2"]["courier_ids"]), 1)
        self.assertEqual(tw3["wave2"]["courier_ids"], ["CR-AIR-E"])
        self.assertEqual(tw3["wave1"]["courier_ids"], ["CR-AIR-N", "CR-AIR-S", "CR-AIR-V"])

    def test_stage_airlock_waves_counter_lexicographic_stat_priority_and_multi_core_peeling(self) -> None:
        # 1. Counter-lexicographic STAT priority on T-airlock: both CR-AIR-E and CR-AIR-V
        #    individually resolve the deadlock. Lexicographically earlier CR-AIR-E is STAT=True,
        #    while later CR-AIR-V is STAT=False. Real code MUST defer CR-AIR-V (keeping STAT
        #    CR-AIR-E in Wave 1), killing mutants that zero out stat_priority ranking.
        air_layout, air_orders = build_default_hospital_scenarios(ward_wings=0)["airlock_staging"]
        flipped_stat_orders = tuple(
            CourierOrder(
                o.courier_id,
                o.order_id,
                o.start,
                o.goal,
                o.ward,
                stat_priority=(o.courier_id != "CR-AIR-V"),
            )
            for o in air_orders
        )
        res_flip = stage_airlock_waves(air_layout, flipped_stat_orders, compare_baselines=False)
        self.assertTrue(res_flip["certified_deadlock"])
        self.assertEqual(res_flip["deadlock_core_couriers"], ["CR-AIR-E", "CR-AIR-S", "CR-AIR-V"])
        tw_flip = res_flip["two_wave_staging"]
        self.assertIsNotNone(tw_flip)
        self.assertTrue(tw_flip["both_waves_verified"])
        self.assertEqual(tw_flip["wave2"]["courier_ids"], ["CR-AIR-V"])
        self.assertEqual(tw_flip["wave1"]["courier_ids"], ["CR-AIR-E", "CR-AIR-N", "CR-AIR-S"])
        flip_by_id = {o.courier_id: o for o in flipped_stat_orders}
        for wkey in ("wave1", "wave2"):
            wids = tw_flip[wkey]["courier_ids"]
            w_inst = MAPFInstance(
                air_layout.to_grid(),
                starts=[flip_by_id[c].start for c in wids],
                goals=[flip_by_id[c].goal for c in wids],
            )
            w_dec = _decode_paths(wids, tw_flip[wkey]["paths"])
            self.assertEqual(
                verify_solution(w_inst, w_dec, objective="sol", expected_cost=tw_flip[wkey]["cost"]),
                (True, "ok"),
            )
            self.assertIsNone(first_conflict(w_dec, w_inst.num_agents))
            self.assertEqual(evaluate_solution_cost(w_inst, w_dec, "sol"), tw_flip[wkey]["cost"])

        # 2. Multi-core corridor iterative core-peeling: 4 couriers in a 4-cell corridor form
        #    two overlapping minimal deadlock cores; single-core subset search fails, while
        #    best-first core-peeling finds a verified minimal 2+2 staging preserving STAT couriers.
        mc_layout = HospitalWingLayout("multi_core_corridor", ("....",))
        mc_orders = (
            CourierOrder("C1", "OM1", (0, 0), (0, 2), "corridor", stat_priority=True),
            CourierOrder("C2", "OM2", (0, 1), (0, 3), "corridor", stat_priority=True),
            CourierOrder("C3", "OM3", (0, 2), (0, 0), "corridor", stat_priority=False),
            CourierOrder("C4", "OM4", (0, 3), (0, 1), "corridor", stat_priority=False),
        )
        mc_res = stage_airlock_waves(mc_layout, mc_orders, compare_baselines=False)
        self.assertTrue(mc_res["certified_deadlock"])
        tw_mc = mc_res["two_wave_staging"]
        self.assertIsNotNone(tw_mc)
        self.assertTrue(tw_mc["both_waves_verified"])
        self.assertEqual(tw_mc["wave1"]["courier_ids"], ["C1", "C2"])
        self.assertEqual(tw_mc["wave2"]["courier_ids"], ["C3", "C4"])
        mc_by_id = {o.courier_id: o for o in mc_orders}
        for wkey in ("wave1", "wave2"):
            wids = tw_mc[wkey]["courier_ids"]
            w_inst = MAPFInstance(
                mc_layout.to_grid(),
                starts=[mc_by_id[c].start for c in wids],
                goals=[mc_by_id[c].goal for c in wids],
            )
            w_dec = _decode_paths(wids, tw_mc[wkey]["paths"])
            self.assertEqual(
                verify_solution(w_inst, w_dec, objective="sol", expected_cost=tw_mc[wkey]["cost"]),
                (True, "ok"),
            )
            self.assertIsNone(first_conflict(w_dec, w_inst.num_agents))
            self.assertEqual(evaluate_solution_cost(w_inst, w_dec, "sol"), tw_mc[wkey]["cost"])

        # 3. Counter-lexicographic multi-core STAT preservation: C3 & C4 STAT=True, C1 & C2 STAT=False
        #    -> must keep STAT C3 & C4 in Wave 1 and defer non-STAT C1 & C2 to Wave 2.
        mc_flip_orders = (
            CourierOrder("C1", "OM1", (0, 0), (0, 2), "corridor", stat_priority=False),
            CourierOrder("C2", "OM2", (0, 1), (0, 3), "corridor", stat_priority=False),
            CourierOrder("C3", "OM3", (0, 2), (0, 0), "corridor", stat_priority=True),
            CourierOrder("C4", "OM4", (0, 3), (0, 1), "corridor", stat_priority=True),
        )
        mc_flip_res = stage_airlock_waves(mc_layout, mc_flip_orders, compare_baselines=False)
        tw_mc_flip = mc_flip_res["two_wave_staging"]
        self.assertIsNotNone(tw_mc_flip)
        self.assertTrue(tw_mc_flip["both_waves_verified"])
        self.assertEqual(tw_mc_flip["wave1"]["courier_ids"], ["C3", "C4"])
        self.assertEqual(tw_mc_flip["wave2"]["courier_ids"], ["C1", "C2"])

        # 4. Cardinality strictly precedes STAT-deferral count: 3-courier corridor where deferring
        #    single STAT courier CR-2 solves in cardinality 1, while deferring non-STAT couriers
        #    requires cardinality 2 (['CR-0', 'CR-1']). Kills mutants swapping (cardinality, stat_cnt).
        card_layout = HospitalWingLayout("card_vs_stat_corridor", ("....",))
        card_orders = (
            CourierOrder("CR-0", "OC0", (0, 2), (0, 3), "corridor", stat_priority=False),
            CourierOrder("CR-1", "OC1", (0, 0), (0, 1), "corridor", stat_priority=False),
            CourierOrder("CR-2", "OC2", (0, 3), (0, 0), "corridor", stat_priority=True),
        )
        card_res = stage_airlock_waves(card_layout, card_orders, compare_baselines=False)
        self.assertTrue(card_res["certified_deadlock"])
        self.assertFalse(card_res["two_wave_search_truncated"])
        tw_card = card_res["two_wave_staging"]
        self.assertIsNotNone(tw_card)
        self.assertTrue(tw_card["both_waves_verified"])
        self.assertEqual(tw_card["wave2"]["courier_ids"], ["CR-2"])
        self.assertEqual(tw_card["wave1"]["courier_ids"], ["CR-0", "CR-1"])
        card_by_id = {o.courier_id: o for o in card_orders}
        for wkey in ("wave1", "wave2"):
            wids = tw_card[wkey]["courier_ids"]
            w_inst = MAPFInstance(
                card_layout.to_grid(),
                starts=[card_by_id[c].start for c in wids],
                goals=[card_by_id[c].goal for c in wids],
            )
            w_dec = _decode_paths(wids, tw_card[wkey]["paths"])
            self.assertEqual(
                verify_solution(w_inst, w_dec, objective="sol", expected_cost=tw_card[wkey]["cost"]),
                (True, "ok"),
            )
            self.assertIsNone(first_conflict(w_dec, w_inst.num_agents))
            self.assertEqual(evaluate_solution_cost(w_inst, w_dec, "sol"), tw_card[wkey]["cost"])

        # 5. Distinguish candidate-cap truncation (two_wave_search_truncated=True) from proven
        #    2-wave infeasibility (two_wave_search_truncated=False).
        trunc_res = stage_airlock_waves(
            mc_layout, mc_orders, compare_baselines=False, max_wave_candidates=1
        )
        self.assertTrue(trunc_res["certified_deadlock"])
        self.assertIsNone(trunc_res["two_wave_staging"])
        self.assertTrue(trunc_res["two_wave_search_truncated"])

        infeas_layout = HospitalWingLayout("three_line_no_two_wave", ("...",))
        infeas_orders = (
            CourierOrder("X1", "OX1", (0, 0), (0, 2), "corridor", stat_priority=False),
            CourierOrder("X2", "OX2", (0, 1), (0, 1), "corridor", stat_priority=False),
            CourierOrder("X3", "OX3", (0, 2), (0, 0), "corridor", stat_priority=False),
        )
        infeas_res = stage_airlock_waves(infeas_layout, infeas_orders, compare_baselines=False)
        self.assertTrue(infeas_res["certified_deadlock"])
        self.assertIsNone(infeas_res["two_wave_staging"])
        self.assertFalse(infeas_res["two_wave_search_truncated"])

        # 6. Equal-cardinality, equal-STAT lexicographic tie-break: both CR-AIR-E and CR-AIR-V
        #    are non-STAT and individually resolve -> ascending sorted ID picks ['CR-AIR-E'].
        both_nonstat_orders = tuple(
            CourierOrder(
                o.courier_id,
                o.order_id,
                o.start,
                o.goal,
                o.ward,
                stat_priority=(o.courier_id not in ("CR-AIR-E", "CR-AIR-V")),
            )
            for o in air_orders
        )
        tie_res = stage_airlock_waves(air_layout, both_nonstat_orders, compare_baselines=False)
        self.assertIsNotNone(tie_res["two_wave_staging"])
        self.assertEqual(tie_res["two_wave_staging"]["wave2"]["courier_ids"], ["CR-AIR-E"])

        # 7. Sub-wave NODE_LIMIT sets two_wave_search_truncated=True (distinguishing cap exhaustion
        #    on Wave 1 from proven 2-wave infeasibility).
        mixed_layout = HospitalWingLayout(
            "mixed_subsolve_limit",
            (
                "..#####",
                "#######",
                ".......",
                "###.###",
                "###.###",
            ),
        )
        mixed_orders = (
            CourierOrder("SW-1", "OS1", (0, 0), (0, 1), "swap_airlock", stat_priority=True),
            CourierOrder("SW-2", "OS2", (0, 1), (0, 0), "swap_airlock", stat_priority=False),
            CourierOrder("NA-1", "ON1", (2, 2), (2, 3), "narrow_ward", stat_priority=False),
            CourierOrder("NA-2", "ON2", (2, 0), (2, 6), "narrow_ward", stat_priority=False),
            CourierOrder("NA-3", "ON3", (2, 6), (2, 0), "narrow_ward", stat_priority=False),
        )
        lim_res = stage_airlock_waves(
            mixed_layout, mixed_orders, max_expansions=30, compare_baselines=False
        )
        self.assertTrue(lim_res["certified_deadlock"])
        self.assertIsNone(lim_res["two_wave_staging"])
        self.assertTrue(lim_res["two_wave_search_truncated"])

        full_mixed = stage_airlock_waves(
            mixed_layout, mixed_orders, max_expansions=500, compare_baselines=False
        )
        self.assertTrue(full_mixed["certified_deadlock"])
        self.assertFalse(full_mixed["two_wave_search_truncated"])
        self.assertIsNotNone(full_mixed["two_wave_staging"])
        self.assertTrue(full_mixed["two_wave_staging"]["both_waves_verified"])
        self.assertEqual(full_mixed["two_wave_staging"]["wave2"]["courier_ids"], ["SW-2"])

    def test_stage_airlock_waves_restricts_seed_and_residual_peeling_to_deadlock_cores(self) -> None:
        # 1. Seed filter: an independent non-STAT ward courier sorting lexicographically BEFORE
        #    all airlock core IDs ('CR-AAA-WARD' < 'CR-AIR-E') must NEVER be popped under
        #    max_wave_candidates=1; real code immediately defers 'CR-AIR-E' and keeps CR-AAA-WARD in Wave 1.
        air_layout, air_orders = build_default_hospital_scenarios(ward_wings=1)["airlock_staging"]
        early_ward_orders = tuple(
            CourierOrder("CR-AAA-WARD", o.order_id, o.start, o.goal, o.ward, stat_priority=False)
            if o.courier_id == "CR-WARD-1"
            else o
            for o in air_orders
        )
        seed_res = stage_airlock_waves(
            air_layout, early_ward_orders, compare_baselines=False, max_wave_candidates=1
        )
        self.assertTrue(seed_res["certified_deadlock"])
        self.assertEqual(seed_res["deadlock_core_couriers"], ["CR-AIR-E", "CR-AIR-S", "CR-AIR-V"])
        self.assertFalse(seed_res["two_wave_search_truncated"])
        tw_seed = seed_res["two_wave_staging"]
        self.assertIsNotNone(tw_seed)
        self.assertTrue(tw_seed["both_waves_verified"])
        self.assertEqual(tw_seed["wave2"]["courier_ids"], ["CR-AIR-E"])
        self.assertIn("CR-AAA-WARD", tw_seed["wave1"]["courier_ids"])
        seed_by_id = {o.courier_id: o for o in early_ward_orders}
        for wkey in ("wave1", "wave2"):
            wids = tw_seed[wkey]["courier_ids"]
            w_inst = MAPFInstance(
                air_layout.to_grid(),
                starts=[seed_by_id[c].start for c in wids],
                goals=[seed_by_id[c].goal for c in wids],
            )
            w_dec = _decode_paths(wids, tw_seed[wkey]["paths"])
            self.assertEqual(
                verify_solution(w_inst, w_dec, objective="sol", expected_cost=tw_seed[wkey]["cost"]),
                (True, "ok"),
            )

        # 2. Residual-core peeling filter: multi-core 4-courier corridor paired with an independent
        #    non-STAT ward courier 'A-WARD' sorting lexicographically before 'C1'..'C4'. Under
        #    max_wave_candidates=3, real code only branches on residual deadlock cores and finds
        #    wave2=['C3', 'C4'] on the 3rd pop, whereas branching on all w1_ids wastes pop 3 on ('A-WARD', 'C3').
        rc_layout = HospitalWingLayout("residual_core_filter_test", ("....", "####", "...."))
        rc_orders = (
            CourierOrder("A-WARD", "OW1", (2, 0), (2, 3), "ward_wing_1", stat_priority=False),
            CourierOrder("C1", "OM1", (0, 0), (0, 2), "corridor", stat_priority=True),
            CourierOrder("C2", "OM2", (0, 1), (0, 3), "corridor", stat_priority=True),
            CourierOrder("C3", "OM3", (0, 2), (0, 0), "corridor", stat_priority=False),
            CourierOrder("C4", "OM4", (0, 3), (0, 1), "corridor", stat_priority=False),
        )
        rc_res = stage_airlock_waves(
            rc_layout, rc_orders, compare_baselines=False, max_wave_candidates=3
        )
        self.assertTrue(rc_res["certified_deadlock"])
        self.assertFalse(rc_res["two_wave_search_truncated"])
        tw_rc = rc_res["two_wave_staging"]
        self.assertIsNotNone(tw_rc)
        self.assertTrue(tw_rc["both_waves_verified"])
        self.assertEqual(tw_rc["wave2"]["courier_ids"], ["C3", "C4"])
        self.assertEqual(tw_rc["wave1"]["courier_ids"], ["A-WARD", "C1", "C2"])
        self.assertTrue(tw_rc["all_independent_wards_in_wave1"])
        rc_by_id = {o.courier_id: o for o in rc_orders}
        for wkey in ("wave1", "wave2"):
            wids = tw_rc[wkey]["courier_ids"]
            w_inst = MAPFInstance(
                rc_layout.to_grid(),
                starts=[rc_by_id[c].start for c in wids],
                goals=[rc_by_id[c].goal for c in wids],
            )
            w_dec = _decode_paths(wids, tw_rc[wkey]["paths"])
            self.assertEqual(
                verify_solution(w_inst, w_dec, objective="sol", expected_cost=tw_rc[wkey]["cost"]),
                (True, "ok"),
            )

    def test_zone_isolation_flags_detect_coupled_outside_agents_across_all_three_use_cases(self) -> None:
        # Kills hardcoded `*_isolated = True` mutants across Warehouse, Fab, and Hospital audits.
        orig_solve = CBSStarSolver.solve

        def _couple_last_agent(self_solver: CBSStarSolver, inst: MAPFInstance) -> SolveResult:
            res = orig_solve(self_solver, inst)
            if res.status == "NO_SOLUTION" and res.deadlock_core is not None and inst.num_agents > len(res.deadlock_core):
                last_idx = inst.num_agents - 1
                merged = tuple(sorted(set(res.deadlock_core) | {last_idx}))
                rest = tuple((i,) for i in range(inst.num_agents) if i not in merged)
                return SolveResult(
                    status="NO_SOLUTION",
                    paths=None,
                    cost=None,
                    objective=res.objective,
                    meta_partition=(merged,) + rest,
                    deadlock_core=res.deadlock_core,
                    stats=res.stats,
                    reason="mutant_coupled_outside_agent",
                )
            return res

        wh_floor, wh_missions = build_default_warehouse_scenarios(distractor_aisles=1)["deadlock_audit"]
        fab_layout, fab_transfers = build_default_fab_scenarios(background_bays=1)["rail_saturation_audit"]
        air_layout, air_orders = build_default_hospital_scenarios(ward_wings=1)["airlock_staging"]

        with mock.patch.object(CBSStarSolver, "solve", _couple_last_agent):
            wh_res = audit_and_remediate_warehouse_batch(wh_floor, wh_missions, compare_baselines=False)
            fab_res = audit_oht_rail_saturation(fab_layout, fab_transfers, compare_baselines=False)
            air_res = stage_airlock_waves(air_layout, air_orders, compare_baselines=False)

        self.assertFalse(wh_res["distractors_isolated"])
        self.assertEqual(wh_res["distractor_amrs_coupled"], ["AMR-P1"])
        self.assertFalse(fab_res["background_bays_isolated"])
        self.assertEqual(fab_res["background_ohts_coupled"], ["OHT-B1"])
        self.assertFalse(air_res["ward_wings_isolated"])
        self.assertEqual(air_res["ward_couriers_coupled"], ["CR-WARD-1"])

    def test_seeded_prioritized_sweep_exhausts_all_distinct_focus_permutations(self) -> None:
        solv_floor, solv_missions = build_default_warehouse_scenarios(distractor_aisles=3)[
            "solvable_dispatch"
        ]
        solv_inst = MAPFInstance(
            solv_floor.to_grid(),
            starts=[m.start for m in solv_missions],
            goals=[m.goal for m in solv_missions],
        )
        recorded_focus_orders: list[tuple[int, ...]] = []
        orig_pp = __import__("use_cases._common", fromlist=["PrioritizedPlanner"]).PrioritizedPlanner

        def _spy_pp(*args: object, **kwargs: object) -> object:
            order = kwargs.get("priority_order")
            assert order is not None
            recorded_focus_orders.append(tuple(i for i in order if i in (0, 1, 2)))
            return orig_pp(*args, **kwargs)

        with mock.patch("use_cases._common.PrioritizedPlanner", side_effect=_spy_pp):
            summary = run_prioritized_multi_order(
                solv_inst, "sol", focus_indices=(0, 1, 2), max_orders=6, seed=42
            )
        self.assertEqual(summary["orders_tried"], 6)
        self.assertEqual(summary["orders_solved"], 0)
        self.assertEqual(len(recorded_focus_orders), 6)
        self.assertEqual(len(set(recorded_focus_orders)), 6)
        self.assertEqual(recorded_focus_orders[0], (0, 1, 2))


class TestBenchmarksOracleAndTracemalloc(unittest.TestCase):
    def test_benchmark_schema_finite_timings_positive_oracle_metrics_and_determinism(self) -> None:
        r1 = run_benchmarks(runs=2, seed=42, warmup=0)
        r2 = run_benchmarks(runs=2, seed=42, warmup=0)

        self.assertEqual(r1["seed"], 42)
        self.assertEqual(r1["runs"], 2)
        self.assertEqual([b["slug"] for b in r1["benchmarks"]], list(USE_CASE_SLUGS))
        self.assertEqual(r1["execution_order"], r2["execution_order"])

        by_slug = {b["slug"]: b for b in r1["benchmarks"]}
        for b1, b2 in zip(r1["benchmarks"], r2["benchmarks"]):
            for metric in ("mean_ms", "p50_ms", "p95_ms", "ops_per_sec", "peak_memory_kb"):
                val = b1[metric]
                self.assertTrue(math.isfinite(val), f"{b1['slug']}.{metric} not finite: {val}")
                self.assertGreater(val, 0.0, f"{b1['slug']}.{metric} must be > 0, got {val}")
            self.assertGreaterEqual(b1["p95_ms"], b1["p50_ms"])

            # Symmetric solvable baseline timings/memory are separated from quality_metrics.
            base = b1["baseline"]
            for b_key in (
                "baseline_mean_ms",
                "baseline_p50_ms",
                "baseline_p95_ms",
                "baseline_peak_memory_kb",
                "cbs_star_solvable_peak_memory_kb",
                "speedup_vs_baseline",
                "cbs_star_solvable_mean_ms",
                "standard_cbs_bypass_mean_ms",
                "standard_cbs_no_bypass_mean_ms",
                "solvable_speedup_vs_cbs_bypass",
                "solvable_speedup_vs_cbs_no_bypass",
            ):
                self.assertTrue(math.isfinite(base[b_key]))
                self.assertGreater(base[b_key], 0.0)
                self.assertNotIn(b_key, b1["quality_metrics"])
            self.assertEqual(base["solvable_runs"], 2)
            self.assertEqual(base["speedup_vs_baseline"], base["solvable_speedup_vs_cbs_bypass"])
            dead_cmp = base["deadlock_audit_comparison"]
            self.assertEqual(dead_cmp["cbs_star_status"], "NO_SOLUTION")
            self.assertEqual(dead_cmp["standard_cbs_bypass_status"], "NODE_LIMIT")
            self.assertEqual(dead_cmp["standard_cbs_cap"], 250)
            self.assertGreater(dead_cmp["cbs_star_certify_mean_ms"], 0.0)
            self.assertGreater(dead_cmp["standard_cbs_bypass_cap_mean_ms"], 0.0)

            # Quality metrics must be 100% deterministic across repeated identical-seed runs.
            self.assertEqual(b1["quality_metrics"], b2["quality_metrics"])

        # Explicit positive oracle assertions for ALL 3 benchmarks (kills broken-oracle mutants!).
        wh_qm = by_slug["warehouse_amr_dispatch"]["quality_metrics"]
        self.assertTrue(wh_qm["solvable_oracle_verified"])
        self.assertTrue(wh_qm["exact_optimal_sol_match"])
        self.assertEqual(wh_qm["cbs_star_solvable_cost"], 36)
        self.assertGreater(wh_qm["solvable_expansion_reduction_vs_cbs_bypass"], 1.0)
        self.assertGreater(wh_qm["solvable_expansion_reduction_vs_cbs_no_bypass"], 1.0)
        self.assertEqual(wh_qm["prioritized_orders_tried"], 6)
        self.assertEqual(wh_qm["prioritized_orders_solved"], 0)
        self.assertTrue(wh_qm["deadlock_certified"])
        self.assertFalse(wh_qm["baseline_cbs_certified_deadlock"])
        self.assertEqual(wh_qm["deadlock_max_meta_size"], 3)
        self.assertTrue(wh_qm["distractor_aisles_isolated"])
        self.assertEqual(wh_qm["remediations_verified"], 2)

        fab_qm = by_slug["fab_oht_interchange"]["quality_metrics"]
        self.assertTrue(fab_qm["interchange_sol_oracle_verified"])
        self.assertTrue(fab_qm["interchange_makespan_oracle_verified"])
        self.assertTrue(fab_qm["interchange_objectives_distinct"])
        self.assertTrue(fab_qm["exact_optimal_sol_match"])
        self.assertTrue(fab_qm["exact_optimal_makespan_match"])
        self.assertEqual(fab_qm["interchange_sol_cost"], 24)
        self.assertEqual(fab_qm["interchange_sol_makespan_cost"], 9)
        self.assertEqual(fab_qm["interchange_makespan_cost"], 8)
        self.assertEqual(fab_qm["interchange_makespan_sol_cost"], 26)
        self.assertGreater(fab_qm["sol_bypasses_accepted"], 0)
        self.assertGreater(fab_qm["makespan_bypasses_accepted"], 0)
        self.assertGreater(fab_qm["interchange_expansion_reduction_vs_cbs_bypass"], 1.0)
        self.assertEqual(fab_qm["sol_foup_slas_met"], 4)
        self.assertEqual(fab_qm["makespan_foup_slas_met"], 5)
        self.assertTrue(fab_qm["makespan_all_foup_slas_met"])
        self.assertTrue(fab_qm["saturation_deadlock_certified"])
        self.assertFalse(fab_qm["baseline_cbs_certified_saturation"])
        self.assertEqual(fab_qm["saturation_max_meta_size"], 3)
        self.assertTrue(fab_qm["background_bays_isolated"])
        self.assertTrue(fab_qm["lot_split_recovery_verified"])

        hosp_qm = by_slug["hospital_courier_staging"]["quality_metrics"]
        self.assertTrue(hosp_qm["all_three_objectives_oracle_verified"])
        self.assertTrue(hosp_qm["objectives_strictly_separated"])
        self.assertTrue(hosp_qm["exact_optimal_all_objectives_match"])
        self.assertTrue(hosp_qm["exact_optimal_dock_sol_match"])
        self.assertEqual(hosp_qm["optimal_sol_cost"], 24)
        self.assertEqual(hosp_qm["optimal_soc_cost"], 26)
        self.assertEqual(hosp_qm["optimal_makespan_cost"], 7)
        self.assertTrue(hosp_qm["dock_yield_oracle_verified"])
        self.assertTrue(hosp_qm["dock_yield_soc_oracle_verified"])
        self.assertEqual(hosp_qm["dock_yield_sol_cost"], 18)
        self.assertEqual(hosp_qm["dock_yield_soc_cost"], 23)
        self.assertEqual(hosp_qm["dock_step_off_events"], 2)
        self.assertGreater(hosp_qm["solvable_expansion_reduction_vs_cbs_bypass"], 1.0)
        self.assertTrue(hosp_qm["prioritized_dock_default_failed"])
        self.assertTrue(hosp_qm["airlock_deadlock_certified"])
        self.assertFalse(hosp_qm["baseline_cbs_certified_airlock"])
        self.assertEqual(hosp_qm["airlock_max_meta_size"], 3)
        self.assertTrue(hosp_qm["ward_wings_isolated"])
        self.assertTrue(hosp_qm["two_wave_staging_oracle_verified"])

    def test_benchmark_tracemalloc_is_caller_safe_and_isolated_from_outer_heap(self) -> None:
        was_active_before = tracemalloc.is_tracing()
        if not was_active_before:
            tracemalloc.start()
        try:
            sentinel = bytearray(2 * 1024 * 1024)
            sentinel[0] = 7
            _, peak_before = tracemalloc.get_traced_memory()
            self.assertGreaterEqual(peak_before, 2 * 1024 * 1024)

            result = run_benchmarks(
                runs=1,
                seed=42,
                warmup=0,
                use_cases=["warehouse_amr_dispatch"],
            )
            # Outer tracing session MUST remain active and peak MUST NOT be reset.
            self.assertTrue(tracemalloc.is_tracing())
            _, peak_after = tracemalloc.get_traced_memory()
            self.assertGreaterEqual(peak_after, peak_before)
            peak_kb = result["benchmarks"][0]["peak_memory_kb"]
            self.assertTrue(math.isfinite(peak_kb))
            self.assertGreater(peak_kb, 0.0)
            # Measured workload peak must NOT leak the outer 2048 KB sentinel allocation.
            self.assertLess(peak_kb, 1500.0)
            del sentinel
        finally:
            if not was_active_before and tracemalloc.is_tracing():
                tracemalloc.stop()

    def test_verify_solution_and_oracles_reject_non_colliding_invalid_paths(self) -> None:
        # Kills mutants where verify_solution always returns (True, 'ok') because NONE of these
        # single-agent invalid trajectories trigger agent-agent collisions (first_conflict is None!).
        grid = GridMap.from_ascii(["...", ".#.", "..."])
        inst = MAPFInstance(grid, starts=[(0, 0)], goals=[(0, 2)], name="single_agent_mutant_check")

        invalid_cases: list[tuple[str, dict[int, tuple[tuple[int, int], ...]], int | None]] = [
            ("obstacle_wall_clip", {0: ((0, 0), (1, 1), (0, 2))}, 2),
            ("illegal_2cell_teleport", {0: ((0, 0), (0, 2))}, 1),
            ("wrong_start_cell", {0: ((0, 1), (0, 2))}, 1),
            ("wrong_goal_cell", {0: ((0, 0), (0, 1))}, 1),
            ("cost_mismatch", {0: ((0, 0), (0, 1), (0, 2))}, 99),
        ]
        for label, bad_paths, claimed_cost in invalid_cases:
            # Confirm NO agent-agent conflict exists: only real verify_solution can reject these!
            self.assertIsNone(first_conflict(bad_paths, 1), f"{label} unexpectedly collided")
            ok_v, _ = verify_solution(inst, bad_paths, objective="sol", expected_cost=claimed_cost)
            self.assertFalse(ok_v, f"verify_solution failed to reject {label}")
            oracle_res = verify_plan_oracle(inst, bad_paths, objective="sol", expected_cost=claimed_cost)
            self.assertFalse(oracle_res["verified"], f"verify_plan_oracle failed to reject {label}")

        # Also prove run_benchmarks() rejects non-colliding single-agent wall-clip, teleport,
        # wrong goal, and cost-mismatch mutants on AMR-Z1 (an isolated parallel aisle agent).
        orig_wh = run_warehouse_amr_dispatch

        def _make_non_colliding_wh_mutant(mut_kind: str):
            def _mutated(**kwargs: object) -> dict[str, object]:
                out = orig_wh(**kwargs)  # type: ignore[arg-type]
                solv = out["result"]["solvable_dispatch"]
                if mut_kind == "wall_clip":
                    # Row 3 is solid wall '#######'; stepping through (3,0) never collides with any AMR.
                    solv["paths"]["AMR-Z1"] = [[4, 0], [3, 0], [4, 1], [4, 2], [4, 3], [4, 4], [4, 5]]
                elif mut_kind == "teleport":
                    # 2-cell teleport from (4,0) directly to (4,2) with no agent collision.
                    solv["paths"]["AMR-Z1"] = [[4, 0], [4, 2], [4, 3], [4, 4], [4, 5]]
                elif mut_kind == "wrong_goal":
                    solv["paths"]["AMR-Z1"] = [[4, 0], [4, 1], [4, 2]]
                elif mut_kind == "cost_mismatch":
                    solv["cost"] = int(solv["cost"]) + 10
                return out

            return _mutated

        for kind in ("wall_clip", "teleport", "wrong_goal", "cost_mismatch"):
            with mock.patch(
                "benchmarks.bench_use_cases.run_warehouse_amr_dispatch",
                _make_non_colliding_wh_mutant(kind),
            ):
                res = run_benchmarks(
                    runs=1, seed=42, warmup=0, use_cases=["warehouse_amr_dispatch"]
                )
            qm = res["benchmarks"][0]["quality_metrics"]
            self.assertFalse(
                qm["solvable_oracle_verified"],
                f"run_benchmarks failed to reject non-colliding mutant {kind!r}",
            )

    def test_oracle_mutant_sensitivity_detects_corrupted_paths_partitions_and_isolation(self) -> None:
        # Mutant 1: Corrupted CBSStarSolver returns colliding paths on solvable warehouse dispatch.
        orig_solve = CBSStarSolver.solve

        def colliding_solve(self_solver: CBSStarSolver, inst: MAPFInstance) -> SolveResult:
            res = orig_solve(self_solver, inst)
            if res.status == "SOLVED" and res.paths is not None and inst.num_agents >= 2:
                corrupted = dict(res.paths)
                corrupted[0] = (inst.starts[0], inst.starts[1], inst.goals[0])
                return SolveResult(
                    status="SOLVED",
                    paths=corrupted,
                    cost=res.cost,
                    objective=res.objective,
                    meta_partition=res.meta_partition,
                    deadlock_core=None,
                    stats=res.stats,
                    reason="mutant_corrupted",
                )
            return res

        with mock.patch.object(CBSStarSolver, "solve", colliding_solve):
            mut1 = run_benchmarks(
                runs=1, seed=42, warmup=0, use_cases=["warehouse_amr_dispatch"]
            )
        qm1 = mut1["benchmarks"][0]["quality_metrics"]
        self.assertFalse(qm1["solvable_oracle_verified"])
        self.assertFalse(qm1["exact_optimal_sol_match"])

        # Mutant 2: Solver fails to certify NO_SOLUTION (returns NODE_LIMIT instead).
        def node_limit_deadlock_solve(self_solver: CBSStarSolver, inst: MAPFInstance) -> SolveResult:
            res = orig_solve(self_solver, inst)
            if res.status == "NO_SOLUTION":
                return SolveResult(
                    status="NODE_LIMIT",
                    paths=None,
                    cost=None,
                    objective=res.objective,
                    meta_partition=res.meta_partition,
                    deadlock_core=None,
                    stats=res.stats,
                    reason="mutant_node_limit",
                )
            return res

        with mock.patch.object(CBSStarSolver, "solve", node_limit_deadlock_solve):
            mut2 = run_benchmarks(
                runs=1, seed=42, warmup=0, use_cases=["warehouse_amr_dispatch"]
            )
        qm2 = mut2["benchmarks"][0]["quality_metrics"]
        self.assertFalse(qm2["deadlock_certified"])
        self.assertEqual(qm2["remediations_verified"], 0)

        # Mutant 3: Self-reported verified=True lies on Fab lot-split recovery with corrupted paths.
        orig_fab = run_fab_oht_interchange

        def lying_fab(**kwargs: object) -> dict[str, object]:
            out = orig_fab(**kwargs)  # type: ignore[arg-type]
            rec = out["result"]["saturation_audit"]["lot_split_recovery"]
            rec["verified"] = True
            rec["paths"]["OHT-S1"] = [[0, 0], [0, 3], [0, 3]]
            return out

        with mock.patch("benchmarks.bench_use_cases.run_fab_oht_interchange", lying_fab):
            mut3 = run_benchmarks(
                runs=1, seed=42, warmup=0, use_cases=["fab_oht_interchange"]
            )
        self.assertFalse(mut3["benchmarks"][0]["quality_metrics"]["lot_split_recovery_verified"])

        # Mutant 4: Hospital two-wave staging drops couriers, duplicates a courier across waves,
        # or empties Wave 1 while keeping both_waves_verified=True!
        orig_hosp = run_hospital_courier_staging

        def _make_two_wave_mutant(mode: str):
            def _mutated(**kwargs: object) -> dict[str, object]:
                out = orig_hosp(**kwargs)  # type: ignore[arg-type]
                tw = out["result"]["airlock_staging"]["two_wave_staging"]
                tw["both_waves_verified"] = True
                if mode == "dropped_couriers":
                    # Keep only CR-WARD-1 in wave1 (drops 5 of 7 couriers).
                    tw["wave1"]["courier_ids"] = ["CR-WARD-1"]
                    tw["wave1"]["paths"] = {"CR-WARD-1": tw["wave1"]["paths"]["CR-WARD-1"]}
                    tw["wave1"]["cost"] = 4
                elif mode == "duplicate_across_waves":
                    # Add CR-AIR-E (already in wave2) into wave1 as well.
                    tw["wave1"]["courier_ids"] = list(tw["wave1"]["courier_ids"]) + ["CR-AIR-E"]
                    tw["wave1"]["paths"]["CR-AIR-E"] = tw["wave2"]["paths"]["CR-AIR-E"]
                elif mode == "empty_wave1":
                    tw["wave1"]["courier_ids"] = []
                    tw["wave1"]["paths"] = {}
                    tw["wave1"]["cost"] = 0
                return out

            return _mutated

        for mode in ("dropped_couriers", "duplicate_across_waves", "empty_wave1"):
            with mock.patch(
                "benchmarks.bench_use_cases.run_hospital_courier_staging",
                _make_two_wave_mutant(mode),
            ):
                mut_h = run_benchmarks(
                    runs=1, seed=42, warmup=0, use_cases=["hospital_courier_staging"]
                )
            self.assertFalse(
                mut_h["benchmarks"][0]["quality_metrics"]["two_wave_staging_oracle_verified"],
                f"Two-wave oracle failed to reject mutant {mode!r}",
            )

        # Mutant 5: Lying distractors_isolated=True when meta_partition actually couples a distractor.
        orig_wh = run_warehouse_amr_dispatch

        def coupled_distractor_wh(**kwargs: object) -> dict[str, object]:
            out = orig_wh(**kwargs)  # type: ignore[arg-type]
            audit = out["result"]["deadlock_audit"]
            audit["distractors_isolated"] = True
            audit["meta_partition"] = [
                ["AMR-L1", "AMR-L2", "AMR-L3", "AMR-P1"],
                ["AMR-P2"],
                ["AMR-P3"],
            ]
            return out

        with mock.patch("benchmarks.bench_use_cases.run_warehouse_amr_dispatch", coupled_distractor_wh):
            mut_iso = run_benchmarks(
                runs=1, seed=42, warmup=0, use_cases=["warehouse_amr_dispatch"]
            )
        self.assertFalse(mut_iso["benchmarks"][0]["quality_metrics"]["distractor_aisles_isolated"])


class TestValidationIsolationDeterminismAndCLI(unittest.TestCase):
    def test_strict_input_validation_and_registry_immutability(self) -> None:
        # USE_CASE_REGISTRY entries must be genuinely immutable MappingProxyType objects.
        with self.assertRaises(TypeError):
            USE_CASE_REGISTRY[0]["slug"] = "tampered"  # type: ignore[index]

        # Warehouse validation
        with self.assertRaises(ValueError):
            AMRMission("", (0, 0), (0, 1), "z")
        with self.assertRaises(ValueError):
            AMRMission("A1", (True, 0), (0, 1), "z")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            AMRMission("A1", (0, 0), (0, 1), "z", priority=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            AMRMission("A1", (0, 0), (0, 1), "z", priority=0)
        with self.assertRaises(ValueError):
            WarehouseFloor("f", (), (), ())
        with self.assertRaises(ValueError):
            WarehouseFloor("f", ("...",), passing_bays=((0, 0), (0, 0)))
        with self.assertRaises(ValueError):
            WarehouseFloor("f", ("...",), blocked_bays=((0, 0),))
        with self.assertRaises(ValueError):
            WarehouseFloor("f", ("..#",), blocked_bays=((9, 9),))
        with self.assertRaises(ValueError):
            WarehouseFloor("f", ("..#",), blocked_bays=((0, 2),)).with_opened_bay((0, 2), suffix="  ")

        wh_floor, wh_missions = build_default_warehouse_scenarios(0)["solvable_dispatch"]
        with self.assertRaises(TypeError):
            plan_warehouse_dispatch(None, wh_missions)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            plan_warehouse_dispatch(wh_floor, [])
        with self.assertRaises(ValueError):
            plan_warehouse_dispatch(wh_floor, [wh_missions[0], wh_missions[0]])
        with self.assertRaises(ValueError):
            plan_warehouse_dispatch(wh_floor, wh_missions, max_expansions=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            plan_warehouse_dispatch(wh_floor, wh_missions, max_expansions=0)
        with self.assertRaises(ValueError):
            plan_warehouse_dispatch(wh_floor, wh_missions, objective="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_warehouse_amr_dispatch(distractor_aisles=-1)
        with self.assertRaises(ValueError):
            run_warehouse_amr_dispatch(distractor_aisles=True)  # type: ignore[arg-type]

        # Fab OHT validation
        with self.assertRaises(ValueError):
            FOUPTransfer("O1", "L1", (0, 0), (0, 1), "b", sla_steps=0)
        with self.assertRaises(ValueError):
            FOUPTransfer("O1", "L1", (0, 0), (0, 1), "b", sla_steps=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FabRailLayout("fab", ("..",), bay_zones=("b1", "b1"))
        fab_layout, fab_transfers = build_default_fab_scenarios(0)["bay_interchange"]
        with self.assertRaises(TypeError):
            schedule_oht_interchange("bad", fab_transfers)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            schedule_oht_interchange(fab_layout, [])
        dup_lot = [
            FOUPTransfer("O1", "LOT-DUP", (2, 0), (2, 1), "upper_litho_loop", sla_steps=5),
            FOUPTransfer("O2", "LOT-DUP", (2, 2), (2, 3), "upper_litho_loop", sla_steps=5),
        ]
        with self.assertRaises(ValueError):
            schedule_oht_interchange(fab_layout, dup_lot)
        with self.assertRaises(ValueError):
            run_fab_oht_interchange(background_bays=False)  # type: ignore[arg-type]

        # Hospital validation
        with self.assertRaises(ValueError):
            CourierOrder("C1", "O1", (0, 0), (0, 1), "w", stat_priority=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            HospitalWingLayout("  ", ("..",))
        hosp_layout, hosp_orders = build_default_hospital_scenarios(0)["dock_yield"]
        with self.assertRaises(ValueError):
            compare_courier_objectives(hosp_layout, [])
        with self.assertRaises(ValueError):
            coordinate_dock_yield(hosp_layout, hosp_orders, max_expansions=-5)
        with self.assertRaises(ValueError):
            run_hospital_courier_staging(ward_wings=-1)
        with self.assertRaises(ValueError):
            run_hospital_courier_staging(cbs_baseline_cap=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            stage_airlock_waves(hosp_layout, hosp_orders, max_wave_candidates=0)
        with self.assertRaises(ValueError):
            stage_airlock_waves(hosp_layout, hosp_orders, max_wave_candidates=True)  # type: ignore[arg-type]

        # Registry & benchmark validation
        with self.assertRaises(ValueError):
            get_use_case_runner("   ")
        with self.assertRaises(KeyError):
            run_use_case("does_not_exist")
        for bad_runs in (0, -3, True, False, 1.5, None):
            with self.assertRaises(ValueError):
                run_benchmarks(runs=bad_runs)  # type: ignore[arg-type]
        for bad_warmup in (-1, True, False, 1.5, None):
            with self.assertRaises(ValueError):
                run_benchmarks(runs=1, warmup=bad_warmup)  # type: ignore[arg-type]
        for bad_seed in (True, False, 1.5, "42", None):
            with self.assertRaises(ValueError):
                run_benchmarks(runs=1, seed=bad_seed)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_benchmarks(runs=1, use_cases=[])
        with self.assertRaises(ValueError):
            run_benchmarks(runs=1, use_cases="warehouse_amr_dispatch")  # type: ignore[arg-type]
        with self.assertRaises(KeyError):
            run_benchmarks(runs=1, use_cases=["unknown_slug"])

    def test_defensive_isolation_no_input_mutation_and_no_output_aliasing(self) -> None:
        # 1. Input lists are never mutated and mutating caller lists after init does not affect objects.
        rows_list = [".......", "###.###", "###.###"]
        bays_list = [(1, 3), (2, 3)]
        floor = WarehouseFloor("iso_floor", rows_list, passing_bays=bays_list)  # type: ignore[arg-type]
        rows_list.append("#######")
        bays_list.append((0, 0))
        self.assertEqual(len(floor.ascii_rows), 3)
        self.assertEqual(len(floor.passing_bays), 2)

        missions_list = [
            AMRMission("M1", (0, 2), (0, 3), "z"),
            AMRMission("M2", (0, 0), (0, 6), "z"),
            AMRMission("M3", (0, 6), (0, 0), "z"),
        ]
        missions_snapshot = copy.deepcopy(missions_list)
        plan1 = plan_warehouse_dispatch(floor, missions_list, compare_baselines=False)
        self.assertEqual(missions_list, missions_snapshot)
        self.assertEqual(plan1["status"], "SOLVED")
        self.assertTrue(plan1["verification"]["verified"])
        self.assertEqual(plan1["cost"], 20)

        # 2. Mutating returned dicts/lists deeply must NEVER affect subsequent calls.
        all_1 = run_all_use_cases()
        baseline_copy = copy.deepcopy(all_1)
        all_1["use_cases"][0]["metrics"]["solvable_optimal_sol"] = -999
        all_1["use_cases"][0]["result"]["solvable_dispatch"]["paths"]["AMR-A1"].append([99, 99])
        all_1["use_cases"][1]["result"]["interchange_sol"]["foup_sla_report"].clear()
        all_1["use_cases"][2]["result"]["airlock_staging"]["deadlock_core_couriers"].append("FAKE")
        all_2 = run_all_use_cases()
        self.assertEqual(all_2, baseline_copy)

    def test_cross_hashseed_determinism_human_and_json_cli_contracts(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]

        # Subprocess PYTHONHASHSEED=1 vs 42 MUST yield byte-for-byte identical canonical JSON.
        raw_outputs: list[str] = []
        for seed in ("1", "42"):
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "use_cases", "--json"],
                cwd=str(repo_root),
                env=_clean_subprocess_env(seed),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertIn("use_cases", payload)
            self.assertEqual(
                [item["slug"] for item in payload["use_cases"]],
                list(USE_CASE_SLUGS),
            )
            for item in payload["use_cases"]:
                for key in ("slug", "title", "summary", "metrics", "result"):
                    self.assertIn(key, item)
            raw_outputs.append(proc.stdout)
        self.assertEqual(raw_outputs[0], raw_outputs[1])

        # Human-readable CLI output and valid --use-case <slug> for both CLIs.
        uc_out = io.StringIO()
        uc_err = io.StringIO()
        with redirect_stdout(uc_out), redirect_stderr(uc_err):
            rc = use_cases_cli_main(["--use-case", "warehouse_amr_dispatch"])
        self.assertEqual(rc, 0)
        self.assertEqual(uc_err.getvalue(), "")
        self.assertIn("[warehouse_amr_dispatch]", uc_out.getvalue())
        self.assertIn("solvable_optimal_sol: 36", uc_out.getvalue())

        bench_human_out = io.StringIO()
        bench_human_err = io.StringIO()
        with redirect_stdout(bench_human_out), redirect_stderr(bench_human_err):
            rc_b = bench_cli_main(
                ["--runs", "1", "--warmup", "0", "--seed", "42", "--use-case", "fab_oht_interchange"]
            )
        self.assertEqual(rc_b, 0)
        self.assertEqual(bench_human_err.getvalue(), "")
        self.assertIn("CBS* Practical Use-Case Benchmarks", bench_human_out.getvalue())
        self.assertIn("fab_oht_interchange", bench_human_out.getvalue())

        # Benchmark CLI --json contract.
        bench_proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "benchmarks.bench_use_cases",
                "--json",
                "--runs",
                "2",
                "--seed",
                "42",
                "--warmup",
                "0",
            ],
            cwd=str(repo_root),
            env=_clean_subprocess_env("42"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        bench_payload = json.loads(bench_proc.stdout)
        self.assertEqual(bench_payload["seed"], 42)
        self.assertEqual(bench_payload["runs"], 2)
        self.assertEqual(
            [b["slug"] for b in bench_payload["benchmarks"]],
            list(USE_CASE_SLUGS),
        )

        # Clean error exit codes without tracebacks on invalid CLI args.
        for cli_fn, bad_argv in (
            (use_cases_cli_main, ["--use-case", "unknown_slug"]),
            (bench_cli_main, ["--runs", "0"]),
            (bench_cli_main, ["--runs", "-2"]),
            (bench_cli_main, ["--warmup", "-1"]),
            (bench_cli_main, ["--use-case", "unknown_slug"]),
        ):
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc = cli_fn(bad_argv)
            self.assertEqual(rc, 2, f"Expected rc=2 for {bad_argv}, got {rc}")
            self.assertIn("Error:", err_buf.getvalue())
            self.assertNotIn("Traceback", err_buf.getvalue())
            self.assertNotIn("Traceback", out_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
