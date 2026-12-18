"""Honest offline benchmark runner for practical CBS* operational use cases.

Measures real wall-clock latency (`time.perf_counter`), throughput (`ops_per_sec`),
and caller-safe `tracemalloc` peak memory across repeated runs of each practical
use case, paired with apples-to-apples solvable baselines (`StandardCBSSolver` with
`use_bypass=True` and `use_bypass=False` ablation on the exact same prebuilt solvable
instances), separate deadlock certification comparisons, multi-order `PrioritizedPlanner`
sweeps, and an independent verification oracle that cross-checks every trajectory,
partition, isolation invariant, and objective cost directly via `verify_solution`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
import tracemalloc
from typing import Any, Callable, Mapping, Sequence

from cbs_star import (
    CBSStarSolver,
    Coord,
    MAPFInstance,
    Objective,
    StandardCBSSolver,
    agent_makespan,
    evaluate_solution_cost,
    first_conflict,
    verify_solution,
)
from use_cases import (
    USE_CASE_SLUGS,
    build_default_fab_scenarios,
    build_default_hospital_scenarios,
    build_default_warehouse_scenarios,
    run_fab_oht_interchange,
    run_hospital_courier_staging,
    run_warehouse_amr_dispatch,
)
from use_cases._common import (
    is_strict_int,
    require_non_negative_int,
    require_positive_int,
    run_prioritized_multi_order,
)


def _percentile(sorted_samples: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile over a non-empty sorted list of samples."""
    if not sorted_samples:
        raise ValueError("Cannot compute percentile of an empty sample list.")
    if len(sorted_samples) == 1:
        return float(sorted_samples[0])
    rank = (pct / 100.0) * (len(sorted_samples) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(sorted_samples[lo])
    frac = rank - lo
    return float(sorted_samples[lo] + frac * (sorted_samples[hi] - sorted_samples[lo]))


def _measure_peak_memory_kb(fn: Callable[[], Any]) -> float:
    """Measure peak memory in KB without disturbing an outer caller's tracemalloc session."""
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        gc.collect()
        tracemalloc.start()
        try:
            retained = fn()
            _, peak_bytes = tracemalloc.get_traced_memory()
            # Keep `retained` alive until after memory measurement.
            _ = retained
        finally:
            tracemalloc.stop()
        return round(max(peak_bytes, 1) / 1024.0, 3)

    # Outer caller is already tracing: NEVER call reset_peak() or stop(), and NEVER sum
    # outer-process totals from snap_after.statistics('filename').
    cur_before, peak_before = tracemalloc.get_traced_memory()
    snap_before = tracemalloc.take_snapshot()
    retained = fn()
    cur_after, peak_after = tracemalloc.get_traced_memory()
    snap_after = tracemalloc.take_snapshot()
    _ = retained
    peak_delta = max(0, peak_after - peak_before)
    cur_delta = max(0, cur_after - cur_before)
    pos_diff = sum(
        stat.size_diff
        for stat in snap_after.compare_to(snap_before, "lineno")
        if stat.size_diff > 0
    )
    measured_bytes = max(peak_delta, pos_diff, cur_delta, 1024)
    return round(measured_bytes / 1024.0, 3)


def _time_workload(
    fn: Callable[[], Any],
    *,
    runs: int,
    warmup: int,
    measure_memory: bool = True,
) -> tuple[dict[str, float], Any]:
    """Execute `warmup` unmeasured runs followed by `runs` timed runs and optional memory check."""
    last_output: Any = None
    for _ in range(warmup):
        last_output = fn()

    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        last_output = fn()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(max(dt_ms, 1e-6))

    sorted_ms = sorted(samples_ms)
    mean_ms = sum(sorted_ms) / len(sorted_ms)
    p50_ms = _percentile(sorted_ms, 50.0)
    p95_ms = _percentile(sorted_ms, 95.0)
    ops_per_sec = 1000.0 / mean_ms

    perf: dict[str, float] = {
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(p50_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "ops_per_sec": round(ops_per_sec, 3),
    }
    if measure_memory:
        # Drop the loop-local output before GC + tracemalloc so peak_memory_kb is stable across --runs.
        last_output = None
        captured: list[Any] = []

        def _capture_output() -> Any:
            out = fn()
            captured.append(out)
            return out

        perf["peak_memory_kb"] = _measure_peak_memory_kb(_capture_output)
        last_output = captured[0]
    return (perf, last_output)


def _decode_serialized_paths(
    agent_ids: Sequence[str],
    serialized: Mapping[str, Sequence[Sequence[int]]] | None,
) -> dict[int, tuple[Coord, ...]] | None:
    """Convert a JSON-serialized `{agent_id: [[r, c], ...]}` path map back to solver format."""
    if not isinstance(serialized, Mapping):
        return None
    if len(serialized) != len(agent_ids):
        return None
    decoded: dict[int, tuple[Coord, ...]] = {}
    for idx, aid in enumerate(agent_ids):
        raw_path = serialized.get(aid)
        if isinstance(raw_path, (str, bytes)) or not isinstance(raw_path, Sequence) or len(raw_path) == 0:
            return None
        coords: list[Coord] = []
        for step in raw_path:
            if isinstance(step, (str, bytes)) or not isinstance(step, Sequence) or len(step) != 2:
                return None
            if not is_strict_int(step[0]) or not is_strict_int(step[1]):
                return None
            coords.append((int(step[0]), int(step[1])))
        decoded[idx] = tuple(coords)
    return decoded


def _oracle_verify_serialized_plan(
    instance: MAPFInstance,
    agent_ids: Sequence[str],
    serialized_paths: Mapping[str, Sequence[Sequence[int]]] | None,
    objective: Objective,
    claimed_cost: int | None,
) -> tuple[bool, int | None, int | None, int | None]:
    """Independent oracle verifying serialized paths directly against MAPFInstance."""
    decoded = _decode_serialized_paths(agent_ids, serialized_paths)
    if decoded is None:
        return (False, None, None, None)
    ok, _ = verify_solution(instance, decoded, objective=objective, expected_cost=claimed_cost)
    if not ok or first_conflict(decoded, instance.num_agents) is not None:
        return (False, None, None, None)
    sol_c = int(evaluate_solution_cost(instance, decoded, "sol"))
    soc_c = int(evaluate_solution_cost(instance, decoded, "soc"))
    ms_c = int(evaluate_solution_cost(instance, decoded, "makespan"))
    return (True, sol_c, soc_c, ms_c)


def _oracle_check_singleton_isolation(
    meta_partition: Any,
    expected_all_ids: Sequence[str],
    isolated_ids: Sequence[str],
) -> bool:
    """Independently verify from `meta_partition` that every isolated agent is a singleton group."""
    if isinstance(meta_partition, (str, bytes)) or not isinstance(meta_partition, Sequence):
        return False
    seen: list[str] = []
    singleton_ids: set[str] = set()
    for group in meta_partition:
        if isinstance(group, (str, bytes)) or not isinstance(group, Sequence) or len(group) == 0:
            return False
        for aid in group:
            if not isinstance(aid, str) or not aid.strip():
                return False
            seen.append(aid)
        if len(group) == 1:
            singleton_ids.add(group[0])
    if len(seen) != len(set(seen)):
        return False
    if set(seen) != set(expected_all_ids):
        return False
    return set(isolated_ids).issubset(singleton_ids)


def _bench_warehouse(runs: int, warmup: int, seed: int) -> dict[str, Any]:
    scenarios = build_default_warehouse_scenarios(distractor_aisles=3)
    solv_floor, solv_missions = scenarios["solvable_dispatch"]
    audit_floor, audit_missions = scenarios["deadlock_audit"]

    solv_inst = MAPFInstance(
        solv_floor.to_grid(),
        starts=[m.start for m in solv_missions],
        goals=[m.goal for m in solv_missions],
        name=solv_floor.name,
    )
    solv_ids = tuple(m.amr_id for m in solv_missions)
    audit_inst = MAPFInstance(
        audit_floor.to_grid(),
        starts=[m.start for m in audit_missions],
        goals=[m.goal for m in audit_missions],
        name=audit_floor.name,
    )
    audit_ids = tuple(m.amr_id for m in audit_missions)
    distractor_ids = tuple(m.amr_id for m in audit_missions if m.zone != "loading_aisle")

    deadlock_runs = min(runs, 5)
    deadlock_warmup = min(warmup, 1)

    def primary_workload() -> dict[str, Any]:
        return run_warehouse_amr_dispatch(
            distractor_aisles=3,
            max_expansions=5000,
            compare_baselines=False,
        )

    def cbs_star_solvable() -> Any:
        return CBSStarSolver(objective="sol", use_bypass=True, max_expansions=1000).solve(solv_inst)

    def standard_cbs_bypass_solvable() -> Any:
        return StandardCBSSolver(objective="sol", use_bypass=True, max_expansions=1000).solve(
            solv_inst
        )

    def standard_cbs_no_bypass_solvable() -> Any:
        return StandardCBSSolver(objective="sol", use_bypass=False, max_expansions=1000).solve(
            solv_inst
        )

    def cbs_star_deadlock() -> Any:
        return CBSStarSolver(objective="sol", use_bypass=True, max_expansions=5000).solve(
            audit_inst
        )

    def standard_cbs_bypass_deadlock() -> Any:
        return StandardCBSSolver(objective="sol", use_bypass=True, max_expansions=250).solve(
            audit_inst
        )

    perf, out = _time_workload(primary_workload, runs=runs, warmup=warmup, measure_memory=True)
    star_solv_perf, star_solv_res = _time_workload(
        cbs_star_solvable, runs=runs, warmup=warmup, measure_memory=True
    )
    cbs_byp_perf, cbs_byp_res = _time_workload(
        standard_cbs_bypass_solvable, runs=runs, warmup=warmup, measure_memory=True
    )
    cbs_nobyp_perf, cbs_nobyp_res = _time_workload(
        standard_cbs_no_bypass_solvable,
        runs=runs,
        warmup=warmup,
        measure_memory=False,
    )
    star_dead_perf, star_dead_res = _time_workload(
        cbs_star_deadlock, runs=deadlock_runs, warmup=deadlock_warmup, measure_memory=False
    )
    cbs_dead_perf, cbs_dead_res = _time_workload(
        standard_cbs_bypass_deadlock,
        runs=deadlock_runs,
        warmup=deadlock_warmup,
        measure_memory=False,
    )
    prio = run_prioritized_multi_order(
        solv_inst, "sol", focus_indices=(0, 1, 2), max_orders=6, seed=seed
    )

    solv_res = out["result"]["solvable_dispatch"]
    audit_res = out["result"]["deadlock_audit"]

    # Independent oracle re-verification directly on returned trajectories.
    oracle_solv_ok, oracle_sol, _, _ = _oracle_verify_serialized_plan(
        solv_inst, solv_ids, solv_res["paths"], "sol", solv_res["cost"]
    )
    cbs_byp_ok = (
        cbs_byp_res.status == "SOLVED"
        and cbs_byp_res.paths is not None
        and verify_solution(solv_inst, cbs_byp_res.paths, "sol", expected_cost=cbs_byp_res.cost)[0]
    )
    exact_optimal_match = bool(
        oracle_solv_ok and cbs_byp_ok and oracle_sol == cbs_byp_res.cost
    )

    remed_open = audit_res["remediations"]["open_blocked_bay"]
    remed_defer = audit_res["remediations"]["defer_core_amr"]
    remed_open_ok = False
    if isinstance(remed_open, dict) and remed_open.get("opened_bay") is not None:
        opened_coord = (int(remed_open["opened_bay"][0]), int(remed_open["opened_bay"][1]))
        reopened_floor = audit_floor.with_opened_bay(opened_coord)
        reopened_inst = MAPFInstance(
            reopened_floor.to_grid(),
            starts=[m.start for m in audit_missions],
            goals=[m.goal for m in audit_missions],
            name="oracle_reopened",
        )
        remed_open_ok, _, _, _ = _oracle_verify_serialized_plan(
            reopened_inst, audit_ids, remed_open.get("paths"), "sol", remed_open.get("cost")
        )
    remed_defer_ok = False
    if isinstance(remed_defer, dict) and remed_defer.get("deferred_amr_id") is not None:
        rem_missions = [
            m for m in audit_missions if m.amr_id != remed_defer["deferred_amr_id"]
        ]
        rem_inst = MAPFInstance(
            audit_floor.to_grid(),
            starts=[m.start for m in rem_missions],
            goals=[m.goal for m in rem_missions],
            name="oracle_deferred",
        )
        rem_ids = tuple(m.amr_id for m in rem_missions)
        remed_defer_ok, _, _, _ = _oracle_verify_serialized_plan(
            rem_inst, rem_ids, remed_defer.get("paths"), "sol", remed_defer.get("cost")
        )
    remediations_verified = int(remed_open_ok) + int(remed_defer_ok)

    oracle_distractors_isolated = _oracle_check_singleton_isolation(
        audit_res.get("meta_partition"),
        audit_ids,
        distractor_ids,
    )

    star_exp = int(star_solv_res.stats.high_level_expansions)
    byp_exp = int(cbs_byp_res.stats.high_level_expansions)
    nobyp_exp = int(cbs_nobyp_res.stats.high_level_expansions)
    exp_ratio_bypass = round(byp_exp / max(star_exp, 1), 3)
    exp_ratio_no_bypass = round(nobyp_exp / max(star_exp, 1), 3)

    quality_metrics: dict[str, Any] = {
        "solvable_oracle_verified": oracle_solv_ok,
        "exact_optimal_sol_match": exact_optimal_match,
        "cbs_star_solvable_cost": oracle_sol,
        "solvable_expansion_reduction_vs_cbs_bypass": exp_ratio_bypass,
        "solvable_expansion_reduction_vs_cbs_no_bypass": exp_ratio_no_bypass,
        "prioritized_orders_tried": int(prio["orders_tried"]),
        "prioritized_orders_solved": int(prio["orders_solved"]),
        "deadlock_certified": bool(
            audit_res["status"] == "NO_SOLUTION"
            and audit_res["deadlock_core_amrs"] == ["AMR-L1", "AMR-L2", "AMR-L3"]
        ),
        "baseline_cbs_certified_deadlock": cbs_dead_res.status == "NO_SOLUTION",
        "deadlock_max_meta_size": int(audit_res["stats"]["max_meta_agent_size"]),
        "distractor_aisles_isolated": oracle_distractors_isolated,
        "remediations_verified": remediations_verified,
    }

    speedup_vs_bypass = round(
        cbs_byp_perf["mean_ms"] / max(star_solv_perf["mean_ms"], 1e-6), 3
    )
    speedup_vs_no_bypass = round(
        cbs_nobyp_perf["mean_ms"] / max(star_solv_perf["mean_ms"], 1e-6), 3
    )
    baseline_report: dict[str, Any] = {
        "description": (
            "Apples-to-apples solvable comparison on prebuilt narrow-aisle MAPFInstance: "
            "StandardCBSSolver(use_bypass=True, cap=1000) and use_bypass=False ablation vs "
            "CBSStarSolver(use_bypass=True, cap=1000) over identical runs/warmup; deadlock audit "
            "(cap=250, min(runs, 5)) and 6-order PrioritizedPlanner reported separately."
        ),
        "baseline_mean_ms": cbs_byp_perf["mean_ms"],
        "baseline_p50_ms": cbs_byp_perf["p50_ms"],
        "baseline_p95_ms": cbs_byp_perf["p95_ms"],
        "baseline_peak_memory_kb": cbs_byp_perf["peak_memory_kb"],
        "cbs_star_solvable_peak_memory_kb": star_solv_perf["peak_memory_kb"],
        "speedup_vs_baseline": speedup_vs_bypass,
        "cbs_star_solvable_mean_ms": star_solv_perf["mean_ms"],
        "cbs_star_solvable_expansions": star_exp,
        "standard_cbs_bypass_mean_ms": cbs_byp_perf["mean_ms"],
        "standard_cbs_bypass_expansions": byp_exp,
        "standard_cbs_no_bypass_mean_ms": cbs_nobyp_perf["mean_ms"],
        "standard_cbs_no_bypass_expansions": nobyp_exp,
        "solvable_speedup_vs_cbs_bypass": speedup_vs_bypass,
        "solvable_speedup_vs_cbs_no_bypass": speedup_vs_no_bypass,
        "solvable_runs": runs,
        "deadlock_audit_comparison": {
            "cbs_star_certify_mean_ms": star_dead_perf["mean_ms"],
            "cbs_star_status": star_dead_res.status,
            "cbs_star_expansions": int(star_dead_res.stats.high_level_expansions),
            "cbs_star_max_meta_size": int(star_dead_res.stats.max_meta_agent_size),
            "standard_cbs_bypass_cap_mean_ms": cbs_dead_perf["mean_ms"],
            "standard_cbs_bypass_status": cbs_dead_res.status,
            "standard_cbs_bypass_expansions": int(cbs_dead_res.stats.high_level_expansions),
            "standard_cbs_cap": 250,
            "runs": deadlock_runs,
        },
        "prioritized_orders_tried": int(prio["orders_tried"]),
        "prioritized_orders_solved": int(prio["orders_solved"]),
    }

    return {
        "slug": "warehouse_amr_dispatch",
        "runs": runs,
        **perf,
        "quality_metrics": quality_metrics,
        "baseline": baseline_report,
    }


def _bench_fab(runs: int, warmup: int, seed: int) -> dict[str, Any]:
    _ = seed
    scenarios = build_default_fab_scenarios(background_bays=3)
    inter_layout, inter_transfers = scenarios["bay_interchange"]
    sat_layout, sat_transfers = scenarios["rail_saturation_audit"]

    inter_inst = MAPFInstance(
        inter_layout.to_grid(),
        starts=[t.start for t in inter_transfers],
        goals=[t.goal for t in inter_transfers],
        name=inter_layout.name,
    )
    inter_ids = tuple(t.oht_id for t in inter_transfers)
    sat_inst = MAPFInstance(
        sat_layout.to_grid(),
        starts=[t.start for t in sat_transfers],
        goals=[t.goal for t in sat_transfers],
        name=sat_layout.name,
    )
    sat_ids = tuple(t.oht_id for t in sat_transfers)
    bg_ids = tuple(t.oht_id for t in sat_transfers if t.bay != "litho_closed_loop")

    deadlock_runs = min(runs, 5)
    deadlock_warmup = min(warmup, 1)

    def primary_workload() -> dict[str, Any]:
        return run_fab_oht_interchange(
            background_bays=3,
            max_expansions=5000,
            compare_baselines=False,
        )

    def cbs_star_solvable() -> tuple[Any, Any]:
        r_sol = CBSStarSolver(objective="sol", use_bypass=True, max_expansions=1000).solve(
            inter_inst
        )
        r_ms = CBSStarSolver(objective="makespan", use_bypass=True, max_expansions=1000).solve(
            inter_inst
        )
        return (r_sol, r_ms)

    def standard_cbs_bypass_solvable() -> tuple[Any, Any]:
        r_sol = StandardCBSSolver(objective="sol", use_bypass=True, max_expansions=1000).solve(
            inter_inst
        )
        r_ms = StandardCBSSolver(objective="makespan", use_bypass=True, max_expansions=1000).solve(
            inter_inst
        )
        return (r_sol, r_ms)

    def standard_cbs_no_bypass_solvable() -> tuple[Any, Any]:
        r_sol = StandardCBSSolver(objective="sol", use_bypass=False, max_expansions=1000).solve(
            inter_inst
        )
        r_ms = StandardCBSSolver(objective="makespan", use_bypass=False, max_expansions=1000).solve(
            inter_inst
        )
        return (r_sol, r_ms)

    def cbs_star_saturation() -> Any:
        return CBSStarSolver(objective="sol", use_bypass=True, max_expansions=5000).solve(sat_inst)

    def standard_cbs_bypass_saturation() -> Any:
        return StandardCBSSolver(objective="sol", use_bypass=True, max_expansions=250).solve(
            sat_inst
        )

    perf, out = _time_workload(primary_workload, runs=runs, warmup=warmup, measure_memory=True)
    star_solv_perf, (star_sol, star_ms) = _time_workload(
        cbs_star_solvable, runs=runs, warmup=warmup, measure_memory=True
    )
    cbs_byp_perf, (cbs_byp_sol, cbs_byp_ms) = _time_workload(
        standard_cbs_bypass_solvable, runs=runs, warmup=warmup, measure_memory=True
    )
    cbs_nobyp_perf, (cbs_nobyp_sol, cbs_nobyp_ms) = _time_workload(
        standard_cbs_no_bypass_solvable,
        runs=runs,
        warmup=warmup,
        measure_memory=False,
    )
    star_sat_perf, star_sat_res = _time_workload(
        cbs_star_saturation, runs=deadlock_runs, warmup=deadlock_warmup, measure_memory=False
    )
    cbs_sat_perf, cbs_sat_res = _time_workload(
        standard_cbs_bypass_saturation,
        runs=deadlock_runs,
        warmup=deadlock_warmup,
        measure_memory=False,
    )

    sol_res = out["result"]["interchange_sol"]
    ms_res = out["result"]["interchange_makespan"]
    sat_res = out["result"]["saturation_audit"]

    oracle_sol_ok, oracle_sol_sol, _, oracle_sol_ms = _oracle_verify_serialized_plan(
        inter_inst, inter_ids, sol_res["paths"], "sol", sol_res["cost"]
    )
    oracle_ms_ok, oracle_ms_sol, _, oracle_ms_ms = _oracle_verify_serialized_plan(
        inter_inst, inter_ids, ms_res["paths"], "makespan", ms_res["cost"]
    )
    cbs_byp_sol_ok = (
        cbs_byp_sol.status == "SOLVED"
        and cbs_byp_sol.paths is not None
        and verify_solution(inter_inst, cbs_byp_sol.paths, "sol", expected_cost=cbs_byp_sol.cost)[0]
    )
    cbs_byp_ms_ok = (
        cbs_byp_ms.status == "SOLVED"
        and cbs_byp_ms.paths is not None
        and verify_solution(
            inter_inst, cbs_byp_ms.paths, "makespan", expected_cost=cbs_byp_ms.cost
        )[0]
    )
    exact_sol_match = bool(
        oracle_sol_ok and cbs_byp_sol_ok and oracle_sol_sol == cbs_byp_sol.cost
    )
    exact_ms_match = bool(
        oracle_ms_ok and cbs_byp_ms_ok and oracle_ms_ms == cbs_byp_ms.cost
    )
    objectives_distinct = bool(
        oracle_sol_ok
        and oracle_ms_ok
        and sol_res["paths"] != ms_res["paths"]
        and oracle_sol_sol is not None
        and oracle_ms_sol is not None
        and oracle_sol_ms is not None
        and oracle_ms_ms is not None
        and oracle_sol_sol < oracle_ms_sol
        and oracle_ms_ms < oracle_sol_ms
    )

    recovery = sat_res["lot_split_recovery"]
    oracle_recovery_ok = False
    if isinstance(recovery, dict) and recovery.get("deferred_oht_id") is not None:
        rem_transfers = [
            t for t in sat_transfers if t.oht_id != recovery["deferred_oht_id"]
        ]
        rec_inst = MAPFInstance(
            sat_layout.to_grid(),
            starts=[t.start for t in rem_transfers],
            goals=[t.goal for t in rem_transfers],
            name="oracle_fab_recovery",
        )
        rec_ids = tuple(t.oht_id for t in rem_transfers)
        oracle_recovery_ok, _, _, _ = _oracle_verify_serialized_plan(
            rec_inst, rec_ids, recovery.get("paths"), "sol", recovery.get("cost")
        )

    oracle_sol_slas_met = 0
    oracle_ms_slas_met = 0
    if oracle_sol_ok and oracle_ms_ok:
        sol_dec = _decode_serialized_paths(inter_ids, sol_res["paths"])
        ms_dec = _decode_serialized_paths(inter_ids, ms_res["paths"])
        assert sol_dec is not None and ms_dec is not None
        oracle_sol_slas_met = sum(
            1
            for i, tr in enumerate(inter_transfers)
            if agent_makespan(sol_dec[i], tr.goal) <= tr.sla_steps
        )
        oracle_ms_slas_met = sum(
            1
            for i, tr in enumerate(inter_transfers)
            if agent_makespan(ms_dec[i], tr.goal) <= tr.sla_steps
        )

    oracle_bg_isolated = _oracle_check_singleton_isolation(
        sat_res.get("meta_partition"),
        sat_ids,
        bg_ids,
    )

    star_inter_exp = (
        int(star_sol.stats.high_level_expansions) + int(star_ms.stats.high_level_expansions)
    )
    byp_inter_exp = (
        int(cbs_byp_sol.stats.high_level_expansions) + int(cbs_byp_ms.stats.high_level_expansions)
    )
    nobyp_inter_exp = (
        int(cbs_nobyp_sol.stats.high_level_expansions)
        + int(cbs_nobyp_ms.stats.high_level_expansions)
    )

    quality_metrics: dict[str, Any] = {
        "interchange_sol_oracle_verified": oracle_sol_ok,
        "interchange_makespan_oracle_verified": oracle_ms_ok,
        "interchange_objectives_distinct": objectives_distinct,
        "exact_optimal_sol_match": exact_sol_match,
        "exact_optimal_makespan_match": exact_ms_match,
        "interchange_sol_cost": oracle_sol_sol,
        "interchange_sol_makespan_cost": oracle_sol_ms,
        "interchange_makespan_cost": oracle_ms_ms,
        "interchange_makespan_sol_cost": oracle_ms_sol,
        "sol_bypasses_accepted": int(sol_res["stats"]["bypasses_accepted"]),
        "makespan_bypasses_accepted": int(ms_res["stats"]["bypasses_accepted"]),
        "interchange_expansion_reduction_vs_cbs_bypass": round(
            byp_inter_exp / max(star_inter_exp, 1), 3
        ),
        "interchange_expansion_reduction_vs_cbs_no_bypass": round(
            nobyp_inter_exp / max(star_inter_exp, 1), 3
        ),
        "sol_foup_slas_met": oracle_sol_slas_met,
        "makespan_foup_slas_met": oracle_ms_slas_met,
        "makespan_all_foup_slas_met": (
            oracle_ms_ok and oracle_ms_slas_met == len(inter_transfers)
        ),
        "saturation_deadlock_certified": bool(
            sat_res["status"] == "NO_SOLUTION"
            and sat_res["deadlock_core_ohts"] == ["OHT-S1", "OHT-S2", "OHT-S3"]
        ),
        "baseline_cbs_certified_saturation": cbs_sat_res.status == "NO_SOLUTION",
        "saturation_max_meta_size": int(sat_res["stats"]["max_meta_agent_size"]),
        "background_bays_isolated": oracle_bg_isolated,
        "lot_split_recovery_verified": oracle_recovery_ok,
    }

    speedup_vs_bypass = round(
        cbs_byp_perf["mean_ms"] / max(star_solv_perf["mean_ms"], 1e-6), 3
    )
    speedup_vs_no_bypass = round(
        cbs_nobyp_perf["mean_ms"] / max(star_solv_perf["mean_ms"], 1e-6), 3
    )
    baseline_report: dict[str, Any] = {
        "description": (
            "Apples-to-apples solvable comparison on prebuilt dual-bay interchange MAPFInstance "
            "(SOL + makespan): StandardCBSSolver(use_bypass=True, cap=1000) and use_bypass=False "
            "ablation vs CBSStarSolver(use_bypass=True, cap=1000) over identical runs/warmup; "
            "closed-loop rail saturation audit (cap=250, min(runs, 5)) reported separately."
        ),
        "baseline_mean_ms": cbs_byp_perf["mean_ms"],
        "baseline_p50_ms": cbs_byp_perf["p50_ms"],
        "baseline_p95_ms": cbs_byp_perf["p95_ms"],
        "baseline_peak_memory_kb": cbs_byp_perf["peak_memory_kb"],
        "cbs_star_solvable_peak_memory_kb": star_solv_perf["peak_memory_kb"],
        "speedup_vs_baseline": speedup_vs_bypass,
        "cbs_star_solvable_mean_ms": star_solv_perf["mean_ms"],
        "cbs_star_solvable_expansions": star_inter_exp,
        "standard_cbs_bypass_mean_ms": cbs_byp_perf["mean_ms"],
        "standard_cbs_bypass_expansions": byp_inter_exp,
        "standard_cbs_no_bypass_mean_ms": cbs_nobyp_perf["mean_ms"],
        "standard_cbs_no_bypass_expansions": nobyp_inter_exp,
        "solvable_speedup_vs_cbs_bypass": speedup_vs_bypass,
        "solvable_speedup_vs_cbs_no_bypass": speedup_vs_no_bypass,
        "solvable_runs": runs,
        "deadlock_audit_comparison": {
            "cbs_star_certify_mean_ms": star_sat_perf["mean_ms"],
            "cbs_star_status": star_sat_res.status,
            "cbs_star_expansions": int(star_sat_res.stats.high_level_expansions),
            "cbs_star_max_meta_size": int(star_sat_res.stats.max_meta_agent_size),
            "standard_cbs_bypass_cap_mean_ms": cbs_sat_perf["mean_ms"],
            "standard_cbs_bypass_status": cbs_sat_res.status,
            "standard_cbs_bypass_expansions": int(cbs_sat_res.stats.high_level_expansions),
            "standard_cbs_cap": 250,
            "runs": deadlock_runs,
        },
    }

    return {
        "slug": "fab_oht_interchange",
        "runs": runs,
        **perf,
        "quality_metrics": quality_metrics,
        "baseline": baseline_report,
    }


def _bench_hospital(runs: int, warmup: int, seed: int) -> dict[str, Any]:
    scenarios = build_default_hospital_scenarios(ward_wings=3)
    mo_layout, mo_orders = scenarios["multi_objective"]
    dock_layout, dock_orders = scenarios["dock_yield"]
    air_layout, air_orders = scenarios["airlock_staging"]

    mo_inst = MAPFInstance(
        mo_layout.to_grid(),
        starts=[o.start for o in mo_orders],
        goals=[o.goal for o in mo_orders],
        name=mo_layout.name,
    )
    mo_ids = tuple(o.courier_id for o in mo_orders)
    dock_inst = MAPFInstance(
        dock_layout.to_grid(),
        starts=[o.start for o in dock_orders],
        goals=[o.goal for o in dock_orders],
        name=dock_layout.name,
    )
    dock_ids = tuple(o.courier_id for o in dock_orders)
    air_inst = MAPFInstance(
        air_layout.to_grid(),
        starts=[o.start for o in air_orders],
        goals=[o.goal for o in air_orders],
        name=air_layout.name,
    )
    air_ids = tuple(o.courier_id for o in air_orders)
    ward_ids = tuple(o.courier_id for o in air_orders if o.ward != "sterile_airlock")

    deadlock_runs = min(runs, 5)
    deadlock_warmup = min(warmup, 1)

    def primary_workload() -> dict[str, Any]:
        return run_hospital_courier_staging(
            ward_wings=3,
            max_expansions=5000,
            compare_baselines=False,
        )

    def _run_solvable_suite(solver_cls: type[CBSStarSolver] | type[StandardCBSSolver], use_bypass: bool) -> dict[str, Any]:
        mo_results = {
            obj: solver_cls(objective=obj, use_bypass=use_bypass, max_expansions=1000).solve(
                mo_inst
            )
            for obj in ("sol", "soc", "makespan")
        }
        dock_sol = solver_cls(objective="sol", use_bypass=use_bypass, max_expansions=1000).solve(
            dock_inst
        )
        return {"mo": mo_results, "dock_sol": dock_sol}

    def cbs_star_solvable() -> dict[str, Any]:
        return _run_solvable_suite(CBSStarSolver, use_bypass=True)

    def standard_cbs_bypass_solvable() -> dict[str, Any]:
        return _run_solvable_suite(StandardCBSSolver, use_bypass=True)

    def standard_cbs_no_bypass_solvable() -> dict[str, Any]:
        return _run_solvable_suite(StandardCBSSolver, use_bypass=False)

    def cbs_star_airlock() -> Any:
        return CBSStarSolver(objective="sol", use_bypass=True, max_expansions=5000).solve(air_inst)

    def standard_cbs_bypass_airlock() -> Any:
        return StandardCBSSolver(objective="sol", use_bypass=True, max_expansions=250).solve(
            air_inst
        )

    perf, out = _time_workload(primary_workload, runs=runs, warmup=warmup, measure_memory=True)
    star_solv_perf, star_solv = _time_workload(
        cbs_star_solvable, runs=runs, warmup=warmup, measure_memory=True
    )
    cbs_byp_perf, cbs_byp = _time_workload(
        standard_cbs_bypass_solvable, runs=runs, warmup=warmup, measure_memory=True
    )
    cbs_nobyp_perf, cbs_nobyp = _time_workload(
        standard_cbs_no_bypass_solvable,
        runs=runs,
        warmup=warmup,
        measure_memory=False,
    )
    star_air_perf, star_air_res = _time_workload(
        cbs_star_airlock, runs=deadlock_runs, warmup=deadlock_warmup, measure_memory=False
    )
    cbs_air_perf, cbs_air_res = _time_workload(
        standard_cbs_bypass_airlock,
        runs=deadlock_runs,
        warmup=deadlock_warmup,
        measure_memory=False,
    )
    prio_dock = run_prioritized_multi_order(
        dock_inst, "sol", focus_indices=(0, 1, 2), max_orders=6, seed=seed
    )

    mo_res = out["result"]["multi_objective"]
    dock_res = out["result"]["dock_yield"]
    air_res = out["result"]["airlock_staging"]
    cbs_mo = cbs_byp["mo"]
    cbs_dock = cbs_byp["dock_sol"]

    # Independently re-verify all 3 objective policies directly from returned paths.
    oracle_mo: dict[str, tuple[bool, int | None, int | None, int | None]] = {}
    for obj in ("sol", "soc", "makespan"):
        pol = mo_res["policies"][obj]
        oracle_mo[obj] = _oracle_verify_serialized_plan(
            mo_inst, mo_ids, pol["paths"], obj, pol["cost"]  # type: ignore[arg-type]
        )

    all_three_ok = all(oracle_mo[o][0] for o in ("sol", "soc", "makespan"))
    strictly_separated = False
    if all_three_ok:
        _, sol_sol, sol_soc, sol_ms = oracle_mo["sol"]
        _, soc_sol, soc_soc, soc_ms = oracle_mo["soc"]
        _, ms_sol, ms_soc, ms_ms = oracle_mo["makespan"]
        assert (
            sol_sol is not None
            and soc_sol is not None
            and ms_sol is not None
            and sol_soc is not None
            and soc_soc is not None
            and ms_soc is not None
            and sol_ms is not None
            and soc_ms is not None
            and ms_ms is not None
        )
        strictly_separated = (
            sol_sol < soc_sol
            and sol_sol < ms_sol
            and soc_soc < sol_soc
            and soc_soc < ms_soc
            and ms_ms < sol_ms
            and ms_ms < soc_ms
        )

    cbs_mo_ok = all(
        cbs_mo[obj].status == "SOLVED"
        and cbs_mo[obj].paths is not None
        and verify_solution(
            mo_inst,
            cbs_mo[obj].paths,
            obj,  # type: ignore[arg-type]
            expected_cost=cbs_mo[obj].cost,
        )[0]
        for obj in ("sol", "soc", "makespan")
    )
    cbs_dock_ok = (
        cbs_dock.status == "SOLVED"
        and cbs_dock.paths is not None
        and verify_solution(dock_inst, cbs_dock.paths, "sol", expected_cost=cbs_dock.cost)[0]
    )

    oracle_dock_ok, oracle_dock_sol, _, _ = _oracle_verify_serialized_plan(
        dock_inst, dock_ids, dock_res["paths_sol"], "sol", dock_res["sol_cost"]
    )
    oracle_dock_soc_ok, _, oracle_dock_soc, _ = _oracle_verify_serialized_plan(
        dock_inst, dock_ids, dock_res.get("paths_soc"), "soc", dock_res["soc_cost"]
    )
    exact_dock_sol_match = bool(
        oracle_dock_ok and cbs_dock_ok and oracle_dock_sol == cbs_dock.cost
    )
    exact_all_mo_match = bool(
        all_three_ok
        and cbs_mo_ok
        and oracle_mo["sol"][1] == cbs_mo["sol"].cost
        and oracle_mo["soc"][2] == cbs_mo["soc"].cost
        and oracle_mo["makespan"][3] == cbs_mo["makespan"].cost
        and exact_dock_sol_match
    )
    oracle_dock_step_offs = 0
    if oracle_dock_ok:
        dock_dec = _decode_serialized_paths(dock_ids, dock_res["paths_sol"])
        assert dock_dec is not None
        for idx, order in enumerate(dock_orders):
            if order.start == order.goal:
                p = dock_dec[idx]
                oracle_dock_step_offs += sum(
                    1 for t in range(len(p) - 1) if p[t] == order.goal and p[t + 1] != order.goal
                )

    # Strictly validate two-wave partition completeness, non-emptiness, duplicate-freeness,
    # disjointness, AND independent trajectory verification without trusting self-reported flags.
    two_wave = air_res.get("two_wave_staging")
    two_wave_ok = False
    if (
        isinstance(two_wave, Mapping)
        and isinstance(two_wave.get("wave1"), Mapping)
        and isinstance(two_wave.get("wave2"), Mapping)
    ):
        raw_w1 = two_wave["wave1"].get("courier_ids")
        raw_w2 = two_wave["wave2"].get("courier_ids")
        w1_valid_seq = (
            not isinstance(raw_w1, (str, bytes))
            and isinstance(raw_w1, Sequence)
            and len(raw_w1) > 0
            and all(isinstance(cid, str) and bool(cid.strip()) for cid in raw_w1)
        )
        w2_valid_seq = (
            not isinstance(raw_w2, (str, bytes))
            and isinstance(raw_w2, Sequence)
            and len(raw_w2) > 0
            and all(isinstance(cid, str) and bool(cid.strip()) for cid in raw_w2)
        )
        if w1_valid_seq and w2_valid_seq:
            w1_ids = list(raw_w1)
            w2_ids = list(raw_w2)
            w1_set = set(w1_ids)
            w2_set = set(w2_ids)
            order_by_id = {o.courier_id: o for o in air_orders}
            expected_ids = set(order_by_id)
            partition_valid = (
                len(w1_set) == len(w1_ids)
                and len(w2_set) == len(w2_ids)
                and w1_set.isdisjoint(w2_set)
                and (w1_set | w2_set) == expected_ids
            )
            if partition_valid:
                w1_inst = MAPFInstance(
                    air_layout.to_grid(),
                    starts=[order_by_id[cid].start for cid in w1_ids],
                    goals=[order_by_id[cid].goal for cid in w1_ids],
                    name="oracle_wave1",
                )
                w2_inst = MAPFInstance(
                    air_layout.to_grid(),
                    starts=[order_by_id[cid].start for cid in w2_ids],
                    goals=[order_by_id[cid].goal for cid in w2_ids],
                    name="oracle_wave2",
                )
                w1_ok, _, _, _ = _oracle_verify_serialized_plan(
                    w1_inst,
                    w1_ids,
                    two_wave["wave1"].get("paths"),
                    "sol",
                    two_wave["wave1"].get("cost"),
                )
                w2_ok, _, _, _ = _oracle_verify_serialized_plan(
                    w2_inst,
                    w2_ids,
                    two_wave["wave2"].get("paths"),
                    "sol",
                    two_wave["wave2"].get("cost"),
                )
                two_wave_ok = bool(w1_ok and w2_ok)

    oracle_wards_isolated = _oracle_check_singleton_isolation(
        air_res.get("meta_partition"),
        air_ids,
        ward_ids,
    )

    def _suite_expansions(suite_out: dict[str, Any]) -> int:
        return int(suite_out["dock_sol"].stats.high_level_expansions) + sum(
            int(suite_out["mo"][o].stats.high_level_expansions)
            for o in ("sol", "soc", "makespan")
        )

    star_solv_exp = _suite_expansions(star_solv)
    byp_solv_exp = _suite_expansions(cbs_byp)
    nobyp_solv_exp = _suite_expansions(cbs_nobyp)

    quality_metrics: dict[str, Any] = {
        "all_three_objectives_oracle_verified": all_three_ok,
        "objectives_strictly_separated": strictly_separated,
        "exact_optimal_all_objectives_match": exact_all_mo_match,
        "exact_optimal_dock_sol_match": exact_dock_sol_match,
        "optimal_sol_cost": oracle_mo["sol"][1],
        "optimal_soc_cost": oracle_mo["soc"][2],
        "optimal_makespan_cost": oracle_mo["makespan"][3],
        "dock_yield_oracle_verified": oracle_dock_ok,
        "dock_yield_soc_oracle_verified": oracle_dock_soc_ok,
        "dock_yield_sol_cost": oracle_dock_sol,
        "dock_yield_soc_cost": oracle_dock_soc,
        "dock_step_off_events": oracle_dock_step_offs,
        "solvable_expansion_reduction_vs_cbs_bypass": round(
            byp_solv_exp / max(star_solv_exp, 1), 3
        ),
        "solvable_expansion_reduction_vs_cbs_no_bypass": round(
            nobyp_solv_exp / max(star_solv_exp, 1), 3
        ),
        "prioritized_dock_default_failed": prio_dock["default_order_status"] != "SOLVED",
        "prioritized_dock_orders_solved": int(prio_dock["orders_solved"]),
        "airlock_deadlock_certified": bool(
            air_res["single_wave_status"] == "NO_SOLUTION"
            and air_res["deadlock_core_couriers"] == ["CR-AIR-E", "CR-AIR-S", "CR-AIR-V"]
        ),
        "baseline_cbs_certified_airlock": cbs_air_res.status == "NO_SOLUTION",
        "airlock_max_meta_size": int(air_res["stats"]["max_meta_agent_size"]),
        "ward_wings_isolated": oracle_wards_isolated,
        "two_wave_staging_oracle_verified": two_wave_ok,
    }

    speedup_vs_bypass = round(
        cbs_byp_perf["mean_ms"] / max(star_solv_perf["mean_ms"], 1e-6), 3
    )
    speedup_vs_no_bypass = round(
        cbs_nobyp_perf["mean_ms"] / max(star_solv_perf["mean_ms"], 1e-6), 3
    )
    baseline_report: dict[str, Any] = {
        "description": (
            "Apples-to-apples solvable comparison on prebuilt multi-objective (SOL/SOC/makespan) "
            "+ dock-yield (SOL) MAPFInstances over identical runs/warmup (dock-yield SOC is "
            "excluded from symmetric solvable timing because StandardCBSSolver(use_bypass=True, "
            "cap=1000) hits NODE_LIMIT on dock-yield SOC): StandardCBSSolver(use_bypass=True, "
            "cap=1000) and use_bypass=False ablation vs CBSStarSolver(use_bypass=True, cap=1000); "
            "sterile airlock deadlock audit (cap=250, min(runs, 5)) and 6-order PrioritizedPlanner "
            "reported separately."
        ),
        "baseline_mean_ms": cbs_byp_perf["mean_ms"],
        "baseline_p50_ms": cbs_byp_perf["p50_ms"],
        "baseline_p95_ms": cbs_byp_perf["p95_ms"],
        "baseline_peak_memory_kb": cbs_byp_perf["peak_memory_kb"],
        "cbs_star_solvable_peak_memory_kb": star_solv_perf["peak_memory_kb"],
        "speedup_vs_baseline": speedup_vs_bypass,
        "cbs_star_solvable_mean_ms": star_solv_perf["mean_ms"],
        "cbs_star_solvable_expansions": star_solv_exp,
        "standard_cbs_bypass_mean_ms": cbs_byp_perf["mean_ms"],
        "standard_cbs_bypass_expansions": byp_solv_exp,
        "standard_cbs_no_bypass_mean_ms": cbs_nobyp_perf["mean_ms"],
        "standard_cbs_no_bypass_expansions": nobyp_solv_exp,
        "solvable_speedup_vs_cbs_bypass": speedup_vs_bypass,
        "solvable_speedup_vs_cbs_no_bypass": speedup_vs_no_bypass,
        "standard_cbs_dock_expansions": int(cbs_dock.stats.high_level_expansions),
        "solvable_runs": runs,
        "deadlock_audit_comparison": {
            "cbs_star_certify_mean_ms": star_air_perf["mean_ms"],
            "cbs_star_status": star_air_res.status,
            "cbs_star_expansions": int(star_air_res.stats.high_level_expansions),
            "cbs_star_max_meta_size": int(star_air_res.stats.max_meta_agent_size),
            "standard_cbs_bypass_cap_mean_ms": cbs_air_perf["mean_ms"],
            "standard_cbs_bypass_status": cbs_air_res.status,
            "standard_cbs_bypass_expansions": int(cbs_air_res.stats.high_level_expansions),
            "standard_cbs_cap": 250,
            "runs": deadlock_runs,
        },
        "prioritized_orders_tried": int(prio_dock["orders_tried"]),
        "prioritized_orders_solved": int(prio_dock["orders_solved"]),
    }

    return {
        "slug": "hospital_courier_staging",
        "runs": runs,
        **perf,
        "quality_metrics": quality_metrics,
        "baseline": baseline_report,
    }


_BENCHMARK_DISPATCH: dict[str, Callable[[int, int, int], dict[str, Any]]] = {
    "warehouse_amr_dispatch": _bench_warehouse,
    "fab_oht_interchange": _bench_fab,
    "hospital_courier_staging": _bench_hospital,
}


def run_benchmarks(
    *,
    runs: int = 20,
    seed: int = 42,
    warmup: int = 2,
    use_cases: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run offline benchmarks across all (or selected) practical CBS* use cases."""
    n_runs = require_positive_int(runs, "runs")
    if not is_strict_int(seed):
        raise ValueError(f"seed must be an integer, got {seed!r}.")
    n_warmup = require_non_negative_int(warmup, "warmup")

    if use_cases is None:
        selected = USE_CASE_SLUGS
    else:
        if (
            isinstance(use_cases, (str, bytes))
            or not isinstance(use_cases, Sequence)
            or len(use_cases) == 0
        ):
            raise ValueError("use_cases must be a non-empty sequence of use-case slugs.")
        selected_list: list[str] = []
        seen: set[str] = set()
        for slug in use_cases:
            if not isinstance(slug, str) or slug not in _BENCHMARK_DISPATCH:
                raise KeyError(
                    f"Unknown use case {slug!r}. Available: {', '.join(USE_CASE_SLUGS)}."
                )
            if slug not in seen:
                seen.add(slug)
                selected_list.append(slug)
        selected = tuple(selected_list)

    # Use `seed` deterministically to order benchmark execution and prioritized sweeps,
    # while emitting the returned report in canonical `selected` order.
    rng = random.Random(int(seed))
    exec_order = list(selected)
    if len(exec_order) > 1:
        rng.shuffle(exec_order)

    by_slug: dict[str, dict[str, Any]] = {}
    for slug in exec_order:
        by_slug[slug] = _BENCHMARK_DISPATCH[slug](n_runs, n_warmup, int(seed))
    results = [by_slug[slug] for slug in selected]

    return {
        "seed": int(seed),
        "runs": n_runs,
        "warmup": n_warmup,
        "execution_order": exec_order,
        "benchmarks": results,
    }


def _format_human_table(payload: dict[str, Any]) -> str:
    lines = [
        f"CBS* Practical Use-Case Benchmarks (runs={payload['runs']}, warmup={payload['warmup']}, seed={payload['seed']})",
        "-" * 116,
        f"{'Use Case':<28} {'Workflow':>9} {'p50(ms)':>8} {'p95(ms)':>8} "
        f"{'Ops/s':>7} {'PeakKB':>8} {'SolvCBS*':>9} {'CBS+Byp':>9} {'Speedup':>8}",
        "-" * 116,
    ]
    for b in payload["benchmarks"]:
        base = b["baseline"]
        lines.append(
            f"{b['slug']:<28} {b['mean_ms']:>9.2f} {b['p50_ms']:>8.2f} {b['p95_ms']:>8.2f} "
            f"{b['ops_per_sec']:>7.1f} {b['peak_memory_kb']:>8.1f} "
            f"{base['cbs_star_solvable_mean_ms']:>9.2f} {base['standard_cbs_bypass_mean_ms']:>9.2f} "
            f"{base['solvable_speedup_vs_cbs_bypass']:>7.2f}x"
        )
    lines.append("-" * 116)
    for b in payload["benchmarks"]:
        qm = b["quality_metrics"]
        lines.append(f"[{b['slug']}] oracle quality: " + ", ".join(f"{k}={qm[k]}" for k in sorted(qm)))
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.bench_use_cases",
        description="Run offline latency, memory, and oracle-verified quality benchmarks for CBS* use cases.",
    )
    parser.add_argument("--runs", type=int, default=20, help="Measured repetitions per use case (default: 20).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup runs before timing (default: 2).")
    parser.add_argument(
        "--use-case",
        dest="use_case",
        default=None,
        help=f"Optional single use-case slug ({', '.join(USE_CASE_SLUGS)}).",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        selected = [args.use_case] if args.use_case is not None else None
        payload = run_benchmarks(
            runs=args.runs,
            seed=args.seed,
            warmup=args.warmup,
            use_cases=selected,
        )
    except (KeyError, ValueError, TypeError) as exc:
        msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
        print(f"Error: {msg}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_format_human_table(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
