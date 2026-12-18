"""Use Case 3: Hospital Autonomous Courier Multi-Objective & Airlock Staging Coordinator.

Models autonomous pharmacy and STAT lab couriers navigating hospital ward corridors,
recessed delivery-dock alcoves, and a T-shaped sterile airlock with a 2-cell
decontamination vestibule. Exercises CBS* across three integrated clinical workflows:

1. Multi-objective policy trade-off (`SOL` vs `SOC` vs `MAKESPAN`): optimizes the exact
   same two-wing hospital floor under all three CBS* objectives, proving strict
   separation between energy/active-step cost (`SOL`), average delivery arrival (`SOC`),
   and worst-case STAT completion (`MAKESPAN`), all verified via `verify_solution`.
2. `SafeTerminal` parked-dock yield: plans an ICU ward corridor where a parked pharmacy
   courier must temporarily step off its goal dock into an adjacent alcove (twice) so
   opposing STAT couriers can pass, verifying delayed-goal constraints and SOL free-wait
   semantics.
3. Certified sterile-airlock deadlock & minimal two-wave staging: certifies `NO_SOLUTION`
   on an over-subscribed T-shaped sterile airlock without coupling independent ward wings
   (`max_meta_agent_size == 3`), then automatically splits only the minimal conflicting
   non-STAT airlock courier into Wave 2 while keeping all STAT couriers and wards in Wave 1.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Any, Sequence

from cbs_star import (
    CBSStarSolver,
    Coord,
    GridMap,
    MAPFInstance,
    Objective,
    StandardCBSSolver,
    agent_makespan,
)

from ._common import (
    extract_coupled_groups,
    extract_deterministic_stats,
    format_domain_diagnosis,
    map_meta_partition,
    require_bool,
    require_non_empty_str,
    require_non_negative_int,
    require_positive_int,
    run_prioritized_multi_order,
    serialize_paths,
    validate_ascii_rows,
    validate_coord,
    validate_objective_arg,
    verify_plan_oracle,
)

SLUG = "hospital_courier_staging"
TITLE = "Hospital Autonomous Courier Multi-Objective & Airlock Staging Coordinator"
SUMMARY = (
    "Balances SOL, SOC, and makespan policies across hospital pharmacy/STAT couriers, "
    "coordinates SafeTerminal parked-dock yields, certifies sterile airlock deadlocks "
    "without coupling independent wards, and generates verified minimal two-wave staging."
)


@dataclass(frozen=True)
class CourierOrder:
    """Single autonomous hospital pharmacy or STAT lab courier delivery order."""

    courier_id: str
    order_id: str
    start: Coord
    goal: Coord
    ward: str
    stat_priority: bool = False

    def __post_init__(self) -> None:
        require_non_empty_str(self.courier_id, "courier_id")
        require_non_empty_str(self.order_id, "order_id")
        validate_coord(self.start, f"CourierOrder({self.courier_id}).start")
        validate_coord(self.goal, f"CourierOrder({self.courier_id}).goal")
        require_non_empty_str(self.ward, "ward")
        require_bool(self.stat_priority, f"CourierOrder({self.courier_id}).stat_priority")


@dataclass(frozen=True)
class HospitalWingLayout:
    """Immutable hospital floor corridor and airlock layout."""

    name: str
    ascii_rows: tuple[str, ...]

    def __post_init__(self) -> None:
        require_non_empty_str(self.name, "HospitalWingLayout.name")
        rows = validate_ascii_rows(self.ascii_rows, "HospitalWingLayout.ascii_rows")
        object.__setattr__(self, "ascii_rows", rows)

    def to_grid(self) -> GridMap:
        return GridMap.from_ascii(self.ascii_rows)


def _validate_layout_and_orders(
    layout: object,
    orders: object,
) -> tuple[HospitalWingLayout, tuple[CourierOrder, ...], MAPFInstance, tuple[str, ...]]:
    if not isinstance(layout, HospitalWingLayout):
        raise TypeError(f"layout must be a HospitalWingLayout, got {type(layout).__name__}.")
    if isinstance(orders, (str, bytes)) or not isinstance(orders, Sequence) or len(orders) == 0:
        raise ValueError("orders must be a non-empty sequence of CourierOrder objects.")

    validated: list[CourierOrder] = []
    seen_couriers: set[str] = set()
    seen_orders: set[str] = set()
    for idx, order in enumerate(orders):
        if not isinstance(order, CourierOrder):
            raise TypeError(f"orders[{idx}] must be a CourierOrder, got {type(order).__name__}.")
        if order.courier_id in seen_couriers:
            raise ValueError(f"Duplicate courier_id {order.courier_id!r} in orders.")
        if order.order_id in seen_orders:
            raise ValueError(f"Duplicate order_id {order.order_id!r} in orders.")
        seen_couriers.add(order.courier_id)
        seen_orders.add(order.order_id)
        validated.append(order)

    grid = layout.to_grid()
    instance = MAPFInstance(
        grid=grid,
        starts=[o.start for o in validated],
        goals=[o.goal for o in validated],
        name=layout.name,
        metadata={
            "domain": SLUG,
            "wards": sorted({o.ward for o in validated}),
        },
    )
    return (layout, tuple(validated), instance, tuple(o.courier_id for o in validated))


def _count_dock_step_offs(
    orders: Sequence[CourierOrder],
    paths: dict[int, tuple[Coord, ...]],
) -> dict[str, int]:
    """Count explicit step-off events for parked couriers whose start == goal."""
    events: dict[str, int] = {}
    for idx, order in enumerate(orders):
        if order.start != order.goal:
            continue
        path = paths[idx]
        step_offs = sum(
            1
            for t in range(len(path) - 1)
            if path[t] == order.goal and path[t + 1] != order.goal
        )
        events[order.courier_id] = step_offs
    return {k: events[k] for k in sorted(events)}


def build_default_hospital_scenarios(
    ward_wings: int = 3,
) -> dict[str, tuple[HospitalWingLayout, tuple[CourierOrder, ...]]]:
    """Build default multi-objective, SafeTerminal dock-yield, and sterile airlock scenarios."""
    k = require_non_negative_int(ward_wings, "ward_wings")

    # 1. Multi-objective two-wing floor (strictly separates SOL, SOC, and MAKESPAN):
    #    - Upper ICU wing: parked dock (1,5) with alcove (0,5), STAT courier (1,0)->(1,6),
    #      and a longer lower service bypass corridor (row 3).
    #    - Lower Lab wing: horizontal STAT corridor (7,0)->(7,7) crossed by two routine
    #      vertical chutes (5,2)->(8,2) and (5,6)->(8,4).
    mo_layout = HospitalWingLayout(
        name="hospital_icu_lab_multi_objective",
        ascii_rows=(
            "#####.#.",
            ".......#",
            ".#####.#",
            ".......#",
            "########",
            "##.#...#",
            "##.#.###",
            "........",
            "##.#.###",
        ),
    )
    mo_orders = (
        CourierOrder("CR-ICU-DOCK", "ORD-101", (1, 5), (1, 5), ward="icu_wing", stat_priority=False),
        CourierOrder("CR-ICU-STAT", "ORD-102", (1, 0), (1, 6), ward="icu_wing", stat_priority=True),
        CourierOrder("CR-LAB-R1", "ORD-103", (5, 2), (8, 2), ward="lab_wing", stat_priority=False),
        CourierOrder("CR-LAB-R2", "ORD-104", (5, 6), (8, 4), ward="lab_wing", stat_priority=False),
        CourierOrder("CR-LAB-STAT", "ORD-105", (7, 0), (7, 7), ward="lab_wing", stat_priority=True),
    )

    # 2. SafeTerminal parked-dock yield: single ICU corridor with dual alcoves (0,1) & (0,4).
    #    Parked pharmacy courier CR-DOCK-01 at (1,4) must step off twice to allow opposing
    #    STAT couriers through while waiting at its goal at zero SOL cost between yields.
    dock_layout = HospitalWingLayout(
        name="hospital_icu_parked_dock_yield",
        ascii_rows=(
            "#.##.#",
            "......",
        ),
    )
    dock_orders = (
        CourierOrder("CR-DOCK-01", "ORD-201", (1, 4), (1, 4), ward="icu_corridor", stat_priority=False),
        CourierOrder("CR-STAT-E", "ORD-202", (1, 0), (1, 5), ward="icu_corridor", stat_priority=True),
        CourierOrder("CR-STAT-W", "ORD-203", (1, 5), (1, 0), ward="icu_corridor", stat_priority=True),
    )

    # 3. T-shaped sterile airlock with a 2-cell east decontamination vestibule (5 cells:
    #    north wing (0,2), south wing (2,2), junction (1,2), inner/outer vestibule (1,3)-(1,4))
    #    alongside `ward_wings` varied independent hospital ward corridors.
    air_rows: list[str] = [
        "##.###",
        "##...#",
        "##.###",
    ]
    air_orders: list[CourierOrder] = [
        CourierOrder("CR-AIR-V", "ORD-301", (1, 3), (1, 4), ward="sterile_airlock", stat_priority=True),
        CourierOrder("CR-AIR-E", "ORD-302", (1, 4), (1, 3), ward="sterile_airlock", stat_priority=False),
        CourierOrder("CR-AIR-N", "ORD-303", (0, 2), (2, 2), ward="sterile_airlock", stat_priority=True),
        CourierOrder("CR-AIR-S", "ORD-304", (2, 2), (0, 2), ward="sterile_airlock", stat_priority=True),
    ]
    ward_specs = (
        (".....#", 0, 4),
        ("#.....", 5, 1),
        ("......", 0, 5),
    )
    for w in range(k):
        air_rows.append("######")
        r_idx = len(air_rows)
        pattern, s_col, g_col = ward_specs[w % len(ward_specs)]
        air_rows.append(pattern)
        air_orders.append(
            CourierOrder(
                courier_id=f"CR-WARD-{w + 1}",
                order_id=f"ORD-4{w + 1:02d}",
                start=(r_idx, s_col),
                goal=(r_idx, g_col),
                ward=f"ward_wing_{w + 1}",
                stat_priority=(w == 0),
            )
        )
    air_layout = HospitalWingLayout(
        name=f"hospital_sterile_airlock_k{k}",
        ascii_rows=tuple(air_rows),
    )

    return {
        "multi_objective": (mo_layout, mo_orders),
        "dock_yield": (dock_layout, dock_orders),
        "airlock_staging": (air_layout, tuple(air_orders)),
    }


def compare_courier_objectives(
    layout: HospitalWingLayout,
    orders: Sequence[CourierOrder],
    *,
    max_expansions: int = 5000,
    compare_baselines: bool = False,
) -> dict[str, Any]:
    """Compare SOL, SOC, and makespan CBS* policies on the same hospital courier workload."""
    cap = require_positive_int(max_expansions, "max_expansions")
    cmp_base = require_bool(compare_baselines, "compare_baselines")
    val_layout, val_orders, instance, agent_ids = _validate_layout_and_orders(layout, orders)

    objectives: tuple[Objective, ...] = ("sol", "soc", "makespan")
    policies: dict[str, dict[str, Any]] = {}

    for obj in objectives:
        res = CBSStarSolver(objective=obj, use_bypass=True, max_expansions=cap).solve(instance)
        verification: dict[str, Any]
        stat_arrivals: dict[str, int] = {}
        dock_events: dict[str, int] = {}
        serialized_paths: dict[str, list[list[int]]] | None = None

        if res.status == "SOLVED" and res.paths is not None:
            verification = verify_plan_oracle(instance, res.paths, obj, expected_cost=res.cost)
            serialized_paths = serialize_paths(agent_ids, res.paths)
            if verification["verified"]:
                dock_events = _count_dock_step_offs(val_orders, res.paths)
                for idx, order in enumerate(val_orders):
                    if order.stat_priority:
                        stat_arrivals[order.courier_id] = int(
                            agent_makespan(res.paths[idx], order.goal)
                        )
                stat_arrivals = {k: stat_arrivals[k] for k in sorted(stat_arrivals)}
        else:
            verification = {
                "verified": False,
                "message": f"No solution produced (status={res.status}).",
                "sol_cost": None,
                "soc_cost": None,
                "makespan_cost": None,
            }

        cbs_match: bool | None = None
        if cmp_base:
            cbs_res = StandardCBSSolver(
                objective=obj, use_bypass=True, max_expansions=cap
            ).solve(instance)
            cbs_ok = (
                cbs_res.status == "SOLVED"
                and cbs_res.paths is not None
                and verify_plan_oracle(instance, cbs_res.paths, obj, expected_cost=cbs_res.cost)[
                    "verified"
                ]
            )
            cbs_match = res.status == "SOLVED" and cbs_ok and res.cost == cbs_res.cost

        policies[obj] = {
            "objective": obj,
            "status": res.status,
            "cost": res.cost,
            "verification": verification,
            "stat_arrival_times": stat_arrivals,
            "max_stat_arrival": max(stat_arrivals.values()) if stat_arrivals else None,
            "dock_step_off_events": dock_events,
            "stats": extract_deterministic_stats(res),
            "exact_standard_cbs_match": cbs_match,
            "paths": serialized_paths,
        }

    all_verified = all(policies[obj]["verification"]["verified"] for obj in objectives)
    strictly_separated = False
    if all_verified:
        sol_v = policies["sol"]["verification"]
        soc_v = policies["soc"]["verification"]
        ms_v = policies["makespan"]["verification"]
        strictly_separated = (
            sol_v["sol_cost"] < soc_v["sol_cost"]
            and sol_v["sol_cost"] < ms_v["sol_cost"]
            and soc_v["soc_cost"] < sol_v["soc_cost"]
            and soc_v["soc_cost"] < ms_v["soc_cost"]
            and ms_v["makespan_cost"] < sol_v["makespan_cost"]
            and ms_v["makespan_cost"] < soc_v["makespan_cost"]
        )

    return {
        "layout": val_layout.name,
        "num_couriers": len(val_orders),
        "all_verified": all_verified,
        "objectives_strictly_separated": strictly_separated,
        "policies": policies,
    }


def coordinate_dock_yield(
    layout: HospitalWingLayout,
    orders: Sequence[CourierOrder],
    *,
    max_expansions: int = 5000,
    compare_baselines: bool = True,
) -> dict[str, Any]:
    """Coordinate SafeTerminal parked-dock step-offs under SOL and SOC."""
    cap = require_positive_int(max_expansions, "max_expansions")
    cmp_base = require_bool(compare_baselines, "compare_baselines")
    val_layout, val_orders, instance, agent_ids = _validate_layout_and_orders(layout, orders)

    sol_res = CBSStarSolver(objective="sol", use_bypass=True, max_expansions=cap).solve(instance)
    soc_res = CBSStarSolver(objective="soc", use_bypass=True, max_expansions=cap).solve(instance)

    sol_ver: dict[str, Any]
    sol_step_offs: dict[str, int] = {}
    sol_paths_ser: dict[str, list[list[int]]] | None = None
    if sol_res.status == "SOLVED" and sol_res.paths is not None:
        sol_ver = verify_plan_oracle(instance, sol_res.paths, "sol", expected_cost=sol_res.cost)
        sol_paths_ser = serialize_paths(agent_ids, sol_res.paths)
        if sol_ver["verified"]:
            sol_step_offs = _count_dock_step_offs(val_orders, sol_res.paths)
    else:
        sol_ver = {
            "verified": False,
            "message": f"No SOL solution produced (status={sol_res.status}).",
            "sol_cost": None,
            "soc_cost": None,
            "makespan_cost": None,
        }

    soc_ver: dict[str, Any]
    soc_paths_ser: dict[str, list[list[int]]] | None = None
    if soc_res.status == "SOLVED" and soc_res.paths is not None:
        soc_ver = verify_plan_oracle(instance, soc_res.paths, "soc", expected_cost=soc_res.cost)
        soc_paths_ser = serialize_paths(agent_ids, soc_res.paths)
    else:
        soc_ver = {
            "verified": False,
            "message": f"No SOC solution produced (status={soc_res.status}).",
            "sol_cost": None,
            "soc_cost": None,
            "makespan_cost": None,
        }

    total_step_offs = sum(sol_step_offs.values())

    baselines: dict[str, Any] | None = None
    if cmp_base:
        prio = run_prioritized_multi_order(
            instance,
            "sol",
            focus_indices=list(range(min(len(val_orders), 4))),
            max_orders=6,
        )
        cbs_res = StandardCBSSolver(
            objective="sol", use_bypass=True, max_expansions=cap
        ).solve(instance)
        cbs_ok = (
            cbs_res.status == "SOLVED"
            and cbs_res.paths is not None
            and verify_plan_oracle(instance, cbs_res.paths, "sol", expected_cost=cbs_res.cost)[
                "verified"
            ]
        )
        baselines = {
            "prioritized_multi_order": prio,
            "standard_cbs_sol": {
                "use_bypass": True,
                "status": cbs_res.status,
                "cost": cbs_res.cost,
                "verified": cbs_ok,
                "high_level_expansions": int(cbs_res.stats.high_level_expansions),
            },
        }

    return {
        "layout": val_layout.name,
        "num_couriers": len(val_orders),
        "sol_status": sol_res.status,
        "sol_cost": sol_res.cost,
        "sol_verification": sol_ver,
        "soc_status": soc_res.status,
        "soc_cost": soc_res.cost,
        "soc_verification": soc_ver,
        "dock_step_off_events": sol_step_offs,
        "total_dock_step_offs": total_step_offs,
        "stats_sol": extract_deterministic_stats(sol_res),
        "paths_sol": sol_paths_ser,
        "paths_soc": soc_paths_ser,
        "baselines": baselines,
    }


def stage_airlock_waves(
    layout: HospitalWingLayout,
    orders: Sequence[CourierOrder],
    *,
    objective: Objective = "sol",
    max_expansions: int = 5000,
    compare_baselines: bool = True,
    cbs_baseline_cap: int = 250,
    max_wave_candidates: int = 48,
) -> dict[str, Any]:
    """Audit single-wave airlock dispatch and synthesize minimal verified two-wave staging."""
    obj = validate_objective_arg(objective)
    cap = require_positive_int(max_expansions, "max_expansions")
    cmp_base = require_bool(compare_baselines, "compare_baselines")
    base_cap = require_positive_int(cbs_baseline_cap, "cbs_baseline_cap")
    wave_cap = require_positive_int(max_wave_candidates, "max_wave_candidates")
    val_layout, val_orders, instance, agent_ids = _validate_layout_and_orders(layout, orders)

    single_res = CBSStarSolver(objective=obj, use_bypass=True, max_expansions=cap).solve(instance)
    order_by_id = {o.courier_id: o for o in val_orders}

    deadlock_core_couriers: list[str] = []
    core_wards: list[str] = []
    diagnosis: str | None = None
    independent_ward_couriers: list[str] = []
    ward_couriers_coupled: list[str] = []
    ward_wings_isolated: bool | None = None
    if single_res.status == "NO_SOLUTION" and single_res.deadlock_core is not None:
        deadlock_core_couriers = sorted(agent_ids[a] for a in single_res.deadlock_core)
        core_wards = sorted({order_by_id[cid].ward for cid in deadlock_core_couriers})
        diagnosis = format_domain_diagnosis(instance, single_res.deadlock_core, agent_ids)
        coupled_groups = extract_coupled_groups(agent_ids, single_res.meta_partition)
        coupled_set = {cid for grp in coupled_groups for cid in grp}
        independent_ward_couriers = sorted(
            o.courier_id for o in val_orders if o.ward not in set(core_wards)
        )
        ward_couriers_coupled = sorted(cid for cid in independent_ward_couriers if cid in coupled_set)
        ward_wings_isolated = len(ward_couriers_coupled) == 0

    standard_cbs_baseline: dict[str, Any] | None = None
    if cmp_base:
        cbs_res = StandardCBSSolver(
            objective=obj, use_bypass=True, max_expansions=base_cap
        ).solve(instance)
        standard_cbs_baseline = {
            "use_bypass": True,
            "status": cbs_res.status,
            "expansion_cap": base_cap,
            "high_level_expansions": int(cbs_res.stats.high_level_expansions),
            "certified_deadlock": cbs_res.status == "NO_SOLUTION",
        }

    staging_plan: dict[str, Any] | None = None
    two_wave_search_truncated = False
    subsolve_limit_hit = False
    if single_res.status == "NO_SOLUTION" and deadlock_core_couriers and len(val_orders) > 1:
        # Best-first hitting-set / iterative core-peeling search over Wave 2 deferral subsets,
        # ordered strictly by (cardinality, STAT count deferred, sorted courier IDs).
        # Because MAPF feasibility is monotone under removing agents, any valid Wave 2 must hit
        # every residual Wave 1 deadlock core, and any unsolvable Wave 2 cannot become solvable
        # by adding more couriers.
        heap: list[tuple[int, int, tuple[str, ...]]] = []
        seen_subsets: set[tuple[str, ...]] = set()
        for cid in deadlock_core_couriers:
            cand = (cid,)
            if cand not in seen_subsets:
                seen_subsets.add(cand)
                stat_cnt = 1 if order_by_id[cid].stat_priority else 0
                heapq.heappush(heap, (1, stat_cnt, cand))

        explored = 0
        while heap and explored < wave_cap:
            _, _, subset_ids = heapq.heappop(heap)
            explored += 1
            wave2_ids = set(subset_ids)
            wave1_orders = [o for o in val_orders if o.courier_id not in wave2_ids]
            wave2_orders = [o for o in val_orders if o.courier_id in wave2_ids]
            if not wave1_orders or not wave2_orders:
                continue

            _, _, w1_inst, w1_ids = _validate_layout_and_orders(val_layout, wave1_orders)
            w1_res = CBSStarSolver(objective=obj, use_bypass=True, max_expansions=cap).solve(
                w1_inst
            )
            if w1_res.status == "NO_SOLUTION" and w1_res.deadlock_core is not None:
                if len(subset_ids) + 1 < len(val_orders):
                    residual_core = sorted(w1_ids[a] for a in w1_res.deadlock_core)
                    for rcid in residual_core:
                        nxt = tuple(sorted(wave2_ids | {rcid}))
                        if nxt not in seen_subsets:
                            seen_subsets.add(nxt)
                            nxt_stat = sum(1 for c in nxt if order_by_id[c].stat_priority)
                            heapq.heappush(heap, (len(nxt), nxt_stat, nxt))
                continue
            if w1_res.status in ("NODE_LIMIT", "TIME_LIMIT"):
                subsolve_limit_hit = True
                continue
            if w1_res.status != "SOLVED" or w1_res.paths is None:
                continue

            _, _, w2_inst, w2_ids = _validate_layout_and_orders(val_layout, wave2_orders)
            w2_res = CBSStarSolver(objective=obj, use_bypass=True, max_expansions=cap).solve(
                w2_inst
            )
            if w2_res.status in ("NODE_LIMIT", "TIME_LIMIT"):
                subsolve_limit_hit = True
                continue
            if w2_res.status != "SOLVED" or w2_res.paths is None:
                continue

            w1_ver = verify_plan_oracle(w1_inst, w1_res.paths, obj, expected_cost=w1_res.cost)
            w2_ver = verify_plan_oracle(w2_inst, w2_res.paths, obj, expected_cost=w2_res.cost)
            both_verified = bool(w1_ver["verified"] and w2_ver["verified"])
            if not both_verified:
                continue
            all_wards_in_wave1 = set(independent_ward_couriers).issubset(set(w1_ids))

            staging_plan = {
                "num_waves": 2,
                "inter_wave_assumption": (
                    "Wave 2 begins after all Wave 1 couriers finish and vacate the airlock"
                ),
                "both_waves_verified": both_verified,
                "all_independent_wards_in_wave1": all_wards_in_wave1,
                "wave1": {
                    "courier_ids": sorted(w1_ids),
                    "num_couriers": len(w1_ids),
                    "status": w1_res.status,
                    "cost": w1_res.cost,
                    "verification": w1_ver,
                    "stats": extract_deterministic_stats(w1_res),
                    "paths": serialize_paths(w1_ids, w1_res.paths),
                },
                "wave2": {
                    "courier_ids": sorted(w2_ids),
                    "num_couriers": len(w2_ids),
                    "status": w2_res.status,
                    "cost": w2_res.cost,
                    "verification": w2_ver,
                    "stats": extract_deterministic_stats(w2_res),
                    "paths": serialize_paths(w2_ids, w2_res.paths),
                },
                "combined_sol_cost": int(w1_ver["sol_cost"]) + int(w2_ver["sol_cost"]),
                "combined_sequential_makespan": (
                    int(w1_ver["makespan_cost"]) + int(w2_ver["makespan_cost"])
                ),
            }
            break

        if staging_plan is None and (bool(heap) or subsolve_limit_hit):
            two_wave_search_truncated = True

    single_wave_verification: dict[str, Any] | None = None
    single_wave_paths: dict[str, list[list[int]]] | None = None
    if single_res.status == "SOLVED" and single_res.paths is not None:
        single_wave_verification = verify_plan_oracle(
            instance, single_res.paths, obj, expected_cost=single_res.cost
        )
        single_wave_paths = serialize_paths(agent_ids, single_res.paths)

    return {
        "layout": val_layout.name,
        "objective": obj,
        "num_couriers": len(val_orders),
        "single_wave_status": single_res.status,
        "single_wave_cost": single_res.cost,
        "single_wave_verification": single_wave_verification,
        "single_wave_paths": single_wave_paths,
        "certified_deadlock": single_res.status == "NO_SOLUTION",
        "deadlock_core_couriers": deadlock_core_couriers,
        "deadlock_core_size": len(deadlock_core_couriers),
        "core_wards": core_wards,
        "independent_ward_couriers": independent_ward_couriers,
        "ward_couriers_coupled": ward_couriers_coupled,
        "ward_wings_isolated": ward_wings_isolated,
        "diagnosis": diagnosis,
        "meta_partition": map_meta_partition(agent_ids, single_res.meta_partition),
        "stats": extract_deterministic_stats(single_res),
        "standard_cbs_baseline": standard_cbs_baseline,
        "two_wave_staging": staging_plan,
        "two_wave_search_truncated": two_wave_search_truncated,
    }


def run_hospital_courier_staging(
    *,
    ward_wings: int = 3,
    max_expansions: int = 5000,
    compare_baselines: bool = True,
    cbs_baseline_cap: int = 250,
) -> dict[str, Any]:
    """Run the complete Hospital Courier multi-objective, dock-yield, and airlock staging workflow."""
    k = require_non_negative_int(ward_wings, "ward_wings")
    cap = require_positive_int(max_expansions, "max_expansions")
    cmp_base = require_bool(compare_baselines, "compare_baselines")
    base_cap = require_positive_int(cbs_baseline_cap, "cbs_baseline_cap")

    scenarios = build_default_hospital_scenarios(ward_wings=k)
    mo_layout, mo_orders = scenarios["multi_objective"]
    dock_layout, dock_orders = scenarios["dock_yield"]
    air_layout, air_orders = scenarios["airlock_staging"]

    multi_objective = compare_courier_objectives(
        mo_layout,
        mo_orders,
        max_expansions=cap,
        compare_baselines=cmp_base,
    )
    dock_yield = coordinate_dock_yield(
        dock_layout,
        dock_orders,
        max_expansions=cap,
        compare_baselines=cmp_base,
    )
    airlock_staging = stage_airlock_waves(
        air_layout,
        air_orders,
        objective="sol",
        max_expansions=cap,
        compare_baselines=cmp_base,
        cbs_baseline_cap=base_cap,
    )

    two_wave = airlock_staging["two_wave_staging"]
    metrics: dict[str, Any] = {
        "ward_wings": k,
        "all_three_objectives_verified": multi_objective["all_verified"],
        "objectives_strictly_separated": multi_objective["objectives_strictly_separated"],
        "optimal_sol_cost": multi_objective["policies"]["sol"]["cost"],
        "optimal_soc_cost": multi_objective["policies"]["soc"]["cost"],
        "optimal_makespan_cost": multi_objective["policies"]["makespan"]["cost"],
        "dock_yield_verified": dock_yield["sol_verification"]["verified"],
        "dock_step_off_events": dock_yield["total_dock_step_offs"],
        "airlock_deadlock_certified": airlock_staging["certified_deadlock"],
        "airlock_core_size": airlock_staging["deadlock_core_size"],
        "airlock_max_meta_size": airlock_staging["stats"]["max_meta_agent_size"],
        "ward_wings_isolated": airlock_staging["ward_wings_isolated"],
        "two_wave_staging_verified": bool(two_wave and two_wave["both_waves_verified"]),
        "wave1_couriers": int(two_wave["wave1"]["num_couriers"]) if two_wave else 0,
        "wave2_couriers": int(two_wave["wave2"]["num_couriers"]) if two_wave else 0,
    }
    if cmp_base and dock_yield["baselines"] is not None:
        metrics["prioritized_dock_default_status"] = dock_yield["baselines"][
            "prioritized_multi_order"
        ]["default_order_status"]
        metrics["standard_cbs_airlock_status"] = airlock_staging["standard_cbs_baseline"]["status"]

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "multi_objective": multi_objective,
            "dock_yield": dock_yield,
            "airlock_staging": airlock_staging,
        },
    }
