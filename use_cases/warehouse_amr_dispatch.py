"""Use Case 1: Warehouse AMR Narrow-Aisle Dispatch & Deadlock Pre-Flight Audit.

Models an automated fulfillment center floor with narrow shelving aisles, recessed
passing-bay alcoves, maintenance-blocked bays, and parallel independent fulfillment
aisles. Exercises CBS* across two complementary operational workflows:

1. Narrow-aisle dispatch under priority inversion (solvable): finds the exact optimal
   SOL trajectory where decoupled prioritized planning fails across every aisle
   ordering, verified independently via `verify_solution`.
2. Deadlock pre-flight audit & bay-capacity remediation (unsolvable -> remediated):
   certifies `NO_SOLUTION` via `DetectJointLoop` + `Merge-and-Restart` with
   `max_meta_agent_size` strictly bounded to the deadlocked aisle AMRs (never coupling
   parallel fulfillment zones), diagnoses the core via `explain_deadlock_core`, and
   verifies two automated remediations (reopening a maintenance-blocked passing bay
   and deferring a single lowest-priority deadlock-core AMR).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from cbs_star import (
    CBSStarSolver,
    Coord,
    GridMap,
    MAPFInstance,
    Objective,
    StandardCBSSolver,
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

SLUG = "warehouse_amr_dispatch"
TITLE = "Warehouse AMR Narrow-Aisle Dispatch & Deadlock Pre-Flight Audit"
SUMMARY = (
    "Plans optimal narrow-aisle AMR tote transfers through recessed passing bays, certifies "
    "over-subscribed aisle deadlocks without coupling parallel warehouse zones, and validates "
    "automated bay-reopen and core-AMR deferral remediations."
)


@dataclass(frozen=True)
class AMRMission:
    """Single Autonomous Mobile Robot (AMR) pick-or-replenishment transfer mission.

    `priority` is a positive integer where `1` is the highest operational priority;
    larger integers indicate lower operational priority and are deferred first during
    deadlock-core remediation.
    """

    amr_id: str
    start: Coord
    goal: Coord
    zone: str
    priority: int = 1

    def __post_init__(self) -> None:
        require_non_empty_str(self.amr_id, "amr_id")
        validate_coord(self.start, f"AMRMission({self.amr_id}).start")
        validate_coord(self.goal, f"AMRMission({self.amr_id}).goal")
        require_non_empty_str(self.zone, "zone")
        require_positive_int(self.priority, f"AMRMission({self.amr_id}).priority")


@dataclass(frozen=True)
class WarehouseFloor:
    """Immutable fulfillment-center grid floor plan with passing-bay metadata."""

    name: str
    ascii_rows: tuple[str, ...]
    passing_bays: tuple[Coord, ...] = ()
    blocked_bays: tuple[Coord, ...] = ()

    def __post_init__(self) -> None:
        require_non_empty_str(self.name, "WarehouseFloor.name")
        rows = validate_ascii_rows(self.ascii_rows, "WarehouseFloor.ascii_rows")
        grid = GridMap.from_ascii(rows)
        object.__setattr__(self, "ascii_rows", rows)

        if isinstance(self.passing_bays, (str, bytes)) or not isinstance(self.passing_bays, Sequence):
            raise ValueError("passing_bays must be a sequence of (row, col) coordinates.")
        bays = tuple(validate_coord(c, "passing_bay") for c in self.passing_bays)
        if len(set(bays)) != len(bays):
            raise ValueError(f"passing_bays contains duplicate coordinates: {bays}.")
        for bay in bays:
            if not grid.in_bounds(bay) or not grid.is_passable(bay):
                raise ValueError(f"passing_bay {bay} must be an in-bounds passable cell.")
        object.__setattr__(self, "passing_bays", bays)

        if isinstance(self.blocked_bays, (str, bytes)) or not isinstance(self.blocked_bays, Sequence):
            raise ValueError("blocked_bays must be a sequence of (row, col) coordinates.")
        blocked = tuple(validate_coord(c, "blocked_bay") for c in self.blocked_bays)
        if len(set(blocked)) != len(blocked):
            raise ValueError(f"blocked_bays contains duplicate coordinates: {blocked}.")
        for bay in blocked:
            if not grid.in_bounds(bay):
                raise ValueError(f"blocked_bay {bay} is out of bounds for floor {self.name!r}.")
            if grid.is_passable(bay):
                raise ValueError(f"blocked_bay {bay} must currently be blocked ('#') on floor {self.name!r}.")
        object.__setattr__(self, "blocked_bays", blocked)

    def to_grid(self) -> GridMap:
        return GridMap.from_ascii(self.ascii_rows)

    def with_opened_bay(self, bay: Coord, suffix: str = "bay_reopened") -> "WarehouseFloor":
        """Return a new WarehouseFloor with a maintenance-blocked bay opened for traffic."""
        target = validate_coord(bay, "bay")
        clean_suffix = require_non_empty_str(suffix, "suffix")
        if target not in self.blocked_bays:
            raise ValueError(f"Bay {target} is not in blocked_bays {self.blocked_bays}.")
        row_list = [list(r) for r in self.ascii_rows]
        row_list[target[0]][target[1]] = "."
        new_rows = tuple("".join(r) for r in row_list)
        new_passing = tuple(sorted(set(self.passing_bays) | {target}))
        new_blocked = tuple(c for c in self.blocked_bays if c != target)
        return WarehouseFloor(
            name=f"{self.name}_{clean_suffix}",
            ascii_rows=new_rows,
            passing_bays=new_passing,
            blocked_bays=new_blocked,
        )


def _validate_floor_and_missions(
    floor: object,
    missions: object,
) -> tuple[WarehouseFloor, tuple[AMRMission, ...], MAPFInstance, tuple[str, ...]]:
    if not isinstance(floor, WarehouseFloor):
        raise TypeError(f"floor must be a WarehouseFloor, got {type(floor).__name__}.")
    if isinstance(missions, (str, bytes)) or not isinstance(missions, Sequence) or len(missions) == 0:
        raise ValueError("missions must be a non-empty sequence of AMRMission objects.")

    validated: list[AMRMission] = []
    seen_ids: set[str] = set()
    for idx, m in enumerate(missions):
        if not isinstance(m, AMRMission):
            raise TypeError(f"missions[{idx}] must be an AMRMission, got {type(m).__name__}.")
        if m.amr_id in seen_ids:
            raise ValueError(f"Duplicate amr_id {m.amr_id!r} in missions.")
        seen_ids.add(m.amr_id)
        validated.append(m)

    grid = floor.to_grid()
    instance = MAPFInstance(
        grid=grid,
        starts=[m.start for m in validated],
        goals=[m.goal for m in validated],
        name=floor.name,
        metadata={
            "domain": SLUG,
            "zones": sorted({m.zone for m in validated}),
        },
    )
    return (floor, tuple(validated), instance, tuple(m.amr_id for m in validated))


def _append_parallel_fulfillment_aisles(
    rows: list[str],
    missions: list[AMRMission],
    *,
    count: int,
    id_prefix: str,
) -> None:
    """Attach `count` varied 6-to-7-cell parallel fulfillment aisles separated by shelving racks."""
    lane_specs = (
        ("......#", 0, 5),
        ("#......", 6, 1),
        (".......", 0, 6),
    )
    for d in range(count):
        rows.append("#######")
        r_idx = len(rows)
        pattern, start_c, goal_c = lane_specs[d % len(lane_specs)]
        rows.append(pattern)
        missions.append(
            AMRMission(
                amr_id=f"{id_prefix}{d + 1}",
                start=(r_idx, start_c),
                goal=(r_idx, goal_c),
                zone=f"parallel_aisle_{d + 1}",
                priority=2,
            )
        )


def build_default_warehouse_scenarios(
    distractor_aisles: int = 3,
) -> dict[str, tuple[WarehouseFloor, tuple[AMRMission, ...]]]:
    """Construct the default solvable narrow-aisle dispatch and over-subscribed audit scenarios."""
    k = require_non_negative_int(distractor_aisles, "distractor_aisles")

    # 1. Solvable narrow-aisle dispatch: 7-cell shelving aisle + 2-deep recessed passing bay
    #    at (1,3)-(2,3) with 3 core AMRs performing opposing transfers + mid-aisle dock pick,
    #    plus k varied parallel fulfillment aisles.
    solv_rows: list[str] = [
        ".......",
        "###.###",
        "###.###",
    ]
    solv_missions: list[AMRMission] = [
        AMRMission("AMR-A1", (0, 2), (0, 3), zone="aisle_north", priority=1),
        AMRMission("AMR-A2", (0, 0), (0, 6), zone="aisle_north", priority=2),
        AMRMission("AMR-A3", (0, 6), (0, 0), zone="aisle_north", priority=3),
    ]
    _append_parallel_fulfillment_aisles(solv_rows, solv_missions, count=k, id_prefix="AMR-Z")
    solv_floor = WarehouseFloor(
        name=f"fulfillment_narrow_aisle_k{k}",
        ascii_rows=tuple(solv_rows),
        passing_bays=((1, 3), (2, 3)),
        blocked_bays=(),
    )

    # 2. Asymmetric 5-cell loading T-aisle where maintenance closed adjacent alcove (0,3),
    #    leaving only north alcove (0,2) off a 4-cell loading aisle (1,1)-(1,4) for 3 AMRs
    #    (2 free cells, still topologically unsolvable), alongside k varied parallel aisles.
    audit_rows: list[str] = [
        "##.####",
        "#....##",
    ]
    audit_missions: list[AMRMission] = [
        AMRMission("AMR-L1", (1, 1), (1, 4), zone="loading_aisle", priority=1),
        AMRMission("AMR-L2", (1, 4), (1, 1), zone="loading_aisle", priority=2),
        AMRMission("AMR-L3", (1, 2), (0, 2), zone="loading_aisle", priority=3),
    ]
    _append_parallel_fulfillment_aisles(audit_rows, audit_missions, count=k, id_prefix="AMR-P")
    audit_floor = WarehouseFloor(
        name=f"fulfillment_blocked_bay_audit_k{k}",
        ascii_rows=tuple(audit_rows),
        passing_bays=((0, 2),),
        blocked_bays=((0, 3),),
    )

    return {
        "solvable_dispatch": (solv_floor, tuple(solv_missions)),
        "deadlock_audit": (audit_floor, tuple(audit_missions)),
    }


def plan_warehouse_dispatch(
    floor: WarehouseFloor,
    missions: Sequence[AMRMission],
    *,
    objective: Objective = "sol",
    max_expansions: int = 5000,
    compare_baselines: bool = True,
    cbs_baseline_cap: int = 1000,
) -> dict[str, Any]:
    """Plan optimal collision-free AMR trajectories on a warehouse floor with CBS*."""
    obj = validate_objective_arg(objective)
    cap = require_positive_int(max_expansions, "max_expansions")
    cmp_base = require_bool(compare_baselines, "compare_baselines")
    base_cap = require_positive_int(cbs_baseline_cap, "cbs_baseline_cap")
    val_floor, val_missions, instance, agent_ids = _validate_floor_and_missions(floor, missions)

    solver = CBSStarSolver(objective=obj, use_bypass=True, max_expansions=cap)
    result = solver.solve(instance)

    zone_by_id = {m.amr_id: m.zone for m in val_missions}
    coupled_groups = extract_coupled_groups(agent_ids, result.meta_partition)
    coupled_zones = sorted({zone_by_id[aid] for group in coupled_groups for aid in group})

    verification: dict[str, Any]
    serialized_paths: dict[str, list[list[int]]] | None = None
    bay_set = set(val_floor.passing_bays)
    passing_bays_used: list[list[int]] = []
    passing_bay_visits = 0
    if result.status == "SOLVED" and result.paths is not None:
        verification = verify_plan_oracle(instance, result.paths, obj, expected_cost=result.cost)
        serialized_paths = serialize_paths(agent_ids, result.paths)
        if verification["verified"] and bay_set:
            used_coords: set[Coord] = set()
            for path in result.paths.values():
                for cell in path:
                    if cell in bay_set:
                        passing_bay_visits += 1
                        used_coords.add(cell)
            passing_bays_used = [[int(r), int(c)] for (r, c) in sorted(used_coords)]
    else:
        verification = {
            "verified": False,
            "message": f"No solution produced (status={result.status}).",
            "sol_cost": None,
            "soc_cost": None,
            "makespan_cost": None,
        }

    passing_bay_stats = {
        "configured_passing_bays": [[int(r), int(c)] for (r, c) in val_floor.passing_bays],
        "passing_bays_used": passing_bays_used,
        "passing_bay_visits": passing_bay_visits,
        "passing_bay_utilization_ratio": (
            round(len(passing_bays_used) / len(val_floor.passing_bays), 3)
            if val_floor.passing_bays
            else 0.0
        ),
    }

    deadlock_core_amrs: list[str] | None = None
    diagnosis: str | None = None
    if result.deadlock_core is not None:
        deadlock_core_amrs = sorted(agent_ids[a] for a in result.deadlock_core)
        diagnosis = format_domain_diagnosis(instance, result.deadlock_core, agent_ids)

    baselines: dict[str, Any] | None = None
    if cmp_base:
        # Focus prioritized permutations on the primary zone (first mission's zone).
        primary_zone = val_missions[0].zone
        focus_indices = [i for i, m in enumerate(val_missions) if m.zone == primary_zone]
        prio_summary = run_prioritized_multi_order(
            instance,
            obj,
            focus_indices=focus_indices if 1 < len(focus_indices) <= 4 else None,
            max_orders=6,
        )
        cbs_res = StandardCBSSolver(
            objective=obj, use_bypass=True, max_expansions=base_cap
        ).solve(instance)
        cbs_verified = False
        if cbs_res.status == "SOLVED" and cbs_res.paths is not None:
            cbs_verified = verify_plan_oracle(
                instance, cbs_res.paths, obj, expected_cost=cbs_res.cost
            )["verified"]
        baselines = {
            "prioritized_multi_order": prio_summary,
            "standard_cbs": {
                "use_bypass": True,
                "status": cbs_res.status,
                "cost": cbs_res.cost,
                "verified": cbs_verified,
                "high_level_expansions": int(cbs_res.stats.high_level_expansions),
            },
        }

    return {
        "floor": val_floor.name,
        "objective": obj,
        "num_amrs": len(val_missions),
        "zones": sorted({m.zone for m in val_missions}),
        "status": result.status,
        "cost": result.cost,
        "verification": verification,
        "passing_bay_stats": passing_bay_stats,
        "meta_partition": map_meta_partition(agent_ids, result.meta_partition),
        "coupled_groups": coupled_groups,
        "coupled_zones": coupled_zones,
        "deadlock_core_amrs": deadlock_core_amrs,
        "diagnosis": diagnosis,
        "stats": extract_deterministic_stats(result),
        "paths": serialized_paths,
        "baselines": baselines,
    }


def audit_and_remediate_warehouse_batch(
    floor: WarehouseFloor,
    missions: Sequence[AMRMission],
    *,
    objective: Objective = "sol",
    max_expansions: int = 5000,
    compare_baselines: bool = True,
    cbs_baseline_cap: int = 250,
) -> dict[str, Any]:
    """Audit a warehouse dispatch batch for aisle deadlocks and verify automated remediations."""
    obj = validate_objective_arg(objective)
    cap = require_positive_int(max_expansions, "max_expansions")
    cmp_base = require_bool(compare_baselines, "compare_baselines")
    base_cap = require_positive_int(cbs_baseline_cap, "cbs_baseline_cap")
    val_floor, val_missions, instance, agent_ids = _validate_floor_and_missions(floor, missions)

    audit_res = CBSStarSolver(objective=obj, use_bypass=True, max_expansions=cap).solve(instance)
    zone_by_id = {m.amr_id: m.zone for m in val_missions}

    deadlock_core_amrs: list[str] = []
    core_zones: list[str] = []
    diagnosis: str | None = None
    distractor_amrs: list[str] = []
    distractor_amrs_coupled: list[str] = []
    distractors_isolated: bool | None = None
    if audit_res.status == "NO_SOLUTION" and audit_res.deadlock_core is not None:
        deadlock_core_amrs = sorted(agent_ids[a] for a in audit_res.deadlock_core)
        core_zones = sorted({zone_by_id[aid] for aid in deadlock_core_amrs})
        diagnosis = format_domain_diagnosis(instance, audit_res.deadlock_core, agent_ids)
        coupled_groups = extract_coupled_groups(agent_ids, audit_res.meta_partition)
        coupled_amr_set = {aid for grp in coupled_groups for aid in grp}
        distractor_amrs = sorted(
            m.amr_id for m in val_missions if m.zone not in set(core_zones)
        )
        distractor_amrs_coupled = sorted(aid for aid in distractor_amrs if aid in coupled_amr_set)
        distractors_isolated = len(distractor_amrs_coupled) == 0

    standard_cbs_audit: dict[str, Any] | None = None
    if cmp_base:
        cbs_res = StandardCBSSolver(
            objective=obj, use_bypass=True, max_expansions=base_cap
        ).solve(instance)
        standard_cbs_audit = {
            "use_bypass": True,
            "status": cbs_res.status,
            "expansion_cap": base_cap,
            "high_level_expansions": int(cbs_res.stats.high_level_expansions),
            "certified_deadlock": cbs_res.status == "NO_SOLUTION",
        }

    remediations: dict[str, Any] = {
        "open_blocked_bay": None,
        "defer_core_amr": None,
    }

    if audit_res.status == "NO_SOLUTION":
        # Remediation A: Scan blocked bays deterministically until one yields a verified SOLVED plan.
        if val_floor.blocked_bays:
            attempted_bays: list[list[int]] = []
            selected_bay_record: dict[str, Any] | None = None
            first_bay_record: dict[str, Any] | None = None
            for candidate_bay in val_floor.blocked_bays:
                attempted_bays.append([candidate_bay[0], candidate_bay[1]])
                reopened_floor = val_floor.with_opened_bay(candidate_bay)
                reopened_plan = plan_warehouse_dispatch(
                    reopened_floor,
                    val_missions,
                    objective=obj,
                    max_expansions=cap,
                    compare_baselines=False,
                )
                record = {
                    "opened_bay": [candidate_bay[0], candidate_bay[1]],
                    "attempted_bays": list(attempted_bays),
                    "status": reopened_plan["status"],
                    "cost": reopened_plan["cost"],
                    "verified": reopened_plan["verification"]["verified"],
                    "sol_cost": reopened_plan["verification"]["sol_cost"],
                    "makespan_cost": reopened_plan["verification"]["makespan_cost"],
                    "high_level_expansions": reopened_plan["stats"]["high_level_expansions"],
                    "paths": reopened_plan["paths"],
                }
                if first_bay_record is None:
                    first_bay_record = record
                if reopened_plan["status"] == "SOLVED" and reopened_plan["verification"]["verified"]:
                    selected_bay_record = record
                    break
            if selected_bay_record is None and first_bay_record is not None:
                first_bay_record["attempted_bays"] = list(attempted_bays)
                selected_bay_record = first_bay_record
            remediations["open_blocked_bay"] = selected_bay_record

        # Remediation B: Rank deadlock-core AMRs by descending (priority, amr_id) and scan
        # candidates until finding the first single-AMR deferral that yields a verified SOLVED plan.
        if deadlock_core_amrs and len(val_missions) > 1:
            core_set = set(deadlock_core_amrs)
            core_missions = [m for m in val_missions if m.amr_id in core_set]
            # Highest priority number = lowest operational priority; tie-break lexicographically.
            ranked_core = sorted(
                core_missions,
                key=lambda m: (m.priority, m.amr_id),
                reverse=True,
            )
            attempted_deferrals: list[str] = []
            selected_defer_record: dict[str, Any] | None = None
            first_defer_record: dict[str, Any] | None = None
            for candidate in ranked_core:
                attempted_deferrals.append(candidate.amr_id)
                remaining_missions = [m for m in val_missions if m.amr_id != candidate.amr_id]
                deferred_plan = plan_warehouse_dispatch(
                    val_floor,
                    remaining_missions,
                    objective=obj,
                    max_expansions=cap,
                    compare_baselines=False,
                )
                record = {
                    "deferred_amr_id": candidate.amr_id,
                    "deferred_zone": candidate.zone,
                    "attempted_deferrals": list(attempted_deferrals),
                    "remaining_amrs": len(remaining_missions),
                    "status": deferred_plan["status"],
                    "cost": deferred_plan["cost"],
                    "verified": deferred_plan["verification"]["verified"],
                    "sol_cost": deferred_plan["verification"]["sol_cost"],
                    "makespan_cost": deferred_plan["verification"]["makespan_cost"],
                    "high_level_expansions": deferred_plan["stats"]["high_level_expansions"],
                    "paths": deferred_plan["paths"],
                }
                if first_defer_record is None:
                    first_defer_record = record
                if deferred_plan["status"] == "SOLVED" and deferred_plan["verification"]["verified"]:
                    selected_defer_record = record
                    break
            if selected_defer_record is None and first_defer_record is not None:
                first_defer_record["attempted_deferrals"] = list(attempted_deferrals)
                selected_defer_record = first_defer_record
            remediations["defer_core_amr"] = selected_defer_record

    solvable_verification: dict[str, Any] | None = None
    if audit_res.status == "SOLVED" and audit_res.paths is not None:
        solvable_verification = verify_plan_oracle(
            instance, audit_res.paths, obj, expected_cost=audit_res.cost
        )

    return {
        "floor": val_floor.name,
        "objective": obj,
        "num_amrs": len(val_missions),
        "status": audit_res.status,
        "cost": audit_res.cost,
        "solvable_verification": solvable_verification,
        "certified_deadlock": audit_res.status == "NO_SOLUTION",
        "deadlock_core_amrs": deadlock_core_amrs,
        "deadlock_core_size": len(deadlock_core_amrs),
        "core_zones": core_zones,
        "distractor_amrs": distractor_amrs,
        "distractor_amrs_coupled": distractor_amrs_coupled,
        "distractors_isolated": distractors_isolated,
        "diagnosis": diagnosis,
        "meta_partition": map_meta_partition(agent_ids, audit_res.meta_partition),
        "stats": extract_deterministic_stats(audit_res),
        "standard_cbs_baseline": standard_cbs_audit,
        "remediations": remediations,
    }


def run_warehouse_amr_dispatch(
    *,
    distractor_aisles: int = 3,
    max_expansions: int = 5000,
    compare_baselines: bool = True,
    cbs_baseline_cap: int = 250,
) -> dict[str, Any]:
    """Run the complete Warehouse AMR narrow-aisle dispatch and deadlock audit workflow."""
    k = require_non_negative_int(distractor_aisles, "distractor_aisles")
    cap = require_positive_int(max_expansions, "max_expansions")
    cmp_base = require_bool(compare_baselines, "compare_baselines")
    base_cap = require_positive_int(cbs_baseline_cap, "cbs_baseline_cap")

    scenarios = build_default_warehouse_scenarios(distractor_aisles=k)
    solv_floor, solv_missions = scenarios["solvable_dispatch"]
    audit_floor, audit_missions = scenarios["deadlock_audit"]

    solvable_dispatch = plan_warehouse_dispatch(
        solv_floor,
        solv_missions,
        objective="sol",
        max_expansions=cap,
        compare_baselines=cmp_base,
        cbs_baseline_cap=max(1000, base_cap),
    )
    deadlock_audit = audit_and_remediate_warehouse_batch(
        audit_floor,
        audit_missions,
        objective="sol",
        max_expansions=cap,
        compare_baselines=cmp_base,
        cbs_baseline_cap=base_cap,
    )

    remed_open = deadlock_audit["remediations"]["open_blocked_bay"]
    remed_defer = deadlock_audit["remediations"]["defer_core_amr"]
    remediations_verified = int(bool(remed_open and remed_open["verified"])) + int(
        bool(remed_defer and remed_defer["verified"])
    )

    metrics: dict[str, Any] = {
        "distractor_aisles": k,
        "solvable_status": solvable_dispatch["status"],
        "solvable_optimal_sol": solvable_dispatch["cost"],
        "solvable_verified": solvable_dispatch["verification"]["verified"],
        "solvable_cbs_star_expansions": solvable_dispatch["stats"]["high_level_expansions"],
        "solvable_bypasses_accepted": solvable_dispatch["stats"]["bypasses_accepted"],
        "solvable_passing_bay_visits": solvable_dispatch["passing_bay_stats"]["passing_bay_visits"],
        "solvable_passing_bays_used": len(
            solvable_dispatch["passing_bay_stats"]["passing_bays_used"]
        ),
        "deadlock_certified": deadlock_audit["certified_deadlock"],
        "deadlock_core_size": deadlock_audit["deadlock_core_size"],
        "deadlock_max_meta_size": deadlock_audit["stats"]["max_meta_agent_size"],
        "distractors_isolated": deadlock_audit["distractors_isolated"],
        "remediations_verified": remediations_verified,
    }
    if cmp_base and solvable_dispatch["baselines"] is not None:
        metrics["prioritized_orders_solved"] = solvable_dispatch["baselines"][
            "prioritized_multi_order"
        ]["orders_solved"]
        metrics["standard_cbs_solvable_expansions"] = solvable_dispatch["baselines"][
            "standard_cbs"
        ]["high_level_expansions"]
        metrics["standard_cbs_deadlock_status"] = deadlock_audit["standard_cbs_baseline"]["status"]

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "solvable_dispatch": solvable_dispatch,
            "deadlock_audit": deadlock_audit,
        },
    }
