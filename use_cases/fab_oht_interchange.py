"""Use Case 2: Semiconductor Fab OHT Closed-Loop & Tool-Spur Interchange Scheduler.

Models Overhead Hoist Transport (OHT) vehicles shuttling wafer Front Opening Unified
Pods (FOUPs) across cleanroom intrabay rail loops, lithography/metrology tool spurs,
and independent background tool-bay loops. Exercises CBS* across two workflows:

1. Dual-bay OHT interchange routing (solvable): schedules FOUP transfers across a
   connected dual-bay rail interchange + tool spur under both `SOL` and `MAKESPAN`,
   demonstrating genuinely distinct Pareto-optimal schedules where `MAKESPAN` meets
   tight critical lithography SLAs while `SOL` minimizes total OHT step energy,
   with merge-and-restart and helpful-bypass acceleration over `StandardCBSSolver`.
2. Closed-loop intrabay rail gridlock audit with true SLA-slack lot-split recovery
   (unsolvable -> recovered): certifies `NO_SOLUTION` on a 10-cell closed-loop
   intrabay OHT monorail while keeping independent background bay loops completely
   uncoupled (`max_meta_agent_size <= 3`), contrasts against `StandardCBSSolver`
   hitting its expansion cap, and validates automated buffer-stocker deferral ranked
   by true unconstrained SLA slack (`sla_steps - dist_to_goal`).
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
    serialize_paths,
    validate_ascii_rows,
    validate_coord,
    validate_objective_arg,
    verify_plan_oracle,
)

SLUG = "fab_oht_interchange"
TITLE = "Semiconductor Fab OHT Closed-Loop & Tool-Spur Interchange Scheduler"
SUMMARY = (
    "Schedules cleanroom OHT wafer-FOUP transfers across a dual-bay rail interchange and tool "
    "spur with distinct SOL vs makespan SLA trade-offs, certifies closed-loop intrabay rail "
    "gridlocks without coupling background tool bays, and validates SLA-slack lot-split recovery."
)


@dataclass(frozen=True)
class FOUPTransfer:
    """Single cleanroom OHT wafer-lot FOUP transfer request with a cycle-time SLA."""

    oht_id: str
    lot_id: str
    start: Coord
    goal: Coord
    bay: str
    sla_steps: int

    def __post_init__(self) -> None:
        require_non_empty_str(self.oht_id, "oht_id")
        require_non_empty_str(self.lot_id, "lot_id")
        validate_coord(self.start, f"FOUPTransfer({self.oht_id}).start")
        validate_coord(self.goal, f"FOUPTransfer({self.oht_id}).goal")
        require_non_empty_str(self.bay, "bay")
        require_positive_int(self.sla_steps, f"FOUPTransfer({self.oht_id}).sla_steps")


@dataclass(frozen=True)
class FabRailLayout:
    """Immutable cleanroom overhead rail grid layout."""

    name: str
    ascii_rows: tuple[str, ...]
    bay_zones: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_non_empty_str(self.name, "FabRailLayout.name")
        rows = validate_ascii_rows(self.ascii_rows, "FabRailLayout.ascii_rows")
        object.__setattr__(self, "ascii_rows", rows)
        if isinstance(self.bay_zones, (str, bytes)) or not isinstance(self.bay_zones, Sequence):
            raise ValueError("bay_zones must be a sequence of non-empty strings.")
        zones = tuple(require_non_empty_str(z, f"bay_zones[{i}]") for i, z in enumerate(self.bay_zones))
        if len(set(zones)) != len(zones):
            raise ValueError(f"bay_zones contains duplicate zone names: {zones}.")
        object.__setattr__(self, "bay_zones", zones)

    def to_grid(self) -> GridMap:
        return GridMap.from_ascii(self.ascii_rows)


def _validate_layout_and_transfers(
    layout: object,
    transfers: object,
) -> tuple[FabRailLayout, tuple[FOUPTransfer, ...], MAPFInstance, tuple[str, ...]]:
    if not isinstance(layout, FabRailLayout):
        raise TypeError(f"layout must be a FabRailLayout, got {type(layout).__name__}.")
    if isinstance(transfers, (str, bytes)) or not isinstance(transfers, Sequence) or len(transfers) == 0:
        raise ValueError("transfers must be a non-empty sequence of FOUPTransfer objects.")

    validated: list[FOUPTransfer] = []
    seen_ohts: set[str] = set()
    seen_lots: set[str] = set()
    allowed_zones = set(layout.bay_zones)
    for idx, tr in enumerate(transfers):
        if not isinstance(tr, FOUPTransfer):
            raise TypeError(f"transfers[{idx}] must be a FOUPTransfer, got {type(tr).__name__}.")
        if tr.oht_id in seen_ohts:
            raise ValueError(f"Duplicate oht_id {tr.oht_id!r} in transfers.")
        if tr.lot_id in seen_lots:
            raise ValueError(f"Duplicate lot_id {tr.lot_id!r} in transfers.")
        if allowed_zones and tr.bay not in allowed_zones:
            raise ValueError(
                f"FOUPTransfer({tr.oht_id}).bay={tr.bay!r} is not in layout.bay_zones={layout.bay_zones!r}."
            )
        seen_ohts.add(tr.oht_id)
        seen_lots.add(tr.lot_id)
        validated.append(tr)

    grid = layout.to_grid()
    instance = MAPFInstance(
        grid=grid,
        starts=[t.start for t in validated],
        goals=[t.goal for t in validated],
        name=layout.name,
        metadata={
            "domain": SLUG,
            "bays": sorted({t.bay for t in validated}),
        },
    )
    return (layout, tuple(validated), instance, tuple(t.oht_id for t in validated))


def build_default_fab_scenarios(
    background_bays: int = 3,
) -> dict[str, tuple[FabRailLayout, tuple[FOUPTransfer, ...]]]:
    """Build default solvable dual-bay interchange and saturated closed-loop audit scenarios."""
    k = require_non_negative_int(background_bays, "background_bays")

    # 1. Bespoke single-connected 6x9 cleanroom dual-bay OHT rail interchange:
    #    - Upper lithography spine (row 2) with recessed passing alcoves (rows 0-1) connected
    #      via central interbay bridge (3,4) to a lower metrology bay + tool spur (rows 4-5).
    #    - Strictly separates SOL (cost=24, makespan=9; OHT-02 dips into (1,2) and OHT-01 misses
    #      tight SLA=8 by 1 step) vs MAKESPAN (cost=8, sol=26; OHT-02 yields south into central
    #      interbay bridge (3,4) so OHT-01 clears row 2 in 8 steps and all 5/5 FOUP SLAs pass).
    interchange_rows = (
        "##....###",
        "##.##.###",
        ".........",
        "####.####",
        "###...###",
        "####.####",
    )
    interchange_transfers = (
        FOUPTransfer("OHT-01", "LOT-101", (2, 0), (2, 8), bay="upper_litho_loop", sla_steps=8),
        FOUPTransfer("OHT-02", "LOT-102", (2, 4), (2, 2), bay="upper_litho_loop", sla_steps=8),
        FOUPTransfer("OHT-03", "LOT-103", (4, 3), (4, 5), bay="lower_metrology_bay", sla_steps=6),
        FOUPTransfer("OHT-04", "LOT-104", (4, 5), (4, 3), bay="lower_metrology_bay", sla_steps=6),
        FOUPTransfer("OHT-05", "LOT-105", (5, 4), (4, 4), bay="lower_metrology_bay", sla_steps=6),
    )
    interchange_layout = FabRailLayout(
        name="cleanroom_dual_bay_interchange",
        ascii_rows=interchange_rows,
        bay_zones=("upper_litho_loop", "lower_metrology_bay"),
    )

    # 2. Closed-loop 10-cell cleanroom intrabay OHT monorail (3x4 ring around a dual-cell
    #    lithography tool pillar) with 3 core OHTs attempting an orientation-reversing swap,
    #    alongside `background_bays` staggered independent 2x2 cleanroom tool-bay loops.
    #    Notice OHT-S3 ((2,2)->(2,1), dist=1) has raw sla_steps=10 < 11 (OHT-S1/S2) yet higher
    #    true unconstrained SLA slack (10 - 1 = 9 > 11 - 3 = 8), exercising true slack-based
    #    lot-split deferral.
    sat_rows: list[str] = [
        "....###",
        ".##.###",
        "....###",
    ]
    sat_transfers: list[FOUPTransfer] = [
        FOUPTransfer("OHT-S1", "LOT-201", (0, 0), (0, 3), bay="litho_closed_loop", sla_steps=11),
        FOUPTransfer("OHT-S2", "LOT-202", (0, 3), (0, 0), bay="litho_closed_loop", sla_steps=11),
        FOUPTransfer("OHT-S3", "LOT-203", (2, 2), (2, 1), bay="litho_closed_loop", sla_steps=10),
    ]
    zones: list[str] = ["litho_closed_loop"]
    bg_col_offsets = (0, 2, 4)
    for b in range(k):
        sat_rows.append("#######")
        r_top = len(sat_rows)
        c_off = bg_col_offsets[b % len(bg_col_offsets)]
        bay_row = "#" * c_off + ".." + "#" * (7 - c_off - 2)
        sat_rows.append(bay_row)
        sat_rows.append(bay_row)
        bay_name = f"bg_tool_bay_{b + 1}"
        zones.append(bay_name)
        if b % 2 == 0:
            s_cell, g_cell = (r_top, c_off), (r_top + 1, c_off + 1)
        else:
            s_cell, g_cell = (r_top + 1, c_off + 1), (r_top, c_off)
        sat_transfers.append(
            FOUPTransfer(
                oht_id=f"OHT-B{b + 1}",
                lot_id=f"LOT-3{b + 1:02d}",
                start=s_cell,
                goal=g_cell,
                bay=bay_name,
                sla_steps=6,
            )
        )

    sat_layout = FabRailLayout(
        name=f"cleanroom_closed_loop_audit_k{k}",
        ascii_rows=tuple(sat_rows),
        bay_zones=tuple(zones),
    )

    return {
        "bay_interchange": (interchange_layout, interchange_transfers),
        "rail_saturation_audit": (sat_layout, tuple(sat_transfers)),
    }


def schedule_oht_interchange(
    layout: FabRailLayout,
    transfers: Sequence[FOUPTransfer],
    *,
    objective: Objective = "sol",
    max_expansions: int = 5000,
    use_bypass: bool = True,
    compare_standard_cbs: bool = False,
) -> dict[str, Any]:
    """Schedule cleanroom OHT FOUP transfers with CBS* and check per-FOUP cycle-time SLAs."""
    obj = validate_objective_arg(objective)
    cap = require_positive_int(max_expansions, "max_expansions")
    bypass_flag = require_bool(use_bypass, "use_bypass")
    cmp_cbs = require_bool(compare_standard_cbs, "compare_standard_cbs")
    val_layout, val_transfers, instance, agent_ids = _validate_layout_and_transfers(layout, transfers)

    result = CBSStarSolver(
        objective=obj, use_bypass=bypass_flag, max_expansions=cap
    ).solve(instance)

    verification: dict[str, Any]
    serialized_paths: dict[str, list[list[int]]] | None = None
    foup_sla_report: list[dict[str, Any]] = []
    sla_met_count = 0
    worst_sla_margin: int | None = None

    if result.status == "SOLVED" and result.paths is not None:
        verification = verify_plan_oracle(instance, result.paths, obj, expected_cost=result.cost)
        serialized_paths = serialize_paths(agent_ids, result.paths)
        if verification["verified"]:
            for idx, tr in enumerate(val_transfers):
                arr = int(agent_makespan(result.paths[idx], tr.goal))
                margin = tr.sla_steps - arr
                met = arr <= tr.sla_steps
                if met:
                    sla_met_count += 1
                if worst_sla_margin is None or margin < worst_sla_margin:
                    worst_sla_margin = margin
                foup_sla_report.append(
                    {
                        "oht_id": tr.oht_id,
                        "lot_id": tr.lot_id,
                        "bay": tr.bay,
                        "arrival_steps": arr,
                        "sla_steps": tr.sla_steps,
                        "sla_margin": margin,
                        "sla_met": met,
                    }
                )
            foup_sla_report.sort(key=lambda row: str(row["oht_id"]))
    else:
        verification = {
            "verified": False,
            "message": f"No solution produced (status={result.status}).",
            "sol_cost": None,
            "soc_cost": None,
            "makespan_cost": None,
        }

    standard_cbs_ref: dict[str, Any] | None = None
    if cmp_cbs:
        cbs_res = StandardCBSSolver(
            objective=obj, use_bypass=bypass_flag, max_expansions=cap
        ).solve(instance)
        cbs_ok = False
        if cbs_res.status == "SOLVED" and cbs_res.paths is not None:
            cbs_ok = verify_plan_oracle(
                instance, cbs_res.paths, obj, expected_cost=cbs_res.cost
            )["verified"]
        standard_cbs_ref = {
            "use_bypass": bypass_flag,
            "status": cbs_res.status,
            "cost": cbs_res.cost,
            "verified": cbs_ok,
            "exact_optimal_match": (
                result.status == "SOLVED"
                and cbs_res.status == "SOLVED"
                and result.cost == cbs_res.cost
            ),
            "high_level_expansions": int(cbs_res.stats.high_level_expansions),
            "expansion_savings": int(
                cbs_res.stats.high_level_expansions - result.stats.high_level_expansions
            ),
        }

    return {
        "layout": val_layout.name,
        "objective": obj,
        "use_bypass": bypass_flag,
        "num_ohts": len(val_transfers),
        "status": result.status,
        "cost": result.cost,
        "verification": verification,
        "sla_met_count": sla_met_count,
        "all_slas_met": verification["verified"] and sla_met_count == len(val_transfers),
        "worst_sla_margin": worst_sla_margin,
        "foup_sla_report": foup_sla_report,
        "meta_partition": map_meta_partition(agent_ids, result.meta_partition),
        "stats": extract_deterministic_stats(result),
        "paths": serialized_paths,
        "standard_cbs_comparison": standard_cbs_ref,
    }


def audit_oht_rail_saturation(
    layout: FabRailLayout,
    transfers: Sequence[FOUPTransfer],
    *,
    objective: Objective = "sol",
    max_expansions: int = 5000,
    compare_baselines: bool = True,
    cbs_baseline_cap: int = 250,
) -> dict[str, Any]:
    """Certify saturated cleanroom loop/spur deadlock and validate buffer-stocker lot-split recovery."""
    obj = validate_objective_arg(objective)
    cap = require_positive_int(max_expansions, "max_expansions")
    cmp_base = require_bool(compare_baselines, "compare_baselines")
    base_cap = require_positive_int(cbs_baseline_cap, "cbs_baseline_cap")
    val_layout, val_transfers, instance, agent_ids = _validate_layout_and_transfers(layout, transfers)

    audit_res = CBSStarSolver(objective=obj, use_bypass=True, max_expansions=cap).solve(instance)
    tr_by_id = {t.oht_id: t for t in val_transfers}

    deadlock_core_ohts: list[str] = []
    deadlock_core_lots: list[str] = []
    core_bays: list[str] = []
    diagnosis: str | None = None
    background_ohts: list[str] = []
    background_ohts_coupled: list[str] = []
    background_bays_isolated: bool | None = None
    if audit_res.status == "NO_SOLUTION" and audit_res.deadlock_core is not None:
        deadlock_core_ohts = sorted(agent_ids[a] for a in audit_res.deadlock_core)
        deadlock_core_lots = sorted(tr_by_id[oid].lot_id for oid in deadlock_core_ohts)
        core_bays = sorted({tr_by_id[oid].bay for oid in deadlock_core_ohts})
        diagnosis = format_domain_diagnosis(instance, audit_res.deadlock_core, agent_ids)
        coupled_groups = extract_coupled_groups(agent_ids, audit_res.meta_partition)
        coupled_oht_set = {oid for grp in coupled_groups for oid in grp}
        background_ohts = sorted(
            t.oht_id for t in val_transfers if t.bay not in set(core_bays)
        )
        background_ohts_coupled = sorted(oid for oid in background_ohts if oid in coupled_oht_set)
        background_bays_isolated = len(background_ohts_coupled) == 0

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

    lot_split_recovery: dict[str, Any] | None = None
    if audit_res.status == "NO_SOLUTION" and deadlock_core_ohts and len(val_transfers) > 1:
        core_set = set(deadlock_core_ohts)
        idx_by_oht = {t.oht_id: i for i, t in enumerate(val_transfers)}
        core_transfers = [t for t in val_transfers if t.oht_id in core_set]
        # Compute exact unconstrained distances and SLA slack without coercing unreachable goals to 0.
        dist_by_oht: dict[str, int | None] = {}
        slack_by_oht: dict[str, int | None] = {}
        for tr in core_transfers:
            idx = idx_by_oht[tr.oht_id]
            raw_dist = instance.dist_to_goal[idx].get(tr.start)
            if raw_dist is None:
                dist_by_oht[tr.oht_id] = None
                slack_by_oht[tr.oht_id] = None
            else:
                dist = int(raw_dist)
                dist_by_oht[tr.oht_id] = dist
                slack_by_oht[tr.oht_id] = int(tr.sla_steps) - dist

        # Rank unreachable core transfers first (descending sla_steps, oht_id), then reachable
        # core transfers by descending (sla_slack, oht_id), scanning until a verified SOLVED plan.
        def _defer_rank(tr: FOUPTransfer) -> tuple[int, int, str]:
            slack = slack_by_oht[tr.oht_id]
            if slack is None:
                return (1, int(tr.sla_steps), tr.oht_id)
            return (0, slack, tr.oht_id)

        ranked_core = sorted(core_transfers, key=_defer_rank, reverse=True)
        attempted_deferrals: list[str] = []
        selected_recovery: dict[str, Any] | None = None
        first_recovery: dict[str, Any] | None = None
        for candidate in ranked_core:
            attempted_deferrals.append(candidate.oht_id)
            active_transfers = [t for t in val_transfers if t.oht_id != candidate.oht_id]
            recovered = schedule_oht_interchange(
                val_layout,
                active_transfers,
                objective=obj,
                max_expansions=cap,
                use_bypass=True,
                compare_standard_cbs=False,
            )
            record = {
                "deferred_oht_id": candidate.oht_id,
                "deferred_lot_id": candidate.lot_id,
                "deferred_bay": candidate.bay,
                "attempted_deferrals": list(attempted_deferrals),
                "unconstrained_dist": dist_by_oht[candidate.oht_id],
                "sla_slack": slack_by_oht[candidate.oht_id],
                "active_ohts": len(active_transfers),
                "status": recovered["status"],
                "cost": recovered["cost"],
                "verified": recovered["verification"]["verified"],
                "sol_cost": recovered["verification"]["sol_cost"],
                "makespan_cost": recovered["verification"]["makespan_cost"],
                "all_slas_met": recovered["all_slas_met"],
                "high_level_expansions": recovered["stats"]["high_level_expansions"],
                "paths": recovered["paths"],
            }
            if first_recovery is None:
                first_recovery = record
            if recovered["status"] == "SOLVED" and recovered["verification"]["verified"]:
                selected_recovery = record
                break
        if selected_recovery is None and first_recovery is not None:
            first_recovery["attempted_deferrals"] = list(attempted_deferrals)
            selected_recovery = first_recovery
        lot_split_recovery = selected_recovery

    solvable_verification: dict[str, Any] | None = None
    if audit_res.status == "SOLVED" and audit_res.paths is not None:
        solvable_verification = verify_plan_oracle(
            instance, audit_res.paths, obj, expected_cost=audit_res.cost
        )

    return {
        "layout": val_layout.name,
        "objective": obj,
        "num_ohts": len(val_transfers),
        "status": audit_res.status,
        "cost": audit_res.cost,
        "solvable_verification": solvable_verification,
        "certified_deadlock": audit_res.status == "NO_SOLUTION",
        "deadlock_core_ohts": deadlock_core_ohts,
        "deadlock_core_lots": deadlock_core_lots,
        "deadlock_core_size": len(deadlock_core_ohts),
        "core_bays": core_bays,
        "background_ohts": background_ohts,
        "background_ohts_coupled": background_ohts_coupled,
        "background_bays_isolated": background_bays_isolated,
        "diagnosis": diagnosis,
        "meta_partition": map_meta_partition(agent_ids, audit_res.meta_partition),
        "stats": extract_deterministic_stats(audit_res),
        "standard_cbs_baseline": standard_cbs_audit,
        "lot_split_recovery": lot_split_recovery,
    }


def run_fab_oht_interchange(
    *,
    background_bays: int = 3,
    max_expansions: int = 5000,
    compare_baselines: bool = True,
    cbs_baseline_cap: int = 250,
) -> dict[str, Any]:
    """Run the complete Semiconductor Fab OHT interchange scheduling and saturation audit workflow."""
    k = require_non_negative_int(background_bays, "background_bays")
    cap = require_positive_int(max_expansions, "max_expansions")
    cmp_base = require_bool(compare_baselines, "compare_baselines")
    base_cap = require_positive_int(cbs_baseline_cap, "cbs_baseline_cap")

    scenarios = build_default_fab_scenarios(background_bays=k)
    interchange_layout, interchange_transfers = scenarios["bay_interchange"]
    sat_layout, sat_transfers = scenarios["rail_saturation_audit"]

    interchange_sol = schedule_oht_interchange(
        interchange_layout,
        interchange_transfers,
        objective="sol",
        max_expansions=cap,
        use_bypass=True,
        compare_standard_cbs=cmp_base,
    )
    interchange_makespan = schedule_oht_interchange(
        interchange_layout,
        interchange_transfers,
        objective="makespan",
        max_expansions=cap,
        use_bypass=True,
        compare_standard_cbs=cmp_base,
    )
    saturation_audit = audit_oht_rail_saturation(
        sat_layout,
        sat_transfers,
        objective="sol",
        max_expansions=cap,
        compare_baselines=cmp_base,
        cbs_baseline_cap=base_cap,
    )

    recovery = saturation_audit["lot_split_recovery"]
    sol_ver = interchange_sol["verification"]
    ms_ver = interchange_makespan["verification"]
    objectives_distinct = bool(
        sol_ver["verified"]
        and ms_ver["verified"]
        and interchange_sol["paths"] != interchange_makespan["paths"]
        and sol_ver["sol_cost"] < ms_ver["sol_cost"]
        and ms_ver["makespan_cost"] < sol_ver["makespan_cost"]
    )
    metrics: dict[str, Any] = {
        "background_bays": k,
        "interchange_sol_cost": interchange_sol["cost"],
        "interchange_sol_makespan_cost": sol_ver["makespan_cost"],
        "interchange_makespan_cost": interchange_makespan["cost"],
        "interchange_makespan_sol_cost": ms_ver["sol_cost"],
        "interchange_sol_verified": sol_ver["verified"],
        "interchange_makespan_verified": ms_ver["verified"],
        "interchange_objectives_distinct": objectives_distinct,
        "sol_bypasses_accepted": int(interchange_sol["stats"]["bypasses_accepted"]),
        "makespan_bypasses_accepted": int(interchange_makespan["stats"]["bypasses_accepted"]),
        "interchange_sol_slas_met": int(interchange_sol["sla_met_count"]),
        "interchange_makespan_slas_met": int(interchange_makespan["sla_met_count"]),
        "interchange_sol_all_slas_met": bool(interchange_sol["all_slas_met"]),
        "interchange_makespan_all_slas_met": bool(interchange_makespan["all_slas_met"]),
        "saturation_deadlock_certified": saturation_audit["certified_deadlock"],
        "saturation_core_size": saturation_audit["deadlock_core_size"],
        "saturation_max_meta_size": saturation_audit["stats"]["max_meta_agent_size"],
        "background_bays_isolated": saturation_audit["background_bays_isolated"],
        "lot_split_recovery_verified": bool(recovery and recovery["verified"]),
    }
    if cmp_base and interchange_sol["standard_cbs_comparison"] is not None:
        metrics["sol_expansion_savings"] = interchange_sol["standard_cbs_comparison"][
            "expansion_savings"
        ]
        metrics["makespan_expansion_savings"] = interchange_makespan["standard_cbs_comparison"][
            "expansion_savings"
        ]
        metrics["standard_cbs_saturation_status"] = saturation_audit["standard_cbs_baseline"][
            "status"
        ]

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "interchange_sol": interchange_sol,
            "interchange_makespan": interchange_makespan,
            "saturation_audit": saturation_audit,
        },
    }
