"""Internal shared validation, serialization, and verification helpers for practical use cases."""

from __future__ import annotations

import itertools
import random
from typing import Any, Mapping, Sequence

from cbs_star import (
    Coord,
    GridMap,
    MAPFInstance,
    Objective,
    PrioritizedPlanner,
    SolveResult,
    evaluate_solution_cost,
    explain_deadlock_core,
    first_conflict,
    verify_solution,
)
from cbs_star.mapf_types import validate_objective


def is_strict_int(value: object) -> bool:
    """Return True iff `value` is an `int` and not a `bool`."""
    return isinstance(value, int) and not isinstance(value, bool)


def require_positive_int(value: object, name: str) -> int:
    """Validate that `value` is a strict integer >= 1."""
    if not is_strict_int(value) or value < 1:  # type: ignore[operator]
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}.")
    return int(value)  # type: ignore[arg-type]


def require_non_negative_int(value: object, name: str) -> int:
    """Validate that `value` is a strict integer >= 0."""
    if not is_strict_int(value) or value < 0:  # type: ignore[operator]
        raise ValueError(f"{name} must be an integer >= 0, got {value!r}.")
    return int(value)  # type: ignore[arg-type]


def require_bool(value: object, name: str) -> bool:
    """Validate that `value` is strictly a `bool`."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}.")
    return value


def require_non_empty_str(value: object, name: str) -> str:
    """Validate that `value` is a non-empty, non-whitespace string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}.")
    return value


def validate_coord(coord: object, label: str) -> Coord:
    """Validate a strict `(row, col)` tuple of non-boolean ints."""
    if (
        not isinstance(coord, tuple)
        or len(coord) != 2
        or not is_strict_int(coord[0])
        or not is_strict_int(coord[1])
    ):
        raise ValueError(f"{label} must be a (row, col) tuple of ints, got {coord!r}.")
    return (int(coord[0]), int(coord[1]))


def validate_ascii_rows(rows: object, name: str = "ascii_rows") -> tuple[str, ...]:
    """Validate an ASCII grid layout sequence and return an immutable tuple of rows."""
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence) or len(rows) == 0:
        raise ValueError(f"{name} must be a non-empty sequence of strings.")
    out: list[str] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, str) or len(row) == 0:
            raise ValueError(f"{name}[{idx}] must be a non-empty string, got {row!r}.")
        out.append(row)
    # Validate rectangular shape and characters via GridMap.from_ascii.
    GridMap.from_ascii(out)
    return tuple(out)


def validate_objective_arg(objective: object) -> Objective:
    """Validate MAPF objective string ('sol', 'soc', or 'makespan')."""
    if not isinstance(objective, str):
        raise ValueError(f"objective must be a string, got {objective!r}.")
    return validate_objective(objective)


def serialize_paths(
    agent_ids: Sequence[str],
    paths: Mapping[int, Sequence[Coord]],
) -> dict[str, list[list[int]]]:
    """Convert internal integer-keyed paths into fresh JSON-safe dict keyed by sorted agent ID."""
    indexed = sorted(range(len(agent_ids)), key=lambda i: agent_ids[i])
    return {
        agent_ids[i]: [[int(r), int(c)] for (r, c) in paths[i]]
        for i in indexed
    }


def map_meta_partition(
    agent_ids: Sequence[str],
    meta_partition: tuple[tuple[int, ...], ...],
) -> list[list[str]]:
    """Map integer meta-agent tuples to sorted lists of domain agent IDs."""
    mapped = [sorted(agent_ids[a] for a in group) for group in meta_partition]
    mapped.sort()
    return mapped


def extract_coupled_groups(
    agent_ids: Sequence[str],
    meta_partition: tuple[tuple[int, ...], ...],
) -> list[list[str]]:
    """Return all multi-agent merged groups (size > 1) as sorted domain ID lists."""
    coupled = [sorted(agent_ids[a] for a in group) for group in meta_partition if len(group) > 1]
    coupled.sort()
    return coupled


def format_domain_diagnosis(
    instance: MAPFInstance,
    deadlock_core: tuple[int, ...],
    agent_ids: Sequence[str],
) -> str:
    """Enrich `explain_deadlock_core` output with domain-level agent identifiers."""
    raw = explain_deadlock_core(instance, deadlock_core)
    if not deadlock_core:
        return raw
    raw_indices = ", ".join(str(a) for a in deadlock_core)
    domain_ids = ", ".join(sorted(agent_ids[a] for a in deadlock_core))
    if f"Deadlock core {{{raw_indices}}}" in raw:
        return raw.replace(
            f"Deadlock core {{{raw_indices}}}",
            f"Deadlock core {{{domain_ids}}}",
            1,
        )
    if len(deadlock_core) == 1:
        a = deadlock_core[0]
        if raw.startswith(f"Agent {a} "):
            return raw.replace(f"Agent {a} ", f"Agent {agent_ids[a]} ", 1)
    return f"Deadlock core {{{domain_ids}}}: {raw}"


def verify_plan_oracle(
    instance: MAPFInstance,
    paths: Mapping[int, Sequence[Coord]],
    objective: Objective,
    expected_cost: int | None = None,
) -> dict[str, Any]:
    """Independently verify plan validity, conflict-freeness, and exact SOL/SOC/makespan costs."""
    ok, msg = verify_solution(
        instance,
        paths,
        objective=objective,
        expected_cost=expected_cost,
    )
    conflict = first_conflict(paths, instance.num_agents) if ok else None
    if ok and conflict is not None:
        ok = False
        msg = f"Independent conflict scan detected conflict: {conflict}."

    sol_cost: int | None = None
    soc_cost: int | None = None
    makespan_cost: int | None = None
    if ok:
        sol_cost = int(evaluate_solution_cost(instance, paths, "sol"))
        soc_cost = int(evaluate_solution_cost(instance, paths, "soc"))
        makespan_cost = int(evaluate_solution_cost(instance, paths, "makespan"))

    return {
        "verified": bool(ok),
        "message": str(msg),
        "sol_cost": sol_cost,
        "soc_cost": soc_cost,
        "makespan_cost": makespan_cost,
    }


def extract_deterministic_stats(result: SolveResult) -> dict[str, int]:
    """Extract strictly deterministic search counters from SolveResult (excluding wall-clock time)."""
    s = result.stats
    return {
        "high_level_expansions": int(s.high_level_expansions),
        "high_level_generated": int(s.high_level_generated),
        "bypasses_accepted": int(s.bypasses_accepted),
        "repeated_signature_checks": int(s.repeated_signature_checks),
        "loops_detected": int(s.loops_detected),
        "merges_performed": int(s.merges_performed),
        "max_meta_agent_size": int(s.max_meta_agent_size),
        "low_level_calls": int(s.low_level_calls),
        "low_level_phase1_expansions": int(s.low_level_phase1_expansions),
        "low_level_phase2_expansions": int(s.low_level_phase2_expansions),
    }


def run_prioritized_multi_order(
    instance: MAPFInstance,
    objective: Objective,
    focus_indices: Sequence[int] | None = None,
    max_orders: int = 6,
    seed: int | None = None,
) -> dict[str, Any]:
    """Run PrioritizedPlanner across deterministic candidate priority orders for a fair baseline."""
    cap = require_positive_int(max_orders, "max_orders")
    if seed is not None and not is_strict_int(seed):
        raise ValueError(f"seed must be an integer or None, got {seed!r}.")
    n = instance.num_agents
    if n == 0:
        return {
            "orders_tried": 1,
            "orders_solved": 1,
            "best_status": "SOLVED",
            "best_cost": 0,
            "default_order_status": "SOLVED",
            "default_order_cost": 0,
        }

    orders: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()

    def add_order(order: Sequence[int]) -> None:
        tup = tuple(order)
        if tup not in seen and len(orders) < cap:
            seen.add(tup)
            orders.append(tup)

    # 1. Default index order (always evaluated first so default_order_status is invariant).
    add_order(range(n))

    # 2. Candidate permutations beyond default order: keep focus-zone permutations separate from
    #    global fallback heuristics so seeded sweeps exhaust all distinct focus orderings first.
    focus_candidates: list[tuple[int, ...]] = []
    if focus_indices:
        focus = tuple(focus_indices)
        rest = tuple(i for i in range(n) if i not in set(focus))
        for perm in itertools.permutations(focus):
            focus_candidates.append(perm + rest)

    global_candidates: list[tuple[int, ...]] = [tuple(reversed(range(n)))]
    by_dist_asc = tuple(
        sorted(
            range(n),
            key=lambda i: (
                abs(instance.starts[i][0] - instance.goals[i][0])
                + abs(instance.starts[i][1] - instance.goals[i][1]),
                i,
            ),
        )
    )
    global_candidates.append(by_dist_asc)
    global_candidates.append(tuple(reversed(by_dist_asc)))

    if seed is not None:
        rng = random.Random(int(seed))
        if len(focus_candidates) > 1:
            rng.shuffle(focus_candidates)
        if len(global_candidates) > 1:
            rng.shuffle(global_candidates)

    for cand in itertools.chain(focus_candidates, global_candidates):
        add_order(cand)
        if len(orders) >= cap:
            break

    orders_solved = 0
    best_cost: int | None = None
    default_status = "NO_SOLUTION"
    default_cost: int | None = None

    for idx, order in enumerate(orders):
        res = PrioritizedPlanner(objective=objective, priority_order=order).solve(instance)
        verified = False
        if res.status == "SOLVED" and res.paths is not None:
            verified, _ = verify_solution(
                instance, res.paths, objective=objective, expected_cost=res.cost
            )
        if idx == 0:
            default_status = res.status if (res.status != "SOLVED" or verified) else "INVALID"
            default_cost = res.cost if verified else None
        if res.status == "SOLVED" and verified and res.cost is not None:
            orders_solved += 1
            if best_cost is None or res.cost < best_cost:
                best_cost = int(res.cost)

    return {
        "orders_tried": len(orders),
        "orders_solved": orders_solved,
        "best_status": "SOLVED" if orders_solved > 0 else "NO_SOLUTION",
        "best_cost": best_cost,
        "default_order_status": default_status,
        "default_order_cost": default_cost,
    }
