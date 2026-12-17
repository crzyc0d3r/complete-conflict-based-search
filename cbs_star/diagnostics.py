"""Deterministic natural-language diagnostics and ASCII visualizers for CBS*."""

from __future__ import annotations

from collections import deque
from typing import Mapping, Sequence

from .cbs_star import SolveResult
from .mapf_types import Coord, GridMap, MAPFInstance


def _connected_component(grid: GridMap, seed: Coord) -> set[Coord]:
    visited: set[Coord] = {seed}
    queue: deque[Coord] = deque([seed])
    while queue:
        u = queue.popleft()
        for v in grid.neighbors(u):
            if v not in visited:
                visited.add(v)
                queue.append(v)
    return visited


def explain_deadlock_core(instance: MAPFInstance, deadlock_core: tuple[int, ...]) -> str:
    """Produce a concise, deterministic structural explanation for an infeasible core."""
    if not deadlock_core:
        return "No localized deadlock core identified; constraint tree exhausted."

    grid = instance.grid
    # 1. Check static reachability disconnect.
    for a in deadlock_core:
        if instance.starts[a] not in instance.dist_to_goal[a]:
            return (
                f"Agent {a} cannot reach goal {instance.goals[a]} from start "
                f"{instance.starts[a]} (disconnected static grid components)."
            )

    # 2. Analyze the connected component induced by the core's start vertex.
    comp = _connected_component(grid, instance.starts[deadlock_core[0]])
    num_vertices = len(comp)
    num_agents = len(deadlock_core)
    num_edges = sum(len(grid.neighbors(v)) for v in comp) // 2
    degrees = [len(grid.neighbors(v)) for v in comp]
    max_deg = max(degrees, default=0)
    min_deg = min(degrees, default=0)
    num_leaves = sum(1 for d in degrees if d == 1)

    is_tree = num_edges == num_vertices - 1
    is_path = is_tree and max_deg <= 2
    is_pure_cycle = num_edges == num_vertices and min_deg == 2 and max_deg == 2
    is_star = is_tree and sum(1 for d in degrees if d >= 3) == 1 and num_leaves == num_vertices - 1
    free_cells = num_vertices - num_agents

    agents_str = ", ".join(str(a) for a in deadlock_core)
    if is_path:
        return (
            f"Deadlock core {{{agents_str}}} lies in a 1D corridor of {num_vertices} cells "
            f"(no passing vertices); agent order along the path is invariant, making the swap unsolvable."
        )
    if is_star and free_cells <= 1:
        return (
            f"Deadlock core {{{agents_str}}} occupies {num_agents} of {num_vertices} cells on a "
            f"star graph K_{{1,{num_leaves}}} with only {free_cells} free cell; leaves cannot permute."
        )
    if is_tree and free_cells <= 1:
        return (
            f"Deadlock core {{{agents_str}}} occupies {num_agents} of {num_vertices} cells in a "
            f"capacity-limited tree/passing-bay topology ({free_cells} free cell); no agent swap is reachable."
        )
    if is_pure_cycle:
        return (
            f"Deadlock core {{{agents_str}}} ({num_agents} agents) lies on a simple cycle of length "
            f"{num_vertices}; cyclic agent orientation is topologically invariant and forbids transposition."
        )
    if free_cells == 0 and num_leaves >= 1:
        return (
            f"Deadlock core {{{agents_str}}} completely fills a {num_vertices}-cell cycle-with-leaf "
            f"component (0 free cells); an agent on a degree-1 leaf cannot participate in any cycle move."
        )

    return (
        f"Deadlock core {{{agents_str}}} ({num_agents} agents on a {num_vertices}-cell, "
        f"{num_edges}-edge component with {free_cells} free cells) has no feasible joint trajectory "
        f"under unconstrained Phase-2 timeless A*."
    )


def format_ascii_grid(
    instance: MAPFInstance,
    paths: Mapping[int, Sequence[Coord]] | None = None,
) -> str:
    """Render an instance grid with start markers (0-9/A-Z), walls ('#'), and optional path traces ('+')."""
    grid = instance.grid
    canvas = [
        ["#" if (r, c) in grid.obstacles else "." for c in range(grid.width)]
        for r in range(grid.height)
    ]
    labels = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if paths is not None:
        for path in paths.values():
            for cell in path:
                if grid.in_bounds(cell) and canvas[cell[0]][cell[1]] == ".":
                    canvas[cell[0]][cell[1]] = "+"
    for i, s in enumerate(instance.starts):
        ch = labels[i] if i < len(labels) else "*"
        canvas[s[0]][s[1]] = ch
    lines = ["".join(row) for row in canvas]
    if paths is not None:
        lines.append(f"(solution contains {len(paths)} agent paths; '+' marks traversed cells)")
    return "\n".join(lines)


def format_solve_result(instance: MAPFInstance, result: SolveResult) -> str:
    """Format a SolveResult into a readable multi-line diagnostic report."""
    s = result.stats
    lines = [
        f"Instance       : {instance.name or '<unnamed>'} "
        f"({instance.grid.height}x{instance.grid.width}, {instance.num_agents} agents)",
        f"Status         : {result.status} ({result.reason})",
        f"Objective      : {result.objective.upper()}",
        f"Cost           : {result.cost if result.cost is not None else 'N/A'}",
        f"CT Expansions  : {s.high_level_expansions} (generated={s.high_level_generated}, "
        f"bypasses={s.bypasses_accepted})",
        f"Loop/Merge     : sig_checks={s.repeated_signature_checks}, loops={s.loops_detected}, "
        f"merges={s.merges_performed}, max_meta_size={s.max_meta_agent_size}",
        f"Low-Level      : calls={s.low_level_calls}, p1_exp={s.low_level_phase1_expansions}, "
        f"p2_exp={s.low_level_phase2_expansions}, res_hits={s.result_cache_hits}, "
        f"suf_hits={s.suffix_cache_hits}",
        f"Elapsed        : {s.elapsed_ms:.2f} ms",
    ]
    if result.deadlock_core is not None:
        lines.append(f"Deadlock Core  : {result.deadlock_core}")
        lines.append(f"Diagnosis      : {explain_deadlock_core(instance, result.deadlock_core)}")
    return "\n".join(lines)
