"""Unsolvable (6 deadlock classes) and solvable (>= 25 grids) MAPF benchmark suites."""

from __future__ import annotations

from typing import Iterable, Sequence

from .cbs_star import CBSStarSolver, PrioritizedPlanner, SolveResult, StandardCBSSolver
from .mapf_types import Coord, GridMap, MAPFInstance, Objective, verify_solution

UNSOLVABLE_CLASSES: tuple[str, ...] = (
    "corridor_swap",
    "capacity_limited_passing_bay",
    "scalable_cycle_transposition",
    "localized_cycle_transposition",
    "cycle_leaf_swap",
    "star_leaf_permutation",
)


def _validate_k(num_distractors: int) -> int:
    if isinstance(num_distractors, bool) or not isinstance(num_distractors, int) or num_distractors < 0:
        raise ValueError(f"num_distractors must be an integer >= 0, got {num_distractors!r}.")
    return num_distractors


def _append_distractor_lanes(
    core_rows: Sequence[str],
    core_starts: Sequence[Coord],
    core_goals: Sequence[Coord],
    num_distractors: int,
    name: str,
    class_name: str,
    expected_core_size: int,
) -> MAPFInstance:
    """Attach `num_distractors` independent solvable horizontal lanes below a wall separator."""
    lane_width = max(4, max(len(r) for r in core_rows))
    rows: list[str] = [row.ljust(lane_width, "#") for row in core_rows]
    starts: list[Coord] = list(core_starts)
    goals: list[Coord] = list(core_goals)

    if num_distractors > 0:
        # Solid wall separator isolates the deadlock core from distractor lanes.
        rows.append("#" * lane_width)
        for d in range(num_distractors):
            r_idx = len(rows)
            rows.append("...." + "#" * (lane_width - 4))
            if d % 2 == 0:
                starts.append((r_idx, 0))
                goals.append((r_idx, 3))
            else:
                starts.append((r_idx, 3))
                goals.append((r_idx, 0))
            if d + 1 < num_distractors:
                rows.append("#" * lane_width)

    grid = GridMap.from_ascii(rows)
    return MAPFInstance(
        grid=grid,
        starts=starts,
        goals=goals,
        name=name,
        metadata={
            "benchmark_kind": "unsolvable",
            "deadlock_class": class_name,
            "num_distractors": num_distractors,
            "expected_core_size": expected_core_size,
        },
    )


class UnsolvableInstanceGenerator:
    """Deterministic generator for all 6 unsolvable MAPF deadlock classes."""

    @staticmethod
    def corridor_swap(num_distractors: int = 2) -> MAPFInstance:
        """Class 1: Two agents swapping ends of a 1-wide corridor (core size = 2)."""
        k = _validate_k(num_distractors)
        core_rows = ["...."]
        core_starts = [(0, 0), (0, 3)]
        core_goals = [(0, 3), (0, 0)]
        return _append_distractor_lanes(
            core_rows=core_rows,
            core_starts=core_starts,
            core_goals=core_goals,
            num_distractors=k,
            name=f"corridor_swap_k{k}",
            class_name="corridor_swap",
            expected_core_size=2,
        )

    @staticmethod
    def capacity_limited_passing_bay(num_distractors: int = 2) -> MAPFInstance:
        """Class 2: Corridor with a capacity-1 passing bay exhausted by a 3rd agent (core size = 3).

        Any 2 agents alone can pass using the bay at (1, 1), but all 3 agents on the
        4-vertex tree leave only 1 empty vertex, making the corridor swap unsolvable.
        """
        k = _validate_k(num_distractors)
        core_rows = [
            "...#",
            "#.##",
        ]
        core_starts = [(0, 0), (0, 2), (0, 1)]
        core_goals = [(0, 2), (0, 0), (1, 1)]
        return _append_distractor_lanes(
            core_rows=core_rows,
            core_starts=core_starts,
            core_goals=core_goals,
            num_distractors=k,
            name=f"capacity_limited_passing_bay_k{k}",
            class_name="capacity_limited_passing_bay",
            expected_core_size=3,
        )

    @staticmethod
    def scalable_cycle_transposition(num_distractors: int = 2) -> MAPFInstance:
        """Class 3: Single connected grid cycle whose perimeter scales with k (core size = 3).

        Agents 0 and 1 are transposed across an adjacent edge on the cycle while all k
        distractors reside on the SAME connected cycle. Because cyclic orientation of any
        3 agents on a simple cycle is invariant, CBS* isolates a size-3 core without
        coupling all k + 2 agents.
        """
        k = _validate_k(num_distractors)
        if k < 1:
            raise ValueError(
                "scalable_cycle_transposition requires num_distractors >= 1 "
                f"(cycle orientation invariance requires >= 3 agents), got {num_distractors!r}."
            )
        # 3 x width hollow rectangle has perimeter P = 2 * width + 2 >= max(8, k + 3).
        width = max(3, (k + 2) // 2 + 1)
        rows = [
            "." * width,
            "." + "#" * (width - 2) + ".",
            "." * width,
        ]
        # Walk perimeter clockwise: length P = 2 * width + 2.
        cycle: list[Coord] = []
        for c in range(width):
            cycle.append((0, c))
        cycle.append((1, width - 1))
        for c in range(width - 1, -1, -1):
            cycle.append((2, c))
        cycle.append((1, 0))

        # Agents 0 & 1 are transposed across edge cycle[0] <-> cycle[1].
        starts: list[Coord] = [cycle[0], cycle[1]]
        goals: list[Coord] = [cycle[1], cycle[0]]

        # Place distractors on the cycle (starting with neighbors cycle[2] and cycle[-1]).
        remaining_indices: list[int] = []
        if k >= 1:
            remaining_indices.append(2)
        if k >= 2:
            remaining_indices.append(len(cycle) - 1)
        idx = 3
        while len(remaining_indices) < k:
            if idx not in remaining_indices:
                remaining_indices.append(idx)
            idx += 1

        for ci in remaining_indices:
            pos = cycle[ci]
            starts.append(pos)
            goals.append(pos)

        grid = GridMap.from_ascii(rows)
        return MAPFInstance(
            grid=grid,
            starts=starts,
            goals=goals,
            name=f"scalable_cycle_transposition_k{k}",
            metadata={
                "benchmark_kind": "unsolvable",
                "deadlock_class": "scalable_cycle_transposition",
                "num_distractors": k,
                "cycle_length": len(cycle),
                "expected_core_size": 3,
            },
        )

    @staticmethod
    def localized_cycle_transposition(num_distractors: int = 2) -> MAPFInstance:
        """Class 4: Localized 4-cycle transposition of 3 agents plus k isolated distractors (core size = 3)."""
        k = _validate_k(num_distractors)
        core_rows = [
            "..##",
            "..##",
        ]
        # Clockwise start order (0, 1, 2) vs clockwise goal order (1, 0, 2): reversed orientation.
        core_starts = [(0, 0), (0, 1), (1, 1)]
        core_goals = [(0, 1), (0, 0), (1, 0)]
        return _append_distractor_lanes(
            core_rows=core_rows,
            core_starts=core_starts,
            core_goals=core_goals,
            num_distractors=k,
            name=f"localized_cycle_transposition_k{k}",
            class_name="localized_cycle_transposition",
            expected_core_size=3,
        )

    @staticmethod
    def cycle_leaf_swap(num_distractors: int = 2) -> MAPFInstance:
        """Class 5: Fully occupied 4-cycle with 1 attached leaf (5 cells, 5 agents; core size = 5).

        Every proper subset of size <= 4 is solvable, but when all 5 vertices are occupied,
        no collision-free bijection without edge swaps can move the agent out of the degree-1 leaf.
        """
        k = _validate_k(num_distractors)
        core_rows = [
            "...#",
            "..##",
        ]
        # Cycle: (0,0)-(0,1)-(1,1)-(1,0), Leaf: (0,2) attached to (0,1).
        # Agents 0 and 1 swap cycle hub (0,1) <-> leaf (0,2); agents 2, 3, 4 occupy the rest of the cycle.
        core_starts = [(0, 1), (0, 2), (0, 0), (1, 0), (1, 1)]
        core_goals = [(0, 2), (0, 1), (0, 0), (1, 0), (1, 1)]
        return _append_distractor_lanes(
            core_rows=core_rows,
            core_starts=core_starts,
            core_goals=core_goals,
            num_distractors=k,
            name=f"cycle_leaf_swap_k{k}",
            class_name="cycle_leaf_swap",
            expected_core_size=5,
        )

    @staticmethod
    def star_leaf_permutation(num_distractors: int = 2) -> MAPFInstance:
        """Class 6: 4-leaf star K_{1,4} with 4 agents permuting leaves (core size = 4).

        Every 2- or 3-agent subset is solvable by using a free leaf as a passing bay,
        while all 4 agents on the 5-vertex tree have only 1 free cell (center) and cannot permute.
        """
        k = _validate_k(num_distractors)
        core_rows = [
            "#.##",
            "...#",
            "#.##",
        ]
        core_starts = [(0, 1), (2, 1), (1, 0), (1, 2)]
        core_goals = [(2, 1), (0, 1), (1, 2), (1, 0)]
        return _append_distractor_lanes(
            core_rows=core_rows,
            core_starts=core_starts,
            core_goals=core_goals,
            num_distractors=k,
            name=f"star_leaf_permutation_k{k}",
            class_name="star_leaf_permutation",
            expected_core_size=4,
        )

    @classmethod
    def generate(cls, deadlock_class: str, num_distractors: int = 2) -> MAPFInstance:
        """Generate a single unsolvable instance by class name and distractor count."""
        generators = {
            "corridor_swap": cls.corridor_swap,
            "capacity_limited_passing_bay": cls.capacity_limited_passing_bay,
            "scalable_cycle_transposition": cls.scalable_cycle_transposition,
            "localized_cycle_transposition": cls.localized_cycle_transposition,
            "cycle_leaf_swap": cls.cycle_leaf_swap,
            "star_leaf_permutation": cls.star_leaf_permutation,
        }
        if deadlock_class not in generators:
            raise ValueError(
                f"Unknown deadlock class {deadlock_class!r}; expected one of {UNSOLVABLE_CLASSES}."
            )
        return generators[deadlock_class](num_distractors)

    @classmethod
    def generate_suite(cls, k_values: Iterable[int] = range(2, 13)) -> list[MAPFInstance]:
        """Generate the full 6-class unsolvable sweep across all `k_values`."""
        instances: list[MAPFInstance] = []
        for cls_name in UNSOLVABLE_CLASSES:
            for k in k_values:
                instances.append(cls.generate(cls_name, k))
        return instances


def generate_solvable_benchmarks() -> list[MAPFInstance]:
    """Return 29 deterministic solvable MAPF grid benchmarks covering priority inversions,
    SOL-vs-SOC goal step-off semantics, bypass-rich crossings, bottlenecks, cycles, stars,
    warehouses, and edge invariants."""
    instances: list[MAPFInstance] = []

    def add(
        name: str,
        ascii_rows: Sequence[str],
        starts: Sequence[Coord],
        goals: Sequence[Coord],
        category: str,
    ) -> None:
        instances.append(
            MAPFInstance(
                grid=GridMap.from_ascii(ascii_rows),
                starts=starts,
                goals=goals,
                name=name,
                metadata={"benchmark_kind": "solvable", "category": category},
            )
        )

    # --- Group A: Priority-inversion / yield / passing-bay (7 instances; PrioritizedPlanner fails) ---
    add(
        "passing_bay_priority_inversion",
        [
            "...",
            "#.#",
        ],
        starts=[(0, 0), (0, 2)],
        goals=[(0, 1), (0, 0)],
        category="priority_inversion",
    )
    add(
        "goal_blocker_step_off",
        [
            "....",
            "#.##",
        ],
        starts=[(0, 1), (0, 0)],
        goals=[(0, 1), (0, 3)],
        category="priority_inversion",
    )
    add(
        "delayed_goal_step_off",
        [
            "......",
            "####.#",
        ],
        starts=[(0, 4), (0, 0)],
        goals=[(0, 4), (0, 5)],
        category="priority_inversion",
    )
    add(
        "double_doorway_yield",
        [
            "..#..",
            ".....",
            "..#..",
        ],
        starts=[(1, 1), (1, 0), (1, 4)],
        goals=[(1, 2), (1, 4), (1, 0)],
        category="priority_inversion",
    )
    add(
        "narrow_bay_two_swaps",
        [
            "....",
            "##.#",
            "##.#",
        ],
        starts=[(0, 0), (0, 3), (0, 1)],
        goals=[(0, 1), (0, 0), (0, 3)],
        category="priority_inversion",
    )
    add(
        "dead_end_evacuation",
        [
            "....#",
            "##...",
        ],
        starts=[(0, 1), (0, 0)],
        goals=[(0, 0), (1, 4)],
        category="priority_inversion",
    )
    add(
        "triple_corridor_handoff",
        [
            ".....",
            "##.##",
            "##.##",
        ],
        starts=[(0, 1), (0, 0), (0, 4)],
        goals=[(0, 2), (0, 4), (0, 0)],
        category="priority_inversion",
    )

    # --- Group B: Open grids & warehouse crossings (8 instances; strong bypass expansion gains) ---
    add(
        "open_5x5_cross_2",
        ["....."] * 5,
        starts=[(0, 0), (0, 4)],
        goals=[(4, 4), (4, 0)],
        category="bypass_crossing",
    )
    add(
        "open_5x5_cross_4",
        ["....."] * 5,
        starts=[(0, 0), (0, 4), (4, 0), (4, 4)],
        goals=[(4, 4), (4, 0), (0, 4), (0, 0)],
        category="bypass_crossing",
    )
    add(
        "open_6x6_cross_4",
        ["......"] * 6,
        starts=[(0, 2), (5, 2), (2, 0), (2, 5)],
        goals=[(5, 2), (0, 2), (2, 5), (2, 0)],
        category="bypass_crossing",
    )
    add(
        "open_6x6_cross_6",
        ["......"] * 6,
        starts=[(0, 1), (0, 4), (5, 1), (5, 4), (2, 0), (3, 5)],
        goals=[(5, 4), (5, 1), (0, 4), (0, 1), (2, 5), (3, 0)],
        category="bypass_crossing",
    )
    add(
        "open_7x7_diamond_6",
        ["......."] * 7,
        starts=[(0, 3), (6, 3), (3, 0), (3, 6), (0, 0), (6, 6)],
        goals=[(6, 3), (0, 3), (3, 6), (3, 0), (6, 6), (0, 0)],
        category="bypass_crossing",
    )
    add(
        "open_8x8_swarm_6",
        ["........"] * 8,
        starts=[(0, 1), (0, 6), (7, 1), (7, 6), (3, 0), (4, 7)],
        goals=[(7, 6), (7, 1), (0, 6), (0, 1), (4, 7), (3, 0)],
        category="bypass_crossing",
    )
    add(
        "room_pillars_5x7_4",
        [
            ".......",
            ".#.#.#.",
            ".......",
            ".#.#.#.",
            ".......",
        ],
        starts=[(0, 0), (0, 6), (4, 0), (4, 6)],
        goals=[(4, 6), (4, 0), (0, 6), (0, 0)],
        category="bypass_crossing",
    )
    add(
        "warehouse_aisles_6x8_5",
        [
            "........",
            ".##..##.",
            ".##..##.",
            "........",
            ".##..##.",
            "........",
        ],
        starts=[(0, 0), (0, 7), (3, 0), (3, 7), (5, 3)],
        goals=[(5, 7), (5, 0), (3, 7), (3, 0), (0, 3)],
        category="bypass_crossing",
    )

    # --- Group C: Structured topologies, cycles, stars, bridges, rooms (10 instances) ---
    add(
        "solvable_passing_bay_swap_2",
        [
            "...",
            "#.#",
        ],
        starts=[(0, 0), (0, 2)],
        goals=[(0, 2), (0, 0)],
        category="structured_topology",
    )
    add(
        "solvable_cycle_rotation_4",
        [
            "..",
            "..",
        ],
        starts=[(0, 0), (0, 1), (1, 1), (1, 0)],
        goals=[(0, 1), (1, 1), (1, 0), (0, 0)],
        category="structured_topology",
    )
    add(
        "solvable_cycle_swap_2",
        [
            "..",
            "..",
        ],
        starts=[(0, 0), (0, 1)],
        goals=[(0, 1), (0, 0)],
        category="structured_topology",
    )
    add(
        "solvable_cycle_leaf_3",
        [
            "...",
            "..#",
        ],
        starts=[(0, 1), (0, 2), (0, 0)],
        goals=[(0, 2), (0, 1), (1, 1)],
        category="structured_topology",
    )
    add(
        "solvable_star_swap_2",
        [
            "#.#",
            "...",
            "#.#",
        ],
        starts=[(0, 1), (2, 1)],
        goals=[(2, 1), (0, 1)],
        category="structured_topology",
    )
    add(
        "solvable_star_perm_3",
        [
            "#.#",
            "...",
            "#.#",
        ],
        starts=[(0, 1), (2, 1), (1, 0)],
        goals=[(2, 1), (0, 1), (1, 2)],
        category="structured_topology",
    )
    add(
        "two_room_bridge_4",
        [
            "...#...",
            ".......",
            ".......",
            "...#...",
        ],
        starts=[(0, 0), (3, 0), (0, 6), (3, 6)],
        goals=[(0, 6), (3, 6), (0, 0), (3, 0)],
        category="structured_topology",
    )
    add(
        "figure_eight_3",
        [
            "..#..",
            ".....",
            "..#..",
        ],
        starts=[(0, 0), (2, 0), (0, 4)],
        goals=[(2, 4), (0, 4), (2, 0)],
        category="structured_topology",
    )
    add(
        "slalom_corridor_3",
        [
            "#.#.#.",
            "......",
            ".#.#.#",
        ],
        starts=[(1, 0), (1, 5), (0, 1)],
        goals=[(1, 5), (1, 0), (2, 4)],
        category="structured_topology",
    )
    add(
        "plus_intersection_4",
        [
            "#..#.",
            ".....",
            ".....",
            "#..#.",
        ],
        starts=[(0, 1), (3, 2), (1, 0), (2, 4)],
        goals=[(3, 1), (0, 2), (1, 4), (2, 0)],
        category="structured_topology",
    )

    # --- Group D: Edge cases & non-loop invariance (4 instances) ---
    add(
        "single_agent_maze",
        [
            ".#...",
            ".#.#.",
            "...#.",
            "##.#.",
            ".....",
        ],
        starts=[(0, 0)],
        goals=[(4, 0)],
        category="edge_case",
    )
    add(
        "zero_conflict_parallel_4",
        [
            ".....",
            "#####",
            ".....",
            "#####",
            ".....",
            "#####",
            ".....",
        ],
        starts=[(0, 0), (2, 4), (4, 0), (6, 4)],
        goals=[(0, 4), (2, 0), (4, 4), (6, 0)],
        category="edge_case",
    )
    add(
        "already_at_goal_3",
        ["..."] * 3,
        starts=[(0, 0), (1, 1), (2, 2)],
        goals=[(0, 0), (1, 1), (2, 2)],
        category="edge_case",
    )
    add(
        "repeated_sig_non_loop",
        [
            "#..##",
            ".....",
            "##.##",
            "##.##",
        ],
        # All 3 agents naturally converge on (1, 2) at t = 2 without zero-cost bypasses.
        # Splitting (0, 1) at t = 2 and then (1, 2) at t = 2 causes (0, 1) to collide again
        # at ('vertex', 0, 1, (1, 2)) at t = 3 > tau = 2 with non-repeating Q_s -> stays unmerged!
        starts=[(1, 0), (3, 2), (1, 4)],
        goals=[(1, 4), (0, 2), (0, 1)],
        category="non_loop_invariance",
    )

    return instances


def get_benchmark_preset(name: str) -> MAPFInstance:
    """Resolve a named solvable or unsolvable preset (e.g., 'corridor_swap_k4' or 'open_5x5_cross_4')."""
    for inst in generate_solvable_benchmarks():
        if inst.name == name:
            return inst

    for cls_name in UNSOLVABLE_CLASSES:
        prefix = f"{cls_name}_k"
        if name == cls_name:
            return UnsolvableInstanceGenerator.generate(cls_name, 2)
        if name.startswith(prefix):
            suffix = name[len(prefix) :]
            if suffix.isdigit():
                return UnsolvableInstanceGenerator.generate(cls_name, int(suffix))

    available = [inst.name for inst in generate_solvable_benchmarks()] + [
        f"{c}_k<N>" for c in UNSOLVABLE_CLASSES
    ]
    raise KeyError(f"Unknown preset {name!r}. Available presets include: {', '.join(available[:12])} ...")


def run_unsolvable_benchmark(
    k_values: Iterable[int] = range(2, 13),
    cbs_expansion_cap: int = 400,
    objective: Objective = "sol",
    cbs_star_max_expansions: int = 5000,
) -> dict[str, object]:
    """Run all 6 unsolvable MAPF classes across `k_values`, comparing CBS* vs Standard CBS."""
    instances = UnsolvableInstanceGenerator.generate_suite(k_values=k_values)
    rows: list[dict[str, object]] = []
    cbs_star_certified = 0
    cbs_hit_cap = 0
    max_meta_observed = 0

    for inst in instances:
        res_star = CBSStarSolver(
            objective=objective, max_expansions=cbs_star_max_expansions
        ).solve(inst)
        res_cbs = StandardCBSSolver(
            objective=objective, use_bypass=False, max_expansions=cbs_expansion_cap
        ).solve(inst)

        if res_star.status == "NO_SOLUTION":
            cbs_star_certified += 1
        if res_cbs.status == "NODE_LIMIT":
            cbs_hit_cap += 1
        if res_star.stats.max_meta_agent_size > max_meta_observed:
            max_meta_observed = res_star.stats.max_meta_agent_size

        rows.append(
            {
                "name": inst.name,
                "class": inst.metadata.get("deadlock_class"),
                "k": inst.metadata.get("num_distractors"),
                "agents": inst.num_agents,
                "cbs_star_status": res_star.status,
                "cbs_star_expansions": res_star.stats.high_level_expansions,
                "cbs_star_merges": res_star.stats.merges_performed,
                "cbs_star_max_meta": res_star.stats.max_meta_agent_size,
                "cbs_star_ms": round(res_star.stats.elapsed_ms, 2),
                "standard_cbs_status": res_cbs.status,
                "standard_cbs_expansions": res_cbs.stats.high_level_expansions,
            }
        )

    return {
        "total_instances": len(instances),
        "cbs_star_certified": cbs_star_certified,
        "standard_cbs_hit_cap": cbs_hit_cap,
        "cbs_expansion_cap": cbs_expansion_cap,
        "cbs_star_max_expansions": cbs_star_max_expansions,
        "max_meta_agent_size": max_meta_observed,
        "rows": rows,
    }


def run_solvable_benchmark(
    objective: Objective = "sol",
    max_expansions: int = 5000,
) -> dict[str, object]:
    """Run all solvable grid benchmarks comparing CBS*, Standard CBS (no bypass), and PrioritizedPlanner."""
    instances = generate_solvable_benchmarks()
    rows: list[dict[str, object]] = []
    cbs_star_solved = 0
    cbs_solved = 0
    prioritized_solved = 0
    exact_cost_matches = 0
    total_star_exp = 0
    total_cbs_exp = 0
    total_bypasses = 0

    for inst in instances:
        res_star = CBSStarSolver(
            objective=objective, use_bypass=True, max_expansions=max_expansions
        ).solve(inst)
        res_cbs = StandardCBSSolver(
            objective=objective, use_bypass=False, max_expansions=max_expansions
        ).solve(inst)
        res_prio = PrioritizedPlanner(objective=objective).solve(inst)

        star_ok = False
        if res_star.status == "SOLVED" and res_star.paths is not None:
            star_ok, msg = verify_solution(inst, res_star.paths, objective=objective, expected_cost=res_star.cost)
            if not star_ok:
                raise AssertionError(f"CBS* verification failed on {inst.name}: {msg}")
            cbs_star_solved += 1

        if res_cbs.status == "SOLVED" and res_cbs.paths is not None:
            cbs_ok, msg = verify_solution(inst, res_cbs.paths, objective=objective, expected_cost=res_cbs.cost)
            if not cbs_ok:
                raise AssertionError(f"Standard CBS verification failed on {inst.name}: {msg}")
            cbs_solved += 1
            if res_star.cost == res_cbs.cost:
                exact_cost_matches += 1

        if res_prio.status == "SOLVED" and res_prio.paths is not None:
            prio_ok, msg = verify_solution(inst, res_prio.paths, objective=objective, expected_cost=res_prio.cost)
            if not prio_ok:
                raise AssertionError(f"Prioritized planner verification failed on {inst.name}: {msg}")
            prioritized_solved += 1

        total_star_exp += res_star.stats.high_level_expansions
        total_cbs_exp += res_cbs.stats.high_level_expansions
        total_bypasses += res_star.stats.bypasses_accepted

        rows.append(
            {
                "name": inst.name,
                "category": inst.metadata.get("category"),
                "agents": inst.num_agents,
                "cbs_star_status": res_star.status,
                "cbs_star_cost": res_star.cost,
                "cbs_star_expansions": res_star.stats.high_level_expansions,
                "cbs_star_bypasses": res_star.stats.bypasses_accepted,
                "cbs_star_merges": res_star.stats.merges_performed,
                "standard_cbs_status": res_cbs.status,
                "standard_cbs_cost": res_cbs.cost,
                "standard_cbs_expansions": res_cbs.stats.high_level_expansions,
                "prioritized_status": res_prio.status,
                "prioritized_cost": res_prio.cost,
            }
        )

    return {
        "objective": objective,
        "total_instances": len(instances),
        "cbs_star_solved": cbs_star_solved,
        "standard_cbs_solved": cbs_solved,
        "prioritized_solved": prioritized_solved,
        "exact_cost_matches": exact_cost_matches,
        "total_cbs_star_expansions": total_star_exp,
        "total_standard_cbs_expansions": total_cbs_exp,
        "total_bypasses_accepted": total_bypasses,
        "rows": rows,
    }
