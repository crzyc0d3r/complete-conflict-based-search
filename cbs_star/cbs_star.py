"""Complete Conflict-Based Search (CBS*), Standard CBS baseline, and Prioritized Planner.

Implements:
- Algorithm 1 (CBS*): High-level best-first constraint tree with FirstConflict,
  zero-cost helpful-bypass replanning (ReplanAndBypass), branch-local split
  history H, Algorithm 2 structural joint-loop detection (DetectJointLoop),
  and Merge-and-Restart with unconstrained meta-agent infeasibility certification.
- StandardCBSSolver: Classical CBS baseline without joint-loop merging.
- PrioritizedPlanner: Decoupled prioritized local reference planner.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence

from .low_level import LowLevelLimitExceeded, LowLevelResult, TwoPhaseJointAStar
from .mapf_types import (
    Conflict,
    ConflictSignature,
    Constraint,
    Coord,
    MAPFInstance,
    Objective,
    _is_strict_int,
    count_conflicts,
    evaluate_meta_cost,
    evaluate_solution_cost,
    first_conflict,
    loc_meta,
    trim_path,
    validate_objective,
)

SolveStatus = Literal["SOLVED", "NO_SOLUTION", "NODE_LIMIT", "TIME_LIMIT"]
MetaPartition = tuple[tuple[int, ...], ...]


@dataclass
class SolverStats:
    """Deterministic search metrics collected during a MAPF solve run."""

    high_level_expansions: int = 0
    high_level_generated: int = 0
    bypasses_accepted: int = 0
    repeated_signature_checks: int = 0
    loops_detected: int = 0
    merges_performed: int = 0
    max_meta_agent_size: int = 1
    low_level_calls: int = 0
    low_level_phase1_expansions: int = 0
    low_level_phase2_expansions: int = 0
    result_cache_hits: int = 0
    suffix_cache_hits: int = 0
    elapsed_ms: float = 0.0


@dataclass(frozen=True)
class SolveResult:
    """Outcome returned by CBS*, Standard CBS, or PrioritizedPlanner."""

    status: SolveStatus
    paths: dict[int, tuple[Coord, ...]] | None
    cost: int | None
    objective: Objective
    meta_partition: MetaPartition
    deadlock_core: tuple[int, ...] | None
    stats: SolverStats
    reason: str = ""


@dataclass
class CTNode:
    """Constraint Tree (CT) node carrying branch-local constraints, paths, partition, and split history."""

    cost: int
    is_bypass: bool
    conflict_count: int
    node_id: int
    constraints: frozenset[Constraint]
    paths: dict[int, tuple[Coord, ...]]
    meta_partition: MetaPartition
    split_history: dict[ConflictSignature, int] = field(default_factory=dict)
    secondary_cost: int = 0

    def heap_key(self) -> tuple[int, int, int, int, int]:
        """Priority key ordering bypass nodes strictly ahead of equal-cost non-bypass OPEN nodes.

        For makespan optimization, `secondary_cost` breaks equal-makespan plateaus by SOL cost
        while keeping primary makespan optimality and bypass priority strictly preserved.
        """
        return (
            self.cost,
            0 if self.is_bypass else 1,
            self.secondary_cost,
            self.conflict_count,
            self.node_id,
        )


def find_meta_agent(meta_partition: MetaPartition, agent_id: int) -> tuple[int, ...]:
    """Return the meta-agent tuple containing `agent_id`."""
    for meta in meta_partition:
        if agent_id in meta:
            return meta
    raise KeyError(f"Agent {agent_id} not found in meta-agent partition {meta_partition}.")


def detect_joint_loop(
    paths: Mapping[int, Sequence[Coord]],
    meta_partition: MetaPartition,
    split_history: Mapping[ConflictSignature, int],
    conflict: Conflict,
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Algorithm 2 (DetectJointLoop): structural joint-loop detection for CBS*.

    Triggers when:
    1. tau = H(sig(chi)) < t (where H defaults to +inf for unseen signatures), AND
    2. Combined configuration Q_s = (loc(m_i, s), loc(m_j, s)) repeats within
       s in [tau, t_max], where:
       - t_max = t - 1 for vertex conflicts,
       - t_max = t     for edge-swap conflicts,
       and loc(m, s) clamps each agent to its goal for s >= len(path) - 1.

    Returns the canonical pair (m_a, m_b) with m_a < m_b to merge, or None.
    """
    sig = conflict.signature()
    tau = split_history.get(sig)
    t = conflict.time
    if tau is None or not (tau < t):
        return None

    m_i = find_meta_agent(meta_partition, conflict.agent_i)
    m_j = find_meta_agent(meta_partition, conflict.agent_j)
    if m_i == m_j:
        return None

    # Exact scan horizon: vertex conflicts stop at t - 1; edge-swap conflicts include t.
    t_max = t - 1 if conflict.kind == "vertex" else t
    if t_max < tau:
        return None

    seen: set[tuple[tuple[Coord, ...], tuple[Coord, ...]]] = set()
    for s in range(tau, t_max + 1):
        q_s = (loc_meta(paths, m_i, s), loc_meta(paths, m_j, s))
        if q_s in seen:
            return (m_i, m_j) if m_i < m_j else (m_j, m_i)
        seen.add(q_s)

    return None


def _validate_limits(
    max_expansions: int | None,
    time_limit_sec: float | None,
    max_low_level_expansions: int | None,
) -> None:
    if max_expansions is not None:
        if not _is_strict_int(max_expansions) or max_expansions < 1:
            raise ValueError(f"max_expansions must be an int >= 1, got {max_expansions!r}.")
    if time_limit_sec is not None:
        if (
            isinstance(time_limit_sec, bool)
            or not isinstance(time_limit_sec, (int, float))
            or not math.isfinite(time_limit_sec)
            or time_limit_sec <= 0
        ):
            raise ValueError(
                f"time_limit_sec must be a finite positive number, got {time_limit_sec!r}."
            )
    if max_low_level_expansions is not None:
        if not _is_strict_int(max_low_level_expansions) or max_low_level_expansions < 1:
            raise ValueError(
                f"max_low_level_expansions must be an int >= 1, got {max_low_level_expansions!r}."
            )


def _secondary_tie_cost(
    instance: MAPFInstance,
    paths: Mapping[int, Sequence[Coord]],
    objective: Objective,
) -> int:
    """Secondary SOL tie-breaking cost used to break equal-makespan plateaus."""
    return evaluate_solution_cost(instance, paths, "sol") if objective == "makespan" else 0


def _low_level_limit_result(
    objective: Objective,
    meta_partition: MetaPartition,
    stats: SolverStats,
    low_level: TwoPhaseJointAStar,
    start_time: float,
    max_low_level_expansions: int | None,
    exc: LowLevelLimitExceeded,
) -> SolveResult:
    _sync_low_level_stats(stats, low_level, start_time)
    return SolveResult(
        status="NODE_LIMIT",
        paths=None,
        cost=None,
        objective=objective,
        meta_partition=meta_partition,
        deadlock_core=None,
        stats=stats,
        reason=f"Low-level expansion limit exceeded ({max_low_level_expansions}): {exc}",
    )


def _sync_low_level_stats(stats: SolverStats, low_level: TwoPhaseJointAStar, start_time: float) -> None:
    stats.low_level_calls = low_level.stats.calls
    stats.low_level_phase1_expansions = low_level.stats.phase1_expansions
    stats.low_level_phase2_expansions = low_level.stats.phase2_expansions
    stats.result_cache_hits = low_level.stats.result_cache_hits
    stats.suffix_cache_hits = low_level.stats.suffix_cache_hits
    stats.elapsed_ms = (time.perf_counter() - start_time) * 1000.0


def _replan_and_bypass(
    instance: MAPFInstance,
    low_level: TwoPhaseJointAStar,
    node: CTNode,
    m_i: tuple[int, ...],
    m_j: tuple[int, ...],
    c_i: Constraint,
    c_j: Constraint,
    objective: Objective,
    next_node_id: int,
    max_low_level_expansions: int | None,
) -> tuple[CTNode | None, tuple[LowLevelResult | None, LowLevelResult | None], int]:
    """Attempt zero-cost helpful-bypass replanning under N.C union {c}.

    Never mutates `node.split_history`, `node.constraints`, or `node.meta_partition`.
    Returns `(bypass_node, (res_i, res_j), updated_next_node_id)` so ordinary splits
    can directly reuse any computed low-level results without duplicate calls.
    """
    results: list[LowLevelResult | None] = [None, None]
    best_bypass: CTNode | None = None
    branches = ((0, m_i, c_i), (1, m_j, c_j))

    for idx, meta, constraint in branches:
        old_meta_cost = evaluate_meta_cost(node.paths, meta, instance.goals, objective)
        res = low_level.search(
            meta_agent=meta,
            constraints=node.constraints | {constraint},
            objective=objective,
            max_expansions=max_low_level_expansions,
        )
        results[idx] = res
        if res is None or res.cost != old_meta_cost:
            continue

        cand_paths = dict(node.paths)
        cand_paths.update(res.paths)
        cand_conflicts = count_conflicts(cand_paths, instance.num_agents)
        if cand_conflicts < node.conflict_count:
            cand_cost = evaluate_solution_cost(instance, cand_paths, objective)
            if cand_cost == node.cost:
                if best_bypass is None or cand_conflicts < best_bypass.conflict_count:
                    best_bypass = CTNode(
                        cost=cand_cost,
                        is_bypass=True,
                        conflict_count=cand_conflicts,
                        node_id=next_node_id,
                        constraints=node.constraints,
                        paths=cand_paths,
                        meta_partition=node.meta_partition,
                        split_history=dict(node.split_history),
                        secondary_cost=_secondary_tie_cost(instance, cand_paths, objective),
                    )
                    if cand_conflicts == 0:
                        return (best_bypass, (results[0], results[1]), next_node_id + 1)

    if best_bypass is not None:
        return (best_bypass, (results[0], results[1]), next_node_id + 1)
    return (None, (results[0], results[1]), next_node_id)


class CBSStarSolver:
    """Complete and optimal Conflict-Based Search (CBS*) solver."""

    def __init__(
        self,
        objective: Objective = "sol",
        use_bypass: bool = True,
        max_expansions: int | None = None,
        time_limit_sec: float | None = None,
        max_low_level_expansions: int | None = None,
    ) -> None:
        self.objective: Objective = validate_objective(objective)
        self.use_bypass: bool = bool(use_bypass)
        _validate_limits(max_expansions, time_limit_sec, max_low_level_expansions)
        self.max_expansions = max_expansions
        self.time_limit_sec = time_limit_sec
        self.max_low_level_expansions = max_low_level_expansions

    def solve(self, instance: MAPFInstance) -> SolveResult:
        """Solve `instance` with CBS*, certifying NO_SOLUTION on unsolvable instances."""
        start_time = time.perf_counter()
        stats = SolverStats(max_meta_agent_size=1 if instance.num_agents > 0 else 0)
        initial_partition: MetaPartition = tuple((i,) for i in range(instance.num_agents))

        if instance.num_agents == 0:
            stats.elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return SolveResult(
                status="SOLVED",
                paths={},
                cost=0,
                objective=self.objective,
                meta_partition=(),
                deadlock_core=None,
                stats=stats,
                reason="Trivial 0-agent instance.",
            )

        low_level = TwoPhaseJointAStar(instance)
        # Cache of unconstrained optimal paths per meta-agent for exact fresh-root restarts.
        unconstrained_paths: dict[tuple[int, ...], dict[int, tuple[Coord, ...]]] = {}

        root_paths: dict[int, tuple[Coord, ...]] = {}
        for meta in initial_partition:
            try:
                res = low_level.search(
                    meta_agent=meta,
                    constraints=(),
                    objective=self.objective,
                    max_expansions=self.max_low_level_expansions,
                )
            except LowLevelLimitExceeded as exc:
                return _low_level_limit_result(
                    objective=self.objective,
                    meta_partition=initial_partition,
                    stats=stats,
                    low_level=low_level,
                    start_time=start_time,
                    max_low_level_expansions=self.max_low_level_expansions,
                    exc=exc,
                )
            if res is None:
                _sync_low_level_stats(stats, low_level, start_time)
                return SolveResult(
                    status="NO_SOLUTION",
                    paths=None,
                    cost=None,
                    objective=self.objective,
                    meta_partition=initial_partition,
                    deadlock_core=meta,
                    stats=stats,
                    reason=f"Root unconstrained search infeasible for agent(s) {meta}.",
                )
            unconstrained_paths[meta] = dict(res.paths)
            root_paths.update(res.paths)

        node_id_counter = 0
        root_node = CTNode(
            cost=evaluate_solution_cost(instance, root_paths, self.objective),
            is_bypass=False,
            conflict_count=count_conflicts(root_paths, instance.num_agents),
            node_id=node_id_counter,
            constraints=frozenset(),
            paths=root_paths,
            meta_partition=initial_partition,
            split_history={},
            secondary_cost=_secondary_tie_cost(instance, root_paths, self.objective),
        )
        node_id_counter += 1
        stats.high_level_generated += 1

        open_heap: list[tuple[tuple[int, int, int, int, int], CTNode]] = []
        heapq.heappush(open_heap, (root_node.heap_key(), root_node))
        current_partition = initial_partition

        while open_heap:
            if self.time_limit_sec is not None and (time.perf_counter() - start_time) >= self.time_limit_sec:
                _sync_low_level_stats(stats, low_level, start_time)
                return SolveResult(
                    status="TIME_LIMIT",
                    paths=None,
                    cost=None,
                    objective=self.objective,
                    meta_partition=open_heap[0][1].meta_partition,
                    deadlock_core=None,
                    stats=stats,
                    reason=f"Exceeded time limit of {self.time_limit_sec:.3f}s.",
                )

            if self.max_expansions is not None and stats.high_level_expansions >= self.max_expansions:
                _sync_low_level_stats(stats, low_level, start_time)
                return SolveResult(
                    status="NODE_LIMIT",
                    paths=None,
                    cost=None,
                    objective=self.objective,
                    meta_partition=open_heap[0][1].meta_partition,
                    deadlock_core=None,
                    stats=stats,
                    reason=f"Exceeded high-level expansion limit ({self.max_expansions}).",
                )

            _, node = heapq.heappop(open_heap)
            stats.high_level_expansions += 1

            conflict = first_conflict(node.paths, instance.num_agents)
            if conflict is None:
                _sync_low_level_stats(stats, low_level, start_time)
                return SolveResult(
                    status="SOLVED",
                    paths=dict(node.paths),
                    cost=node.cost,
                    objective=self.objective,
                    meta_partition=node.meta_partition,
                    deadlock_core=None,
                    stats=stats,
                    reason="Optimal conflict-free solution found.",
                )

            m_i = find_meta_agent(node.meta_partition, conflict.agent_i)
            m_j = find_meta_agent(node.meta_partition, conflict.agent_j)
            assert m_i != m_j, f"Internal meta-agent conflict within {m_i}: {conflict}"
            c_i, c_j = conflict.split_constraints()

            # 1. Helpful-bypass replanning (preserves H, C, M unchanged if accepted).
            res_i: LowLevelResult | None = None
            res_j: LowLevelResult | None = None
            computed_both = False

            if self.use_bypass:
                try:
                    bypass_node, (res_i, res_j), node_id_counter = _replan_and_bypass(
                        instance=instance,
                        low_level=low_level,
                        node=node,
                        m_i=m_i,
                        m_j=m_j,
                        c_i=c_i,
                        c_j=c_j,
                        objective=self.objective,
                        next_node_id=node_id_counter,
                        max_low_level_expansions=self.max_low_level_expansions,
                    )
                except LowLevelLimitExceeded as exc:
                    return _low_level_limit_result(
                        objective=self.objective,
                        meta_partition=node.meta_partition,
                        stats=stats,
                        low_level=low_level,
                        start_time=start_time,
                        max_low_level_expansions=self.max_low_level_expansions,
                        exc=exc,
                    )
                if bypass_node is not None:
                    stats.bypasses_accepted += 1
                    stats.high_level_generated += 1
                    heapq.heappush(open_heap, (bypass_node.heap_key(), bypass_node))
                    continue
                computed_both = True

            # 2. Structural joint-loop detection (Algorithm 2) & Merge-and-Restart.
            sig = conflict.signature()
            tau = node.split_history.get(sig)
            if tau is not None and tau < conflict.time:
                stats.repeated_signature_checks += 1
                loop_pair = detect_joint_loop(
                    paths=node.paths,
                    meta_partition=node.meta_partition,
                    split_history=node.split_history,
                    conflict=conflict,
                )
                if loop_pair is not None:
                    stats.loops_detected += 1
                    m_a, m_b = loop_pair
                    m_merged = tuple(sorted(m_a + m_b))
                    new_partition: MetaPartition = tuple(
                        sorted(
                            [m for m in node.meta_partition if m != m_a and m != m_b] + [m_merged]
                        )
                    )
                    stats.merges_performed += 1
                    if len(m_merged) > stats.max_meta_agent_size:
                        stats.max_meta_agent_size = len(m_merged)

                    # Clear OPEN completely and solve unconstrained LowLevelSearch(m_merged, empty).
                    open_heap.clear()
                    try:
                        merged_res = low_level.search(
                            meta_agent=m_merged,
                            constraints=(),
                            objective=self.objective,
                            max_expansions=self.max_low_level_expansions,
                        )
                    except LowLevelLimitExceeded as exc:
                        return _low_level_limit_result(
                            objective=self.objective,
                            meta_partition=new_partition,
                            stats=stats,
                            low_level=low_level,
                            start_time=start_time,
                            max_low_level_expansions=self.max_low_level_expansions,
                            exc=exc,
                        )
                    if merged_res is None:
                        _sync_low_level_stats(stats, low_level, start_time)
                        return SolveResult(
                            status="NO_SOLUTION",
                            paths=None,
                            cost=None,
                            objective=self.objective,
                            meta_partition=new_partition,
                            deadlock_core=m_merged,
                            stats=stats,
                            reason=(
                                f"Certified unsolvable after merging meta-agents {m_a} and {m_b} "
                                f"into deadlock core {m_merged}."
                            ),
                        )

                    # Restart from a fresh root reusing unaffected unconstrained meta-agent paths.
                    current_partition = new_partition
                    unconstrained_paths[m_merged] = dict(merged_res.paths)
                    fresh_paths: dict[int, tuple[Coord, ...]] = {}
                    for meta in new_partition:
                        fresh_paths.update(unconstrained_paths[meta])

                    fresh_root = CTNode(
                        cost=evaluate_solution_cost(instance, fresh_paths, self.objective),
                        is_bypass=False,
                        conflict_count=count_conflicts(fresh_paths, instance.num_agents),
                        node_id=node_id_counter,
                        constraints=frozenset(),
                        paths=fresh_paths,
                        meta_partition=new_partition,
                        split_history={},
                        secondary_cost=_secondary_tie_cost(instance, fresh_paths, self.objective),
                    )
                    node_id_counter += 1
                    stats.high_level_generated += 1
                    heapq.heappush(open_heap, (fresh_root.heap_key(), fresh_root))
                    continue

            # 3. Ordinary split: update branch-local minimum split time H(sig(chi)) <- min(H, t).
            child_history = dict(node.split_history)
            prev_tau = child_history.get(sig)
            child_history[sig] = conflict.time if prev_tau is None else min(prev_tau, conflict.time)

            if not computed_both:
                try:
                    res_i = low_level.search(
                        meta_agent=m_i,
                        constraints=node.constraints | {c_i},
                        objective=self.objective,
                        max_expansions=self.max_low_level_expansions,
                    )
                    res_j = low_level.search(
                        meta_agent=m_j,
                        constraints=node.constraints | {c_j},
                        objective=self.objective,
                        max_expansions=self.max_low_level_expansions,
                    )
                except LowLevelLimitExceeded as exc:
                    return _low_level_limit_result(
                        objective=self.objective,
                        meta_partition=node.meta_partition,
                        stats=stats,
                        low_level=low_level,
                        start_time=start_time,
                        max_low_level_expansions=self.max_low_level_expansions,
                        exc=exc,
                    )

            for constraint, res in ((c_i, res_i), (c_j, res_j)):
                if res is None:
                    continue
                child_paths = dict(node.paths)
                child_paths.update(res.paths)
                child_node = CTNode(
                    cost=evaluate_solution_cost(instance, child_paths, self.objective),
                    is_bypass=False,
                    conflict_count=count_conflicts(child_paths, instance.num_agents),
                    node_id=node_id_counter,
                    constraints=node.constraints | {constraint},
                    paths=child_paths,
                    meta_partition=node.meta_partition,
                    split_history=dict(child_history),
                    secondary_cost=_secondary_tie_cost(instance, child_paths, self.objective),
                )
                node_id_counter += 1
                stats.high_level_generated += 1
                heapq.heappush(open_heap, (child_node.heap_key(), child_node))

        _sync_low_level_stats(stats, low_level, start_time)
        return SolveResult(
            status="NO_SOLUTION",
            paths=None,
            cost=None,
            objective=self.objective,
            meta_partition=current_partition,
            deadlock_core=None,
            stats=stats,
            reason="Constraint tree exhausted without finding a valid solution.",
        )


class StandardCBSSolver:
    """Standard Conflict-Based Search (CBS) baseline without joint-loop merging."""

    def __init__(
        self,
        objective: Objective = "sol",
        use_bypass: bool = False,
        max_expansions: int | None = 2000,
        time_limit_sec: float | None = None,
        max_low_level_expansions: int | None = None,
    ) -> None:
        self.objective: Objective = validate_objective(objective)
        self.use_bypass: bool = bool(use_bypass)
        _validate_limits(max_expansions, time_limit_sec, max_low_level_expansions)
        self.max_expansions = max_expansions
        self.time_limit_sec = time_limit_sec
        self.max_low_level_expansions = max_low_level_expansions

    def solve(self, instance: MAPFInstance) -> SolveResult:
        """Solve `instance` with standard CBS (no meta-agent merging)."""
        start_time = time.perf_counter()
        stats = SolverStats(max_meta_agent_size=1 if instance.num_agents > 0 else 0)
        partition: MetaPartition = tuple((i,) for i in range(instance.num_agents))

        if instance.num_agents == 0:
            stats.elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return SolveResult(
                status="SOLVED",
                paths={},
                cost=0,
                objective=self.objective,
                meta_partition=(),
                deadlock_core=None,
                stats=stats,
                reason="Trivial 0-agent instance.",
            )

        low_level = TwoPhaseJointAStar(instance)
        root_paths: dict[int, tuple[Coord, ...]] = {}
        for meta in partition:
            try:
                res = low_level.search(
                    meta_agent=meta,
                    constraints=(),
                    objective=self.objective,
                    max_expansions=self.max_low_level_expansions,
                )
            except LowLevelLimitExceeded as exc:
                return _low_level_limit_result(
                    objective=self.objective,
                    meta_partition=partition,
                    stats=stats,
                    low_level=low_level,
                    start_time=start_time,
                    max_low_level_expansions=self.max_low_level_expansions,
                    exc=exc,
                )
            if res is None:
                _sync_low_level_stats(stats, low_level, start_time)
                return SolveResult(
                    status="NO_SOLUTION",
                    paths=None,
                    cost=None,
                    objective=self.objective,
                    meta_partition=partition,
                    deadlock_core=meta,
                    stats=stats,
                    reason=f"Root search infeasible for agent(s) {meta}.",
                )
            root_paths.update(res.paths)

        node_id_counter = 0
        root_node = CTNode(
            cost=evaluate_solution_cost(instance, root_paths, self.objective),
            is_bypass=False,
            conflict_count=count_conflicts(root_paths, instance.num_agents),
            node_id=node_id_counter,
            constraints=frozenset(),
            paths=root_paths,
            meta_partition=partition,
            split_history={},
            secondary_cost=_secondary_tie_cost(instance, root_paths, self.objective),
        )
        node_id_counter += 1
        stats.high_level_generated += 1

        open_heap: list[tuple[tuple[int, int, int, int, int], CTNode]] = []
        heapq.heappush(open_heap, (root_node.heap_key(), root_node))

        while open_heap:
            if self.time_limit_sec is not None and (time.perf_counter() - start_time) >= self.time_limit_sec:
                _sync_low_level_stats(stats, low_level, start_time)
                return SolveResult(
                    status="TIME_LIMIT",
                    paths=None,
                    cost=None,
                    objective=self.objective,
                    meta_partition=partition,
                    deadlock_core=None,
                    stats=stats,
                    reason=f"Standard CBS exceeded time limit of {self.time_limit_sec:.3f}s.",
                )

            if self.max_expansions is not None and stats.high_level_expansions >= self.max_expansions:
                _sync_low_level_stats(stats, low_level, start_time)
                return SolveResult(
                    status="NODE_LIMIT",
                    paths=None,
                    cost=None,
                    objective=self.objective,
                    meta_partition=partition,
                    deadlock_core=None,
                    stats=stats,
                    reason=f"Standard CBS exceeded node expansion cap ({self.max_expansions}).",
                )

            _, node = heapq.heappop(open_heap)
            stats.high_level_expansions += 1

            conflict = first_conflict(node.paths, instance.num_agents)
            if conflict is None:
                _sync_low_level_stats(stats, low_level, start_time)
                return SolveResult(
                    status="SOLVED",
                    paths=dict(node.paths),
                    cost=node.cost,
                    objective=self.objective,
                    meta_partition=partition,
                    deadlock_core=None,
                    stats=stats,
                    reason="Optimal conflict-free solution found.",
                )

            m_i = (conflict.agent_i,)
            m_j = (conflict.agent_j,)
            c_i, c_j = conflict.split_constraints()

            res_i: LowLevelResult | None = None
            res_j: LowLevelResult | None = None
            computed_both = False

            if self.use_bypass:
                try:
                    bypass_node, (res_i, res_j), node_id_counter = _replan_and_bypass(
                        instance=instance,
                        low_level=low_level,
                        node=node,
                        m_i=m_i,
                        m_j=m_j,
                        c_i=c_i,
                        c_j=c_j,
                        objective=self.objective,
                        next_node_id=node_id_counter,
                        max_low_level_expansions=self.max_low_level_expansions,
                    )
                except LowLevelLimitExceeded as exc:
                    return _low_level_limit_result(
                        objective=self.objective,
                        meta_partition=partition,
                        stats=stats,
                        low_level=low_level,
                        start_time=start_time,
                        max_low_level_expansions=self.max_low_level_expansions,
                        exc=exc,
                    )
                if bypass_node is not None:
                    stats.bypasses_accepted += 1
                    stats.high_level_generated += 1
                    heapq.heappush(open_heap, (bypass_node.heap_key(), bypass_node))
                    continue
                computed_both = True

            if not computed_both:
                try:
                    res_i = low_level.search(
                        meta_agent=m_i,
                        constraints=node.constraints | {c_i},
                        objective=self.objective,
                        max_expansions=self.max_low_level_expansions,
                    )
                    res_j = low_level.search(
                        meta_agent=m_j,
                        constraints=node.constraints | {c_j},
                        objective=self.objective,
                        max_expansions=self.max_low_level_expansions,
                    )
                except LowLevelLimitExceeded as exc:
                    return _low_level_limit_result(
                        objective=self.objective,
                        meta_partition=partition,
                        stats=stats,
                        low_level=low_level,
                        start_time=start_time,
                        max_low_level_expansions=self.max_low_level_expansions,
                        exc=exc,
                    )

            for constraint, res in ((c_i, res_i), (c_j, res_j)):
                if res is None:
                    continue
                child_paths = dict(node.paths)
                child_paths.update(res.paths)
                child_node = CTNode(
                    cost=evaluate_solution_cost(instance, child_paths, self.objective),
                    is_bypass=False,
                    conflict_count=count_conflicts(child_paths, instance.num_agents),
                    node_id=node_id_counter,
                    constraints=node.constraints | {constraint},
                    paths=child_paths,
                    meta_partition=partition,
                    split_history={},
                    secondary_cost=_secondary_tie_cost(instance, child_paths, self.objective),
                )
                node_id_counter += 1
                stats.high_level_generated += 1
                heapq.heappush(open_heap, (child_node.heap_key(), child_node))

        _sync_low_level_stats(stats, low_level, start_time)
        return SolveResult(
            status="NO_SOLUTION",
            paths=None,
            cost=None,
            objective=self.objective,
            meta_partition=partition,
            deadlock_core=None,
            stats=stats,
            reason="Standard CBS exhausted its constraint tree.",
        )


class PrioritizedPlanner:
    """Decoupled prioritized local reference planner (fast, incomplete baseline)."""

    def __init__(
        self,
        objective: Objective = "sol",
        priority_order: Sequence[int] | None = None,
        max_horizon_slack: int | None = None,
    ) -> None:
        self.objective: Objective = validate_objective(objective)
        if priority_order is not None:
            if not isinstance(priority_order, Sequence) or isinstance(priority_order, (str, bytes)):
                raise ValueError(
                    f"priority_order must be a sequence of non-negative integers, got {priority_order!r}."
                )
            raw_order = tuple(priority_order)
            for agent_id in raw_order:
                if not _is_strict_int(agent_id) or agent_id < 0:
                    raise ValueError(
                        f"priority_order must contain non-negative strict ints, got {agent_id!r}."
                    )
            if len(set(raw_order)) != len(raw_order):
                raise ValueError(
                    f"priority_order cannot contain duplicate agent IDs, got {raw_order}."
                )
            self.priority_order: tuple[int, ...] | None = raw_order
        else:
            self.priority_order = None
        if max_horizon_slack is not None and (
            not _is_strict_int(max_horizon_slack) or max_horizon_slack < 0
        ):
            raise ValueError(f"max_horizon_slack must be an int >= 0, got {max_horizon_slack!r}.")
        self.max_horizon_slack = max_horizon_slack

    def solve(self, instance: MAPFInstance) -> SolveResult:
        """Plan agents sequentially against a space-time reservation table."""
        start_time = time.perf_counter()
        n = instance.num_agents
        partition: MetaPartition = tuple((i,) for i in range(n))
        stats = SolverStats(max_meta_agent_size=1 if n > 0 else 0)

        if n == 0:
            stats.elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return SolveResult(
                status="SOLVED",
                paths={},
                cost=0,
                objective=self.objective,
                meta_partition=(),
                deadlock_core=None,
                stats=stats,
                reason="Trivial 0-agent instance.",
            )

        if self.priority_order is not None:
            if (
                len(self.priority_order) != n
                or any(not _is_strict_int(a) for a in self.priority_order)
                or sorted(self.priority_order) != list(range(n))
            ):
                raise ValueError(
                    f"priority_order must be a permutation of 0..{n - 1}, got {self.priority_order}."
                )
            order = self.priority_order
        else:
            order = tuple(range(n))

        reserved_vertices: set[tuple[Coord, int]] = set()
        reserved_edges: set[tuple[Coord, Coord, int]] = set()
        permanent_goals: dict[Coord, int] = {}
        max_visit_time: dict[Coord, int] = {}
        max_reserved_t = 0
        paths: dict[int, tuple[Coord, ...]] = {}

        for agent in order:
            stats.low_level_calls += 1
            slack = (
                self.max_horizon_slack
                if self.max_horizon_slack is not None
                else instance.grid.num_passable + 2
            )
            horizon = max_reserved_t + slack
            path, expansions = self._plan_single_agent(
                instance=instance,
                agent=agent,
                reserved_vertices=reserved_vertices,
                reserved_edges=reserved_edges,
                permanent_goals=permanent_goals,
                max_visit_time=max_visit_time,
                horizon=horizon,
            )
            stats.low_level_phase1_expansions += expansions
            if path is None:
                stats.elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                return SolveResult(
                    status="NO_SOLUTION",
                    paths=None,
                    cost=None,
                    objective=self.objective,
                    meta_partition=partition,
                    deadlock_core=None,
                    stats=stats,
                    reason=(
                        f"Prioritized planner failed to route agent {agent} "
                        f"under fixed priority order {order} (incomplete heuristic)."
                    ),
                )

            paths[agent] = path
            t_arr = len(path) - 1
            if t_arr > max_reserved_t:
                max_reserved_t = t_arr
            for t, cell in enumerate(path):
                reserved_vertices.add((cell, t))
                if t > max_visit_time.get(cell, -1):
                    max_visit_time[cell] = t
                if t > 0 and path[t - 1] != cell:
                    # Reserve reverse traversal so lower-priority agents cannot swap edges.
                    reserved_edges.add((cell, path[t - 1], t))
            permanent_goals[instance.goals[agent]] = t_arr

        cost = evaluate_solution_cost(instance, paths, self.objective)
        stats.elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return SolveResult(
            status="SOLVED",
            paths=paths,
            cost=cost,
            objective=self.objective,
            meta_partition=partition,
            deadlock_core=None,
            stats=stats,
            reason="Decoupled prioritized plan found.",
        )

    def _plan_single_agent(
        self,
        instance: MAPFInstance,
        agent: int,
        reserved_vertices: set[tuple[Coord, int]],
        reserved_edges: set[tuple[Coord, Coord, int]],
        permanent_goals: dict[Coord, int],
        max_visit_time: dict[Coord, int],
        horizon: int,
    ) -> tuple[tuple[Coord, ...] | None, int]:
        start = instance.starts[agent]
        goal = instance.goals[agent]
        dist_table = instance.dist_to_goal[agent]
        h0 = dist_table.get(start)
        if h0 is None:
            return (None, 0)
        if (start, 0) in reserved_vertices or permanent_goals.get(start, 10**18) <= 0:
            return (None, 0)

        safe_goal_t = max_visit_time.get(goal, -1)
        states: list[tuple[Coord, int, int, int]] = [(start, 0, 0, -1)]
        heap: list[tuple[int, int, int, int, int]] = [(h0, h0, 0, 0, 0)]
        best_g: dict[tuple[Coord, int], int] = {(start, 0): 0}
        seq = 0
        expansions = 0

        while heap:
            f, h, t, _, sid = heapq.heappop(heap)
            u, _, g, _ = states[sid]
            if g > best_g.get((u, t), 10**18):
                continue

            if u == goal and t > safe_goal_t:
                rev: list[Coord] = []
                cur = sid
                while cur != -1:
                    rev.append(states[cur][0])
                    cur = states[cur][3]
                rev.reverse()
                return (trim_path(rev, goal), expansions)

            if t >= horizon:
                continue

            expansions += 1
            t_next = t + 1
            for v in instance.grid.neighbors_and_self(u):
                if (v, t_next) in reserved_vertices:
                    continue
                if permanent_goals.get(v, 10**18) <= t_next:
                    continue
                if u != v and (u, v, t_next) in reserved_edges:
                    continue
                h_next = dist_table.get(v)
                if h_next is None:
                    continue
                if self.objective == "sol":
                    g_next = g + (0 if (u == goal and v == goal) else 1)
                elif self.objective == "makespan":
                    g_next = t_next
                else:
                    g_next = g if (u == goal and v == goal) else t_next

                key = (v, t_next)
                if g_next >= best_g.get(key, 10**18):
                    continue
                best_g[key] = g_next
                new_sid = len(states)
                states.append((v, t_next, g_next, sid))
                seq += 1
                heapq.heappush(heap, (g_next + h_next, h_next, t_next, seq, new_sid))

        return (None, expansions)
