"""Two-phase complete joint low-level A* planner (Algorithm 3) for CBS*.

Phase 1 performs time-expanded A* over (q, t) while t <= H_m (HasFutureConstraint),
enforcing SafeTerminal(m, t, C) before accepting goal states and tracking an
incumbent optimal cost c_best. Once t > H_m, Phase 2 invokes timeless A*
(ShortestPathNoTime) on the finite joint configuration graph with duplicate pruning,
stopping the overall search only when c_best <= min_{n in OPEN} f(n).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Iterable, Iterator, Sequence

from .mapf_types import (
    Constraint,
    Coord,
    MAPFInstance,
    Objective,
    _is_strict_int,
    _validate_coord,
    evaluate_meta_cost,
    sol_step_cost,
    trim_path,
    validate_objective,
)

JointConfig = tuple[Coord, ...]
ConstraintKey = tuple[Constraint, ...]


class LowLevelLimitExceeded(RuntimeError):
    """Raised when low-level A* exhausts an explicit max_expansions budget."""


def _validate_max_expansions(max_expansions: int | None) -> int | None:
    if max_expansions is not None:
        if not _is_strict_int(max_expansions) or max_expansions < 1:
            raise ValueError(f"max_expansions must be an int >= 1, got {max_expansions!r}.")
    return max_expansions


@dataclass
class LowLevelStats:
    """Cumulative low-level search counters across calls on a planner instance."""

    calls: int = 0
    phase1_expansions: int = 0
    phase2_expansions: int = 0
    result_cache_hits: int = 0
    result_cache_misses: int = 0
    suffix_cache_hits: int = 0
    suffix_cache_misses: int = 0


@dataclass(frozen=True)
class LowLevelResult:
    """Result of a joint low-level search for a meta-agent."""

    cost: int
    paths: dict[int, tuple[Coord, ...]]
    phase1_expansions: int
    phase2_expansions: int


def filter_constraints(
    meta_agent: tuple[int, ...],
    constraints: Iterable[Constraint],
) -> ConstraintKey:
    """Return canonical sorted constraints applicable to agents in `meta_agent`."""
    meta_set = set(meta_agent)
    return tuple(sorted({c for c in constraints if c.agent in meta_set}))


def constraint_horizon(
    meta_agent: tuple[int, ...],
    constraints: Iterable[Constraint],
) -> int:
    """Return constraint horizon H_m = max({t : c in C_m}, default=-1)."""
    meta_set = set(meta_agent)
    horizon = -1
    for c in constraints:
        if c.agent in meta_set and c.time > horizon:
            horizon = c.time
    return horizon


def has_future_constraint(
    meta_agent: tuple[int, ...],
    t: int,
    constraints: Iterable[Constraint],
) -> bool:
    """Return HasFutureConstraint(m, t, C) == (t <= H_m)."""
    return t <= constraint_horizon(meta_agent, constraints)


def safe_terminal(
    meta_agent: tuple[int, ...],
    t: int,
    constraints: Iterable[Constraint],
    goals: Sequence[Coord],
) -> bool:
    """Return True iff no vertex constraint <a_i, g_i, tau> in C_m has tau >= t."""
    meta_set = set(meta_agent)
    for c in constraints:
        if (
            c.kind == "vertex"
            and c.agent in meta_set
            and c.vertex == goals[c.agent]
            and c.time >= t
        ):
            return False
    return True


class TwoPhaseJointAStar:
    """Complete and optimal two-phase joint low-level A* planner with SIC heuristic."""

    def __init__(self, instance: MAPFInstance) -> None:
        self.instance: MAPFInstance = instance
        self.grid = instance.grid
        self.stats = LowLevelStats()
        # Caches keyed deterministically by immutable tuples.
        # Suffix cache: (meta_agent, start_q, objective, pending_key) -> (cost, joint_path) | None
        self._suffix_cache: dict[
            tuple[tuple[int, ...], JointConfig, Objective, tuple[int, ...] | None],
            tuple[int, tuple[JointConfig, ...]] | None,
        ] = {}
        # Full result cache: (meta_agent, constraint_key, objective) -> (cost, paths_dict) | None
        self._result_cache: dict[
            tuple[tuple[int, ...], ConstraintKey, Objective],
            tuple[int, dict[int, tuple[Coord, ...]]] | None,
        ] = {}

    def _heuristic(
        self,
        meta_agent: tuple[int, ...],
        q: JointConfig,
        objective: Objective,
    ) -> int | None:
        """Admissible and consistent SIC (for SOL/SOC) or max-distance (for makespan) heuristic."""
        dist_tables = self.instance.dist_to_goal
        if objective == "makespan":
            h_max = 0
            for a, v in zip(meta_agent, q):
                d = dist_tables[a].get(v)
                if d is None:
                    return None
                if d > h_max:
                    h_max = d
            return h_max

        h_sum = 0
        for a, v in zip(meta_agent, q):
            d = dist_tables[a].get(v)
            if d is None:
                return None
            h_sum += d
        return h_sum

    def _iter_joint_successors(
        self,
        meta_agent: tuple[int, ...],
        q: JointConfig,
        v_cons_next: set[tuple[int, Coord]] | None = None,
        e_cons_next: set[tuple[int, Coord, Coord]] | None = None,
    ) -> Iterator[JointConfig]:
        """Yield all valid, internally collision-free joint next configurations deterministically."""
        r = len(meta_agent)
        candidates: list[list[Coord]] = []
        for idx in range(r):
            a = meta_agent[idx]
            u = q[idx]
            moves: list[Coord] = []
            for v in self.grid.neighbors_and_self(u):
                if v_cons_next is not None and (a, v) in v_cons_next:
                    continue
                if e_cons_next is not None and u != v and (a, u, v) in e_cons_next:
                    continue
                moves.append(v)
            if not moves:
                return
            candidates.append(moves)

        if r == 1:
            for v in candidates[0]:
                yield (v,)
            return

        chosen: list[Coord] = [q[0]] * r
        used_next: set[Coord] = set()

        def backtrack(idx: int) -> Iterator[JointConfig]:
            if idx == r:
                yield tuple(chosen)
                return
            u_curr = q[idx]
            for v_next in candidates[idx]:
                if v_next in used_next:
                    continue
                # Check internal edge-swap conflict against all previously assigned agents.
                swap = False
                for prev in range(idx):
                    if q[prev] == v_next and chosen[prev] == u_curr:
                        swap = True
                        break
                if swap:
                    continue
                chosen[idx] = v_next
                used_next.add(v_next)
                yield from backtrack(idx + 1)
                used_next.remove(v_next)

        yield from backtrack(0)

    def _validate_meta_agent(self, meta_agent: Sequence[int]) -> tuple[int, ...]:
        if (
            not isinstance(meta_agent, Sequence)
            or isinstance(meta_agent, (str, bytes))
            or len(meta_agent) == 0
        ):
            raise ValueError(
                f"meta_agent must be a non-empty sequence of distinct agent IDs, got {meta_agent!r}."
            )
        seen: set[int] = set()
        validated: list[int] = []
        n = self.instance.num_agents
        for a in meta_agent:
            if not _is_strict_int(a) or not (0 <= a < n):
                raise ValueError(
                    f"meta_agent contains invalid agent ID {a!r}; expected int in [0, {n})."
                )
            if a in seen:
                raise ValueError(
                    f"meta_agent contains duplicate agent ID {a}; agent IDs must be distinct."
                )
            seen.add(a)
            validated.append(a)
        return tuple(validated)

    def _validate_joint_config(
        self,
        start_q: Sequence[Coord],
        meta_len: int,
    ) -> JointConfig:
        if (
            not isinstance(start_q, Sequence)
            or isinstance(start_q, (str, bytes))
            or len(start_q) != meta_len
        ):
            raise ValueError(
                f"start_q must have length {meta_len} matching meta_agent, got {start_q!r}."
            )
        coords: list[Coord] = []
        for idx, raw in enumerate(start_q):
            cell = _validate_coord(raw, f"start_q[{idx}]")
            if not self.grid.in_bounds(cell) or not self.grid.is_passable(cell):
                raise ValueError(
                    f"start_q[{idx}]={cell} is out of bounds or lies on an obstacle."
                )
            coords.append(cell)
        return tuple(coords)

    def shortest_path_no_time(
        self,
        meta_agent: Sequence[int],
        start_q: Sequence[Coord],
        objective: Objective = "sol",
        start_pending: Sequence[int] | None = None,
        max_expansions: int | None = None,
    ) -> tuple[int, tuple[JointConfig, ...]] | None:
        """Phase 2 timeless A* (ShortestPathNoTime) on the finite joint configuration graph.

        Uses exact SOL step cost Delta_m(q, q') for SOL, step cost 1 for makespan,
        and Pareto-pruned arrival tracking for multi-agent SOC. Raises
        `LowLevelLimitExceeded` when `max_expansions` is exhausted before proving
        optimality or infeasibility; returns `None` only on proven infeasibility.
        """
        obj = validate_objective(objective)
        meta = self._validate_meta_agent(meta_agent)
        cap = _validate_max_expansions(max_expansions)
        start_cfg = self._validate_joint_config(start_q, len(meta))

        if start_pending is not None:
            if (
                not isinstance(start_pending, Sequence)
                or isinstance(start_pending, (str, bytes))
                or len(start_pending) != len(meta)
                or any(not _is_strict_int(p) or p < 0 for p in start_pending)
            ):
                raise ValueError(
                    f"start_pending must be a sequence of {len(meta)} ints >= 0, got {start_pending!r}."
                )
            pending_tuple: tuple[int, ...] | None = tuple(start_pending)
        else:
            pending_tuple = None

        if obj == "soc" and len(meta) > 1:
            pending_key = pending_tuple if pending_tuple is not None else (0,) * len(meta)
        else:
            pending_key = None

        use_cache = cap is None
        cache_key = (meta, start_cfg, obj, pending_key)
        if use_cache and cache_key in self._suffix_cache:
            self.stats.suffix_cache_hits += 1
            return self._suffix_cache[cache_key]

        self.stats.suffix_cache_misses += 1
        meta_goals = tuple(self.instance.goals[a] for a in meta)

        if start_cfg == meta_goals:
            result = (0, (start_cfg,))
            if use_cache:
                self._suffix_cache[cache_key] = result
            return result

        h0 = self._heuristic(meta, start_cfg, obj)
        if h0 is None:
            if use_cache:
                self._suffix_cache[cache_key] = None
            return None

        if obj == "soc" and len(meta) > 1:
            assert pending_key is not None
            return self._shortest_path_no_time_soc(
                meta_agent=meta,
                start_q=start_cfg,
                meta_goals=meta_goals,
                start_pending=pending_key,
                cache_key=cache_key,
                max_expansions=cap,
            )

        # Standard timeless A* for SOL, makespan, and singleton SOC.
        open_heap: list[tuple[int, int, int, JointConfig]] = []
        seq = 0
        heapq.heappush(open_heap, (h0, h0, seq, start_cfg))
        best_g: dict[JointConfig, int] = {start_cfg: 0}
        parent: dict[JointConfig, JointConfig | None] = {start_cfg: None}
        local_expansions = 0

        while open_heap:
            f, h, _, q = heapq.heappop(open_heap)
            g = f - h
            if g > best_g[q]:
                continue

            if q == meta_goals:
                # Reconstruct joint path from start_cfg to meta_goals.
                rev: list[JointConfig] = []
                cur: JointConfig | None = q
                while cur is not None:
                    rev.append(cur)
                    cur = parent[cur]
                rev.reverse()
                res = (g, tuple(rev))
                if use_cache:
                    self._suffix_cache[cache_key] = res
                return res

            if cap is not None and local_expansions >= cap:
                raise LowLevelLimitExceeded(
                    f"Phase-2 timeless A* exceeded max_expansions={cap} for meta-agent {meta}."
                )

            local_expansions += 1
            self.stats.phase2_expansions += 1

            for q_next in self._iter_joint_successors(meta, q):
                if q_next == q:
                    continue
                if obj == "sol":
                    step_c = sol_step_cost(q, q_next, meta_goals)
                else:
                    # Makespan and singleton SOC (terminates on first visit to goal).
                    step_c = 1
                g_next = g + step_c
                if g_next < best_g.get(q_next, 10**18):
                    h_next = self._heuristic(meta, q_next, obj)
                    if h_next is None:
                        continue
                    best_g[q_next] = g_next
                    parent[q_next] = q
                    seq += 1
                    heapq.heappush(open_heap, (g_next + h_next, h_next, seq, q_next))

        if use_cache:
            self._suffix_cache[cache_key] = None
        return None

    def _shortest_path_no_time_soc(
        self,
        meta_agent: tuple[int, ...],
        start_q: JointConfig,
        meta_goals: JointConfig,
        start_pending: tuple[int, ...],
        cache_key: tuple[tuple[int, ...], JointConfig, Objective, tuple[int, ...] | None],
        max_expansions: int | None,
    ) -> tuple[int, tuple[JointConfig, ...]] | None:
        """Exact Pareto-pruned timeless A* for multi-agent SOC."""
        h0 = self._heuristic(meta_agent, start_q, "soc")
        assert h0 is not None
        r = len(meta_agent)
        use_cache = max_expansions is None

        # Nodes indexed by integer state_id: (q, d, g_delta, pending, parent_id)
        nodes: list[tuple[JointConfig, int, int, tuple[int, ...], int]] = [
            (start_q, 0, 0, start_pending, -1)
        ]
        open_heap: list[tuple[int, int, int, int]] = [(h0, h0, 0, 0)]
        # For each q, store non-dominated expanded (d, rel_arr_tuple) signatures.
        expanded_front: dict[JointConfig, list[tuple[int, tuple[int, ...]]]] = {}
        local_expansions = 0
        seq = 0

        def rel_arr(q: JointConfig, d: int, pending: tuple[int, ...]) -> tuple[int, ...]:
            return tuple(
                d - pending[k] if q[k] == meta_goals[k] else d for k in range(r)
            )

        def is_dominated(q: JointConfig, d: int, arr: tuple[int, ...]) -> bool:
            front = expanded_front.get(q)
            if not front:
                return False
            for d_old, arr_old in front:
                if d_old <= d and all(a_old <= a_new for a_old, a_new in zip(arr_old, arr)):
                    return True
            return False

        while open_heap:
            f, h, _, sid = heapq.heappop(open_heap)
            q, d, g_delta, pending, _ = nodes[sid]
            arr = rel_arr(q, d, pending)
            if is_dominated(q, d, arr):
                continue
            expanded_front.setdefault(q, []).append((d, arr))

            if q == meta_goals:
                rev: list[JointConfig] = []
                cur_id = sid
                while cur_id != -1:
                    rev.append(nodes[cur_id][0])
                    cur_id = nodes[cur_id][4]
                rev.reverse()
                res = (g_delta, tuple(rev))
                if use_cache:
                    self._suffix_cache[cache_key] = res
                return res

            if max_expansions is not None and local_expansions >= max_expansions:
                raise LowLevelLimitExceeded(
                    f"Phase-2 timeless SOC A* exceeded max_expansions={max_expansions} for meta-agent {meta_agent}."
                )

            local_expansions += 1
            self.stats.phase2_expansions += 1

            d_next = d + 1
            for q_next in self._iter_joint_successors(meta_agent, q):
                if q_next == q:
                    continue
                step_delta = 0
                next_pending_list: list[int] = [0] * r
                for k in range(r):
                    g_k = meta_goals[k]
                    if q[k] == g_k and q_next[k] == g_k:
                        next_pending_list[k] = pending[k] + 1
                    elif q[k] == g_k and q_next[k] != g_k:
                        step_delta += 1 + pending[k]
                        next_pending_list[k] = 0
                    else:
                        step_delta += 1
                        next_pending_list[k] = 0
                next_pending = tuple(next_pending_list)
                arr_next = rel_arr(q_next, d_next, next_pending)
                if is_dominated(q_next, d_next, arr_next):
                    continue
                h_next = self._heuristic(meta_agent, q_next, "soc")
                if h_next is None:
                    continue
                g_next = g_delta + step_delta
                new_sid = len(nodes)
                nodes.append((q_next, d_next, g_next, next_pending, sid))
                seq += 1
                heapq.heappush(open_heap, (g_next + h_next, h_next, seq, new_sid))

        if use_cache:
            self._suffix_cache[cache_key] = None
        return None

    def search(
        self,
        meta_agent: Sequence[int],
        constraints: Iterable[Constraint] = (),
        objective: Objective = "sol",
        max_expansions: int | None = None,
    ) -> LowLevelResult | None:
        """Run Two-Phase Complete Joint Low-Level A* (Algorithm 3) for `meta_agent`.

        Raises `LowLevelLimitExceeded` whenever `max_expansions` is exceeded before
        proving optimality or infeasibility. Returns `None` only on proven infeasibility.
        """
        obj = validate_objective(objective)
        meta = tuple(sorted(self._validate_meta_agent(meta_agent)))
        cap = _validate_max_expansions(max_expansions)

        c_key = filter_constraints(meta, constraints)
        self.stats.calls += 1

        use_cache = cap is None
        res_cache_key = (meta, c_key, obj)
        if use_cache and res_cache_key in self._result_cache:
            self.stats.result_cache_hits += 1
            cached = self._result_cache[res_cache_key]
            if cached is None:
                return None
            cost, paths = cached
            return LowLevelResult(
                cost=cost,
                paths=dict(paths),
                phase1_expansions=0,
                phase2_expansions=0,
            )

        self.stats.result_cache_misses += 1
        p1_start = self.stats.phase1_expansions
        p2_start = self.stats.phase2_expansions

        start_q: JointConfig = tuple(self.instance.starts[a] for a in meta)
        goal_q: JointConfig = tuple(self.instance.goals[a] for a in meta)

        # Static reachability precheck.
        h0 = self._heuristic(meta, start_q, obj)
        if h0 is None:
            if use_cache:
                self._result_cache[res_cache_key] = None
            return None

        # Index constraints by timestep and compute H_m and SafeTerminal threshold.
        h_m = -1
        max_goal_con_time = -1
        v_cons_by_time: dict[int, set[tuple[int, Coord]]] = {}
        e_cons_by_time: dict[int, set[tuple[int, Coord, Coord]]] = {}

        for c in c_key:
            if c.time > h_m:
                h_m = c.time
            if c.kind == "vertex":
                assert c.vertex is not None
                v_cons_by_time.setdefault(c.time, set()).add((c.agent, c.vertex))
                if c.vertex == self.instance.goals[c.agent] and c.time > max_goal_con_time:
                    max_goal_con_time = c.time
            else:
                assert c.src is not None and c.dst is not None
                e_cons_by_time.setdefault(c.time, set()).add((c.agent, c.src, c.dst))

        # Check vertex constraints at t = 0.
        v_cons_0 = v_cons_by_time.get(0)
        if v_cons_0:
            for a, v in zip(meta, start_q):
                if (a, v) in v_cons_0:
                    if use_cache:
                        self._result_cache[res_cache_key] = None
                    return None

        r = len(meta)
        use_soc_pending = obj == "soc" and r > 1
        init_pending = (0,) * r if use_soc_pending else ()

        # State table: (q, t, g, pending, parent_id)
        states: list[tuple[JointConfig, int, int, tuple[int, ...], int]] = [
            (start_q, 0, 0, init_pending, -1)
        ]
        # Priority queue: (f, h, t, seq, state_id)
        open_heap: list[tuple[int, int, int, int, int]] = [(h0, h0, 0, 0, 0)]

        # Duplicate pruning for Phase 1.
        best_g: dict[tuple[JointConfig, int], int] = {}
        best_soc_front: dict[tuple[JointConfig, int], list[tuple[int, ...]]] = {}
        if not use_soc_pending:
            best_g[(start_q, 0)] = 0

        c_best: int | None = None
        best_joint_path: tuple[JointConfig, ...] | None = None
        seq = 0
        local_expansions = 0

        def reconstruct_prefix(sid: int) -> tuple[JointConfig, ...]:
            rev: list[JointConfig] = []
            cur = sid
            while cur != -1:
                rev.append(states[cur][0])
                cur = states[cur][4]
            rev.reverse()
            return tuple(rev)

        def is_soc_dominated_p1(q: JointConfig, t: int, pending: tuple[int, ...]) -> bool:
            front = best_soc_front.get((q, t))
            if not front:
                return False
            # At fixed (q, t), larger/equal pending_i for all i means smaller/equal arrival_i for all i.
            for p_old in front:
                if all(o >= n for o, n in zip(p_old, pending)):
                    return True
            return False

        while open_heap:
            f_n, h_n, t, _, sid = heapq.heappop(open_heap)

            # Exact optimality termination condition: c_best <= min_{n in OPEN} f(n).
            if c_best is not None and c_best <= f_n:
                break

            q, t_state, g_n, pending, _ = states[sid]
            assert t_state == t

            if not use_soc_pending:
                if g_n > best_g.get((q, t), 10**18):
                    continue
            else:
                if is_soc_dominated_p1(q, t, pending):
                    continue
                best_soc_front.setdefault((q, t), []).append(pending)

            # Check SafeTerminal(m, t, C): cannot terminate if any <a_i, g_i, tau> has tau >= t.
            if q == goal_q and t > max_goal_con_time:
                if c_best is None or g_n < c_best:
                    c_best = g_n
                    best_joint_path = reconstruct_prefix(sid)
                # Since h(goal_q) == 0, f_n == g_n == c_best; stop immediately if OPEN has no smaller f.
                if not open_heap or c_best <= open_heap[0][0]:
                    break
                continue

            # Check HasFutureConstraint(m, t, C) == (t <= H_m).
            if t > h_m:
                # Phase 2 handoff: timeless A* on the finite joint configuration graph.
                if cap is not None and local_expansions >= cap:
                    raise LowLevelLimitExceeded(
                        f"Low-level search exceeded max_expansions={cap} for meta-agent {meta}."
                    )
                rem_cap = None if cap is None else (cap - local_expansions)
                p2_before = self.stats.phase2_expansions
                try:
                    suffix_res = self.shortest_path_no_time(
                        meta_agent=meta,
                        start_q=q,
                        objective=obj,
                        start_pending=pending if use_soc_pending else None,
                        max_expansions=rem_cap,
                    )
                finally:
                    local_expansions += self.stats.phase2_expansions - p2_before
                if suffix_res is not None:
                    suf_cost, suf_path = suffix_res
                    cand_cost = g_n + suf_cost
                    if c_best is None or cand_cost < c_best:
                        c_best = cand_cost
                        best_joint_path = reconstruct_prefix(sid) + suf_path[1:]
                # Never expand t > H_m in Phase 1; continue until c_best <= min_{n in OPEN} f(n).
                continue

            # Phase 1 expansion (t <= H_m).
            if cap is not None and local_expansions >= cap:
                raise LowLevelLimitExceeded(
                    f"Low-level search exceeded max_expansions={cap} for meta-agent {meta}."
                )

            local_expansions += 1
            self.stats.phase1_expansions += 1

            t_next = t + 1
            v_cons_next = v_cons_by_time.get(t_next)
            e_cons_next = e_cons_by_time.get(t_next)

            for q_next in self._iter_joint_successors(meta, q, v_cons_next, e_cons_next):
                if obj == "sol":
                    g_next = g_n + sol_step_cost(q, q_next, goal_q)
                    next_pending = ()
                elif obj == "makespan":
                    g_next = t_next
                    next_pending = ()
                else:
                    # SOC mode.
                    if r == 1:
                        # Singleton: track pending wait-at-goal implicitly via g_n and t.
                        # If q[0] == g and q_next[0] == g: g_next = g_n (wait at goal costs 0 unless later leaves).
                        # If q[0] == g and q_next[0] != g: agent leaves goal at t_next -> arrival >= t_next.
                        # If q[0] != g: arrival >= t_next.
                        if q[0] == goal_q[0] and q_next[0] == goal_q[0]:
                            g_next = g_n
                        else:
                            g_next = t_next
                        next_pending = ()
                    else:
                        step_delta = 0
                        np_list: list[int] = [0] * r
                        for k in range(r):
                            g_k = goal_q[k]
                            if q[k] == g_k and q_next[k] == g_k:
                                np_list[k] = pending[k] + 1
                            elif q[k] == g_k and q_next[k] != g_k:
                                step_delta += 1 + pending[k]
                                np_list[k] = 0
                            else:
                                step_delta += 1
                                np_list[k] = 0
                        g_next = g_n + step_delta
                        next_pending = tuple(np_list)

                h_next = self._heuristic(meta, q_next, obj)
                if h_next is None:
                    continue
                f_next = g_next + h_next
                if c_best is not None and f_next >= c_best:
                    continue

                if not use_soc_pending:
                    key = (q_next, t_next)
                    if g_next >= best_g.get(key, 10**18):
                        continue
                    best_g[key] = g_next
                else:
                    if is_soc_dominated_p1(q_next, t_next, next_pending):
                        continue

                new_sid = len(states)
                states.append((q_next, t_next, g_next, next_pending, sid))
                seq += 1
                heapq.heappush(open_heap, (f_next, h_next, t_next, seq, new_sid))

        p1_delta = self.stats.phase1_expansions - p1_start
        p2_delta = self.stats.phase2_expansions - p2_start

        if best_joint_path is None:
            if use_cache:
                self._result_cache[res_cache_key] = None
            return None

        paths_dict: dict[int, tuple[Coord, ...]] = {}
        for idx, a in enumerate(meta):
            raw_path = [step[idx] for step in best_joint_path]
            paths_dict[a] = trim_path(raw_path, self.instance.goals[a])

        actual_cost = evaluate_meta_cost(paths_dict, meta, self.instance.goals, obj)
        assert c_best == actual_cost, (
            f"Internal low-level cost invariant violated for {obj}: "
            f"tracked={c_best}, evaluated={actual_cost}"
        )

        if use_cache:
            self._result_cache[res_cache_key] = (actual_cost, dict(paths_dict))

        return LowLevelResult(
            cost=actual_cost,
            paths=paths_dict,
            phase1_expansions=p1_delta,
            phase2_expansions=p2_delta,
        )


def brute_force_joint_bfs(
    instance: MAPFInstance,
    meta_agent: tuple[int, ...],
    constraints: Iterable[Constraint] = (),
    objective: Objective = "sol",
    max_time: int = 20,
) -> tuple[int, dict[int, tuple[Coord, ...]]] | None:
    """Independent time-bounded Dijkstra/BFS oracle for cross-checking TwoPhaseJointAStar.

    Enumerates all valid constrained joint trajectories up to `max_time` without
    heuristics, Phase-2 compression, or caching, and returns the exact minimum-cost
    trajectory (or None if unreachable within `max_time`).
    """
    obj = validate_objective(objective)
    meta = tuple(sorted(meta_agent))
    if not meta:
        return (0, {})
    if max_time < 0:
        raise ValueError(f"max_time must be >= 0, got {max_time}.")

    c_key = filter_constraints(meta, constraints)
    v_cons: dict[int, set[tuple[int, Coord]]] = {}
    e_cons: dict[int, set[tuple[int, Coord, Coord]]] = {}
    for c in c_key:
        if c.kind == "vertex":
            assert c.vertex is not None
            v_cons.setdefault(c.time, set()).add((c.agent, c.vertex))
        else:
            assert c.src is not None and c.dst is not None
            e_cons.setdefault(c.time, set()).add((c.agent, c.src, c.dst))

    start_q: JointConfig = tuple(instance.starts[a] for a in meta)
    goal_q: JointConfig = tuple(instance.goals[a] for a in meta)
    r = len(meta)

    v0 = v_cons.get(0, set())
    for a, v in zip(meta, start_q):
        if (a, v) in v0:
            return None

    # Exact Dijkstra over (cost, t, seq, q, path_tuple) without heuristic or Phase 2.
    # For SOL and makespan, (q, t) is Markovian; for SOC with |m| > 1, include pending.
    heap: list[tuple[int, int, int, JointConfig, tuple[int, ...], tuple[JointConfig, ...]]] = []
    init_pending = (0,) * r
    heapq.heappush(heap, (0, 0, 0, start_q, init_pending, (start_q,)))
    best_seen: dict[tuple[JointConfig, int, tuple[int, ...] | None], int] = {}
    seq = 0

    def valid_moves(q: JointConfig, t_next: int) -> list[JointConfig]:
        vc = v_cons.get(t_next, set())
        ec = e_cons.get(t_next, set())
        per_agent: list[list[Coord]] = []
        for idx, a in enumerate(meta):
            u = q[idx]
            opts = [
                v
                for v in instance.grid.neighbors_and_self(u)
                if (a, v) not in vc and not (u != v and (a, u, v) in ec)
            ]
            if not opts:
                return []
            per_agent.append(opts)

        out: list[JointConfig] = []
        chosen: list[Coord] = [q[0]] * r
        used: set[Coord] = set()

        def rec(i: int) -> None:
            if i == r:
                out.append(tuple(chosen))
                return
            u_i = q[i]
            for v_i in per_agent[i]:
                if v_i in used:
                    continue
                if any(q[p] == v_i and chosen[p] == u_i for p in range(i)):
                    continue
                chosen[i] = v_i
                used.add(v_i)
                rec(i + 1)
                used.remove(v_i)

        rec(0)
        return out

    while heap:
        cost, t, _, q, pending, traj = heapq.heappop(heap)
        state_key = (q, t, pending if (obj == "soc" and r > 1) else None)
        if cost >= best_seen.get(state_key, 10**18):
            continue
        best_seen[state_key] = cost

        if q == goal_q and safe_terminal(meta, t, c_key, instance.goals):
            paths = {
                a: trim_path([step[idx] for step in traj], instance.goals[a])
                for idx, a in enumerate(meta)
            }
            return (cost, paths)

        if t >= max_time:
            continue

        t_next = t + 1
        for q_next in valid_moves(q, t_next):
            if obj == "sol":
                c_next = cost + sol_step_cost(q, q_next, goal_q)
                p_next = init_pending
            elif obj == "makespan":
                c_next = t_next
                p_next = init_pending
            else:
                step_d = 0
                np_list: list[int] = [0] * r
                for k in range(r):
                    g_k = goal_q[k]
                    if q[k] == g_k and q_next[k] == g_k:
                        np_list[k] = pending[k] + 1
                    elif q[k] == g_k and q_next[k] != g_k:
                        step_d += 1 + pending[k]
                        np_list[k] = 0
                    else:
                        step_d += 1
                        np_list[k] = 0
                c_next = cost + step_d
                p_next = tuple(np_list)

            seq += 1
            heapq.heappush(heap, (c_next, t_next, seq, q_next, p_next, traj + (q_next,)))

    return None
