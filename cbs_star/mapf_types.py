"""Core types, grid representation, conflict semantics, and objective evaluators for MAPF and CBS*."""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass
from typing import Iterable, Literal, Mapping, Sequence

Coord = tuple[int, int]
Objective = Literal["sol", "soc", "makespan"]
ConflictKind = Literal["vertex", "edge"]
VertexSignature = tuple[Literal["vertex"], int, int, Coord]
EdgeSignature = tuple[Literal["edge"], tuple[int, Coord, Coord], tuple[int, Coord, Coord]]
ConflictSignature = VertexSignature | EdgeSignature

VALID_OBJECTIVES: frozenset[str] = frozenset({"sol", "soc", "makespan"})

# Deterministic 4-connected grid deltas sorted lexicographically (stay handled separately).
_CARDINAL_DELTAS: tuple[Coord, ...] = ((-1, 0), (0, -1), (0, 1), (1, 0))


def _is_strict_int(value: object) -> bool:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def validate_objective(objective: str) -> Objective:
    """Validate and return a normalized MAPF objective identifier."""
    if not isinstance(objective, str) or objective not in VALID_OBJECTIVES:
        raise ValueError(
            f"Unsupported objective {objective!r}; expected one of {sorted(VALID_OBJECTIVES)}."
        )
    return objective  # type: ignore[return-value]


def _validate_coord(coord: object, label: str) -> Coord:
    if (
        not isinstance(coord, tuple)
        or len(coord) != 2
        or not _is_strict_int(coord[0])
        or not _is_strict_int(coord[1])
    ):
        raise ValueError(f"{label} must be a (row, col) tuple of ints, got {coord!r}.")
    return (coord[0], coord[1])


class GridMap:
    """Immutable 4-connected 2D grid graph with deterministic neighbor ordering."""

    __slots__ = (
        "height",
        "width",
        "obstacles",
        "_passable",
        "_neighbors",
        "_neighbors_and_self",
    )

    def __init__(
        self,
        height: int,
        width: int,
        obstacles: Iterable[Coord] = (),
    ) -> None:
        if not _is_strict_int(height) or height < 1:
            raise ValueError(f"Grid height must be an integer >= 1, got {height!r}.")
        if not _is_strict_int(width) or width < 1:
            raise ValueError(f"Grid width must be an integer >= 1, got {width!r}.")

        obs_set: set[Coord] = set()
        for raw in obstacles:
            coord = _validate_coord(raw, "Obstacle coordinate")
            r, c = coord
            if not (0 <= r < height and 0 <= c < width):
                raise ValueError(
                    f"Obstacle {coord} is out of bounds for grid ({height}x{width})."
                )
            obs_set.add(coord)

        self.height: int = height
        self.width: int = width
        self.obstacles: frozenset[Coord] = frozenset(obs_set)

        passable: list[Coord] = []
        neighbors: dict[Coord, tuple[Coord, ...]] = {}
        neighbors_and_self: dict[Coord, tuple[Coord, ...]] = {}

        for r in range(height):
            for c in range(width):
                cell = (r, c)
                if cell in self.obstacles:
                    continue
                passable.append(cell)
                adj: list[Coord] = []
                for dr, dc in _CARDINAL_DELTAS:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < height and 0 <= nc < width and (nr, nc) not in self.obstacles:
                        adj.append((nr, nc))
                adj.sort()
                neighbors[cell] = tuple(adj)
                # Deterministic action ordering: wait (self) first, then sorted cardinal neighbors.
                neighbors_and_self[cell] = (cell,) + tuple(adj)

        self._passable: tuple[Coord, ...] = tuple(passable)
        self._neighbors: dict[Coord, tuple[Coord, ...]] = neighbors
        self._neighbors_and_self: dict[Coord, tuple[Coord, ...]] = neighbors_and_self

    @classmethod
    def from_ascii(cls, rows: Sequence[str] | str) -> "GridMap":
        """Construct a GridMap from an ASCII diagram ('.' open, '#' or '@' obstacle)."""
        lines = rows.strip("\r\n").splitlines() if isinstance(rows, str) else list(rows)
        if not lines:
            raise ValueError("ASCII grid cannot be empty.")
        width = len(lines[0])
        if width == 0:
            raise ValueError("ASCII grid rows cannot be empty.")
        obstacles: list[Coord] = []
        for r, line in enumerate(lines):
            if len(line) != width:
                raise ValueError(
                    f"Inconsistent ASCII grid row width at row {r}: expected {width}, got {len(line)}."
                )
            for c, ch in enumerate(line):
                if ch in ("#", "@", "T"):
                    obstacles.append((r, c))
                elif ch in (".", " "):
                    continue
                else:
                    raise ValueError(f"Unsupported ASCII grid character {ch!r} at ({r}, {c}).")
        return cls(height=len(lines), width=width, obstacles=obstacles)

    @property
    def passable_cells(self) -> tuple[Coord, ...]:
        """All passable coordinates in deterministic row-major order."""
        return self._passable

    @property
    def num_passable(self) -> int:
        return len(self._passable)

    def in_bounds(self, coord: Coord) -> bool:
        r, c = coord
        return 0 <= r < self.height and 0 <= c < self.width

    def is_passable(self, coord: Coord) -> bool:
        return coord in self._neighbors

    def neighbors(self, coord: Coord) -> tuple[Coord, ...]:
        """Return strictly adjacent passable 4-neighbors in deterministic sorted order."""
        if coord not in self._neighbors:
            raise ValueError(f"Coordinate {coord} is not a passable cell.")
        return self._neighbors[coord]

    def neighbors_and_self(self, coord: Coord) -> tuple[Coord, ...]:
        """Return wait (self) plus adjacent passable 4-neighbors in deterministic order."""
        if coord not in self._neighbors_and_self:
            raise ValueError(f"Coordinate {coord} is not a passable cell.")
        return self._neighbors_and_self[coord]

    def shortest_distances_from(self, target: Coord) -> dict[Coord, int]:
        """Compute exact unweighted shortest-path distances from every reachable cell to target."""
        if not self.is_passable(target):
            raise ValueError(f"Target {target} is not a passable cell.")
        dist: dict[Coord, int] = {target: 0}
        queue: deque[Coord] = deque([target])
        while queue:
            u = queue.popleft()
            du = dist[u] + 1
            for v in self._neighbors[u]:
                if v not in dist:
                    dist[v] = du
                    queue.append(v)
        return dist

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GridMap):
            return NotImplemented
        return (
            self.height == other.height
            and self.width == other.width
            and self.obstacles == other.obstacles
        )

    def __hash__(self) -> int:
        return hash((self.height, self.width, self.obstacles))

    def __repr__(self) -> str:
        return (
            f"GridMap(height={self.height}, width={self.width}, "
            f"obstacles={len(self.obstacles)})"
        )


class MAPFInstance:
    """Validated, immutable Multi-Agent Path Finding (MAPF) problem instance."""

    __slots__ = (
        "grid",
        "starts",
        "goals",
        "name",
        "_metadata",
        "dist_to_goal",
    )

    def __init__(
        self,
        grid: GridMap,
        starts: Sequence[Coord],
        goals: Sequence[Coord],
        name: str = "",
        metadata: Mapping[str, object] | None = None,
    ) -> None:
        if not isinstance(grid, GridMap):
            raise TypeError(f"grid must be a GridMap, got {type(grid).__name__}.")

        starts_list = [_validate_coord(s, f"Start[{i}]") for i, s in enumerate(starts)]
        goals_list = [_validate_coord(g, f"Goal[{i}]") for i, g in enumerate(goals)]

        if len(starts_list) != len(goals_list):
            raise ValueError(
                f"Number of starts ({len(starts_list)}) must equal number of goals ({len(goals_list)})."
            )

        seen_starts: set[Coord] = set()
        for i, s in enumerate(starts_list):
            if not grid.in_bounds(s):
                raise ValueError(f"Agent {i} start {s} is out of bounds for grid ({grid.height}x{grid.width}).")
            if not grid.is_passable(s):
                raise ValueError(f"Agent {i} start {s} lies on an obstacle.")
            if s in seen_starts:
                raise ValueError(f"Duplicate start vertex {s} (agent {i}); starts must be pairwise distinct.")
            seen_starts.add(s)

        seen_goals: set[Coord] = set()
        for i, g in enumerate(goals_list):
            if not grid.in_bounds(g):
                raise ValueError(f"Agent {i} goal {g} is out of bounds for grid ({grid.height}x{grid.width}).")
            if not grid.is_passable(g):
                raise ValueError(f"Agent {i} goal {g} lies on an obstacle.")
            if g in seen_goals:
                raise ValueError(f"Duplicate goal vertex {g} (agent {i}); goals must be pairwise distinct.")
            seen_goals.add(g)

        self.grid: GridMap = grid
        self.starts: tuple[Coord, ...] = tuple(starts_list)
        self.goals: tuple[Coord, ...] = tuple(goals_list)
        self.name: str = name
        self._metadata: tuple[tuple[str, object], ...] = (
            tuple((k, copy.deepcopy(metadata[k])) for k in sorted(metadata))
            if metadata is not None
            else ()
        )
        # Precompute exact static shortest-path distance table to each agent's goal for SIC heuristic.
        self.dist_to_goal: tuple[dict[Coord, int], ...] = tuple(
            grid.shortest_distances_from(g) for g in self.goals
        )

    @property
    def num_agents(self) -> int:
        return len(self.starts)

    @property
    def metadata(self) -> dict[str, object]:
        """Return a fresh deep-copied dict of instance metadata to preserve immutability."""
        return {k: copy.deepcopy(v) for k, v in self._metadata}

    def __repr__(self) -> str:
        return (
            f"MAPFInstance(name={self.name!r}, agents={self.num_agents}, "
            f"grid={self.grid.height}x{self.grid.width})"
        )


@dataclass(frozen=True, order=True)
class Constraint:
    """Vertex or directed edge constraint applied to a single agent at a specific timestep.

    - Vertex constraint: agent cannot occupy `vertex` at timestep `time`.
    - Edge constraint: agent cannot transition `src -> dst` from `time - 1` to `time`.
    """

    kind: ConflictKind
    agent: int
    time: int
    vertex: Coord | None = None
    src: Coord | None = None
    dst: Coord | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("vertex", "edge"):
            raise ValueError(f"Invalid constraint kind {self.kind!r}.")
        if not _is_strict_int(self.agent) or self.agent < 0:
            raise ValueError(f"Constraint agent must be an int >= 0, got {self.agent!r}.")
        if not _is_strict_int(self.time) or self.time < 0:
            raise ValueError(f"Constraint time must be an int >= 0, got {self.time!r}.")

        if self.kind == "vertex":
            if self.vertex is None or self.src is not None or self.dst is not None:
                raise ValueError("Vertex constraint must set `vertex` and leave `src`/`dst` None.")
            _validate_coord(self.vertex, "Constraint vertex")
        else:
            if self.vertex is not None or self.src is None or self.dst is None:
                raise ValueError("Edge constraint must set `src` and `dst` and leave `vertex` None.")
            _validate_coord(self.src, "Constraint src")
            _validate_coord(self.dst, "Constraint dst")
            if self.time < 1:
                raise ValueError(f"Edge constraint time must be >= 1, got {self.time!r}.")
            if self.src == self.dst:
                raise ValueError("Edge constraint must connect two distinct vertices.")

    @classmethod
    def vertex_constraint(cls, agent: int, vertex: Coord, time: int) -> "Constraint":
        return cls(kind="vertex", agent=agent, time=time, vertex=vertex)

    @classmethod
    def edge_constraint(cls, agent: int, src: Coord, dst: Coord, time: int) -> "Constraint":
        return cls(kind="edge", agent=agent, time=time, src=src, dst=dst)


@dataclass(frozen=True)
class Conflict:
    """Pairwise MAPF conflict between two distinct agents i < j at timestep `time`.

    - Vertex conflict: both agents occupy `v_i == v_j` at timestep `time`.
    - Edge-swap conflict: agent_i moves `u_i -> v_i` while agent_j moves `u_j -> v_j`
      with `u_i == v_j` and `v_i == u_j` between `time - 1` and `time`.
    """

    kind: ConflictKind
    time: int
    agent_i: int
    agent_j: int
    v_i: Coord
    v_j: Coord
    u_i: Coord | None = None
    u_j: Coord | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("vertex", "edge"):
            raise ValueError(f"Invalid conflict kind {self.kind!r}.")
        if not (_is_strict_int(self.agent_i) and _is_strict_int(self.agent_j)):
            raise ValueError("Conflict agent IDs must be integers.")
        if not (0 <= self.agent_i < self.agent_j):
            raise ValueError(
                f"Conflict requires canonical agent ordering 0 <= agent_i < agent_j; "
                f"got ({self.agent_i}, {self.agent_j})."
            )
        if not _is_strict_int(self.time) or self.time < 0:
            raise ValueError(f"Conflict time must be an int >= 0, got {self.time!r}.")
        _validate_coord(self.v_i, "Conflict v_i")
        _validate_coord(self.v_j, "Conflict v_j")
        if self.kind == "vertex":
            if self.u_i is not None or self.u_j is not None:
                raise ValueError("Vertex conflict must leave u_i and u_j as None.")
            if self.v_i != self.v_j:
                raise ValueError("Vertex conflict requires v_i == v_j.")
        else:
            if self.time < 1:
                raise ValueError("Edge-swap conflict requires time >= 1.")
            if self.u_i is None or self.u_j is None:
                raise ValueError("Edge-swap conflict requires u_i and u_j.")
            _validate_coord(self.u_i, "Conflict u_i")
            _validate_coord(self.u_j, "Conflict u_j")
            if not (self.u_i == self.v_j and self.v_i == self.u_j and self.u_i != self.v_i):
                raise ValueError(
                    "Edge-swap conflict requires opposite traversals of the same edge."
                )

    def signature(self) -> ConflictSignature:
        """Return canonical conflict signature:
        - ('vertex', i, j, v) with i < j
        - ('edge', (i, u_i, v_i), (j, u_j, v_j)) with i < j
        """
        if self.kind == "vertex":
            return ("vertex", self.agent_i, self.agent_j, self.v_i)
        assert self.u_i is not None and self.u_j is not None
        return (
            "edge",
            (self.agent_i, self.u_i, self.v_i),
            (self.agent_j, self.u_j, self.v_j),
        )

    def split_constraints(self) -> tuple[Constraint, Constraint]:
        """Return the pair of constraints (for agent_i, for agent_j) resolving this conflict."""
        if self.kind == "vertex":
            return (
                Constraint.vertex_constraint(self.agent_i, self.v_i, self.time),
                Constraint.vertex_constraint(self.agent_j, self.v_j, self.time),
            )
        assert self.u_i is not None and self.u_j is not None
        return (
            Constraint.edge_constraint(self.agent_i, self.u_i, self.v_i, self.time),
            Constraint.edge_constraint(self.agent_j, self.u_j, self.v_j, self.time),
        )


def loc_agent(path: Sequence[Coord], t: int) -> Coord:
    """Return agent location at timestep t, clamping to its terminal (goal) vertex for t >= len(path) - 1."""
    if not path:
        raise ValueError("Agent path cannot be empty.")
    if t < 0:
        raise ValueError(f"Timestep t must be >= 0, got {t}.")
    if t >= len(path) - 1:
        return path[-1]
    return path[t]


def loc_meta(
    paths: Mapping[int, Sequence[Coord]],
    meta_agent: tuple[int, ...],
    t: int,
) -> tuple[Coord, ...]:
    """Return goal-clamped joint configuration of a meta-agent at timestep t."""
    return tuple(loc_agent(paths[a], t) for a in meta_agent)


def trim_path(path: Sequence[Coord], goal: Coord) -> tuple[Coord, ...]:
    """Trim redundant trailing waits at the goal while preserving at least length 1."""
    if not path:
        raise ValueError("Cannot trim an empty path.")
    if path[-1] != goal:
        raise ValueError(f"Path ends at {path[-1]}, expected goal {goal}.")
    end = len(path) - 1
    while end > 0 and path[end - 1] == goal:
        end -= 1
    return tuple(path[: end + 1])


def first_conflict(
    paths: Mapping[int, Sequence[Coord]],
    num_agents: int,
) -> Conflict | None:
    """Scan t = 0, 1, ... for the earliest conflict.

    Ordering strictly checks vertex conflicts before edge-swap conflicts at each
    timestep t, with lexicographic tie-breaking by canonical agent IDs (i < j).
    """
    if num_agents <= 1:
        return None
    t_max = max((len(paths[i]) - 1 for i in range(num_agents)), default=0)

    for t in range(t_max + 1):
        # 1. Vertex conflicts at timestep t (lexicographic in (i, j)).
        locs_t = [loc_agent(paths[i], t) for i in range(num_agents)]
        for i in range(num_agents):
            vi = locs_t[i]
            for j in range(i + 1, num_agents):
                if vi == locs_t[j]:
                    return Conflict(
                        kind="vertex",
                        time=t,
                        agent_i=i,
                        agent_j=j,
                        v_i=vi,
                        v_j=vi,
                    )

        # 2. Edge-swap conflicts between t - 1 and t (lexicographic in (i, j)).
        if t >= 1:
            locs_prev = [loc_agent(paths[i], t - 1) for i in range(num_agents)]
            for i in range(num_agents):
                ui, vi = locs_prev[i], locs_t[i]
                if ui == vi:
                    continue
                for j in range(i + 1, num_agents):
                    uj, vj = locs_prev[j], locs_t[j]
                    if ui == vj and vi == uj:
                        return Conflict(
                            kind="edge",
                            time=t,
                            agent_i=i,
                            agent_j=j,
                            u_i=ui,
                            v_i=vi,
                            u_j=uj,
                            v_j=vj,
                        )
    return None


def count_conflicts(
    paths: Mapping[int, Sequence[Coord]],
    num_agents: int,
) -> int:
    """Compute total pairwise conflict count F(Pi) across all timesteps and agent pairs."""
    if num_agents <= 1:
        return 0
    t_max = max((len(paths[i]) - 1 for i in range(num_agents)), default=0)
    total = 0

    for t in range(t_max + 1):
        locs_t = [loc_agent(paths[i], t) for i in range(num_agents)]
        for i in range(num_agents):
            vi = locs_t[i]
            for j in range(i + 1, num_agents):
                if vi == locs_t[j]:
                    total += 1

        if t >= 1:
            locs_prev = [loc_agent(paths[i], t - 1) for i in range(num_agents)]
            for i in range(num_agents):
                ui, vi = locs_prev[i], locs_t[i]
                if ui == vi:
                    continue
                for j in range(i + 1, num_agents):
                    uj, vj = locs_prev[j], locs_t[j]
                    if ui == vj and vi == uj:
                        total += 1
    return total


def sol_step_cost(
    q: tuple[Coord, ...],
    q_next: tuple[Coord, ...],
    goals: tuple[Coord, ...],
) -> int:
    """Sum-of-Loss (SOL) single-step transition cost Delta_m(q, q').

    Delta_m(q, q') = sum_{a_i in m} 1[(v_i, v_i') != (g_i, g_i)].
    Waiting at goal (v_i == g_i and v_i' == g_i) incurs cost 0;
    stepping off goal, moving, or waiting away from goal incurs cost 1.
    """
    cost = 0
    for v, v_next, g in zip(q, q_next, goals):
        if v != g or v_next != g:
            cost += 1
    return cost


def agent_sol_cost(path: Sequence[Coord], goal: Coord) -> int:
    """Evaluate Sum-of-Loss (SOL) cost for a single agent path."""
    if not path:
        raise ValueError("Path cannot be empty.")
    if path[-1] != goal:
        raise ValueError(f"Path ends at {path[-1]}, expected goal {goal}.")
    return sum(
        1
        for t in range(len(path) - 1)
        if path[t] != goal or path[t + 1] != goal
    )


def agent_soc_cost(path: Sequence[Coord], goal: Coord) -> int:
    """Evaluate Sum-of-Costs (SOC) for a single agent path (permanent arrival time at goal)."""
    if not path:
        raise ValueError("Path cannot be empty.")
    if path[-1] != goal:
        raise ValueError(f"Path ends at {path[-1]}, expected goal {goal}.")
    for t in range(len(path) - 1, -1, -1):
        if path[t] != goal:
            return t + 1
    return 0


def agent_makespan(path: Sequence[Coord], goal: Coord) -> int:
    """Evaluate single-agent completion time (permanent arrival time at goal)."""
    return agent_soc_cost(path, goal)


def evaluate_meta_cost(
    paths: Mapping[int, Sequence[Coord]],
    meta_agent: tuple[int, ...],
    goals: Sequence[Coord],
    objective: Objective = "sol",
) -> int:
    """Evaluate the objective cost contributed by a meta-agent."""
    obj = validate_objective(objective)
    if not meta_agent:
        return 0
    if obj == "sol":
        return sum(agent_sol_cost(paths[a], goals[a]) for a in meta_agent)
    if obj == "soc":
        return sum(agent_soc_cost(paths[a], goals[a]) for a in meta_agent)
    return max(agent_makespan(paths[a], goals[a]) for a in meta_agent)


def evaluate_solution_cost(
    instance: MAPFInstance,
    paths: Mapping[int, Sequence[Coord]],
    objective: Objective = "sol",
) -> int:
    """Evaluate full solution cost under SOL, SOC, or makespan."""
    obj = validate_objective(objective)
    if instance.num_agents == 0:
        return 0
    if obj == "sol":
        return sum(agent_sol_cost(paths[i], instance.goals[i]) for i in range(instance.num_agents))
    if obj == "soc":
        return sum(agent_soc_cost(paths[i], instance.goals[i]) for i in range(instance.num_agents))
    return max(agent_makespan(paths[i], instance.goals[i]) for i in range(instance.num_agents))


def verify_solution(
    instance: MAPFInstance,
    paths: Mapping[int, Sequence[Coord]],
    objective: Objective = "sol",
    expected_cost: int | None = None,
) -> tuple[bool, str]:
    """Independently verify validity, conflict-freeness, and objective cost of a MAPF solution."""
    obj = validate_objective(objective)
    if len(paths) != instance.num_agents:
        return (False, f"Expected {instance.num_agents} agent paths, got {len(paths)}.")

    for i in range(instance.num_agents):
        if i not in paths:
            return (False, f"Missing path for agent {i}.")
        path = paths[i]
        if not path:
            return (False, f"Empty path for agent {i}.")
        if path[0] != instance.starts[i]:
            return (False, f"Agent {i} starts at {path[0]}, expected {instance.starts[i]}.")
        if path[-1] != instance.goals[i]:
            return (False, f"Agent {i} ends at {path[-1]}, expected {instance.goals[i]}.")
        for t, cell in enumerate(path):
            if not instance.grid.in_bounds(cell) or not instance.grid.is_passable(cell):
                return (False, f"Agent {i} occupies invalid/obstacle cell {cell} at t={t}.")
            if t > 0:
                prev = path[t - 1]
                dr = abs(cell[0] - prev[0])
                dc = abs(cell[1] - prev[1])
                if dr + dc > 1:
                    return (
                        False,
                        f"Agent {i} makes illegal jump {prev} -> {cell} at t={t - 1}->{t}.",
                    )

    conflict = first_conflict(paths, instance.num_agents)
    if conflict is not None:
        return (False, f"Solution contains conflict: {conflict}.")

    actual_cost = evaluate_solution_cost(instance, paths, obj)
    if expected_cost is not None and actual_cost != expected_cost:
        return (
            False,
            f"Cost mismatch for {obj}: expected {expected_cost}, actual {actual_cost}.",
        )

    return (True, "ok")
