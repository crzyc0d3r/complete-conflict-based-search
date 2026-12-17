# Complete Conflict-Based Search (CBS*) for Optimal Multi-Agent Path Finding

A standalone, pure-Python implementation of **Complete Conflict-Based Search (CBS*)** for optimal Multi-Agent Path Finding (MAPF), extending standard Conflict-Based Search with branch-local structural joint-loop detection, merge-and-restart meta-agent coupling, helpful-bypass replanning, and a two-phase complete joint low-level A* planner.

- **Paper Reference**: [Complete Conflict-Based Search (CBS*) for Optimal Multi-Agent Path Finding (arXiv:2612.24166)](https://arxiv.org/abs/2612.24166)
- **Upstream Reference**: [roiyeho/cbs-star](https://github.com/roiyeho/cbs-star)

## Why CBS*?

Standard Conflict-Based Search (CBS) is optimal on solvable MAPF instances, but **incomplete**: on unsolvable topologies such as narrow-corridor swaps, capacity-limited passing bays, or occupied cycle transpositions where every individual agent still has an unconstrained path, standard CBS expands its constraint tree forever by pushing the same conflict forward in time. Global coupled solvers guarantee termination, but couple unrelated distractor agents and suffer combinatorial explosion.

CBS* bridges this gap while preserving exact optimality and keeping unrelated distractors uncoupled:

1. **Exact High-Level CT & `FirstConflict`**: Best-first constraint tree search under Sum-of-Loss (SOL) as the primary objective (with full Sum-of-Costs (SOC) and makespan support), scanning timesteps $`t = 0, 1, \dots`$ with vertex conflicts strictly ordered before edge-swap conflicts and lexicographic tie-breaking by canonical agent IDs $`i < j`$.
2. **Helpful-Bypass Replanning (`ReplanAndBypass`)**: Attempts zero-cost single-meta-agent replanning under $`N.C \cup \{c\}`$ that strictly reduces total pairwise conflict count $`F(N'.\Pi) < F(N.\Pi)`$, leaving $`H`$, $`C`$, and $`M`$ unchanged and prioritizing accepted bypass nodes strictly ahead of equal-cost non-bypass OPEN nodes.
3. **Structural Joint-Loop Detection (`DetectJointLoop`, Algorithm 2) & Merge-and-Restart**: Maintains a branch-local minimum split time map $`H(\mathrm{sig}(\chi))`$ updated **only** on ordinary splits, checks for repeated goal-clamped combined configurations $`Q_s`$ over the exact window $`[\tau, t_{\max}]`$, and merges only the looping pair into $`m^* = \mathrm{sort}(m_i \cup m_j)`$ — clearing OPEN and either immediately certifying `NO_SOLUTION` via unconstrained low-level search or restarting cleanly from a fresh root reusing unaffected unconstrained paths.
4. **Two-Phase Complete Joint Low-Level A* (`LowLevelSearch`, Algorithm 3)**: Runs time-expanded A* over $`(q, t)`$ while $`t \le H_m`$ with the `SafeTerminal` future-goal-constraint guard and Sum-of-Individual-Costs (SIC) heuristic, then drops time into timeless `ShortestPathNoTime` A* on the finite joint configuration graph with duplicate pruning, terminating optimally once $`c_{\text{best}} \le \min_{n \in \mathrm{OPEN}} f(n)`$.

## Architecture

![Architecture diagram of Complete Conflict-Based Search (CBS*) showing the high-level constraint tree, helpful-bypass replanning, Algorithm 2 joint-loop detection, merge-and-restart, and Algorithm 3 two-phase joint low-level A*.](docs/architecture.svg)

## Mathematical Formulation

### Objectives

For a meta-agent $`m`$ transitioning from joint configuration $`q = (v_i)_{a_i \in m}`$ to $`q' = (v_i')_{a_i \in m}`$ with goals $`g_m = (g_i)_{a_i \in m}`$, the **Sum-of-Loss (SOL)** step cost is:

```math
\Delta_m(q, q') := \sum_{a_i \in m} \mathbf{1}\bigl[(v_i, v_i') \neq (g_i, g_i)\bigr]
```

Waiting at the goal incurs $`\Delta_m = 0`$ only while staying at $`g_i`$; stepping off $`g_i`$, arriving at $`g_i`$, or waiting away from $`g_i`$ each incur cost $`1`$. The solver also supports **Sum-of-Costs (SOC)** (sum of permanent goal-arrival times) and **Makespan** (maximum permanent goal-arrival time):

```math
\begin{aligned}
\mathrm{SOL}(\Pi) &:= \sum_{i=0}^{N-1} \sum_{t=0}^{\lvert \pi_i \rvert - 2} \mathbf{1}\bigl[(\pi_i[t], \pi_i[t+1]) \neq (g_i, g_i)\bigr], \\
\mathrm{SOC}(\Pi) &:= \sum_{i=0}^{N-1} t_{\mathrm{arr}}(\pi_i), \qquad \mathrm{Makespan}(\Pi) := \max_{0 \le i < N} t_{\mathrm{arr}}(\pi_i).
\end{aligned}
```

### Structural Joint-Loop Detection (Algorithm 2)

For a conflict $`\chi`$ at timestep $`t`$ between agents $`i < j`$ belonging to distinct meta-agents $`m_i, m_j \in N.M`$, canonical signatures are defined as $`\mathrm{sig}(\chi) = (\text{vertex}, i, j, v)`$ for vertex conflicts and $`\mathrm{sig}(\chi) = (\text{edge}, (i, u_i, v_i), (j, u_j, v_j))`$ for edge-swap conflicts. On an ordinary split, branch-local history updates as:

```math
H'(\mathrm{sig}(\chi)) := \min\bigl(H(\mathrm{sig}(\chi)),\, t\bigr)
```

with unseen signatures defaulting to $`+\infty`$. `DetectJointLoop` triggers a merge of $`(m_i, m_j)`$ if $`\tau = H(\mathrm{sig}(\chi)) < t`$ and the goal-clamped combined configuration $`Q_s := (\mathrm{loc}(m_i, s),\, \mathrm{loc}(m_j, s))`$ repeats for two distinct timesteps $`s_1 < s_2`$ in $`[\tau, t_{\max}]`$, where:

```math
\begin{aligned}
t_{\max} &:= \begin{cases} t - 1 & \text{if } \chi \text{ is a vertex conflict,} \\ t & \text{if } \chi \text{ is an edge-swap conflict,} \end{cases} \\
\mathrm{loc}(a_i, s) &:= \pi_i\bigl[\min(s, \lvert \pi_i \rvert - 1)\bigr].
\end{aligned}
```

### Two-Phase Complete Joint Low-Level A* (Algorithm 3)

Given meta-agent $`m`$ and relevant constraints $`C_m`$, define constraint horizon $`H_m := \max(\{c.\text{time} \mid c \in C_m\},\, \text{default}=-1)`$ and predicates:

```math
\begin{aligned}
\mathrm{HasFutureConstraint}(m, t, C) &:= (t \le H_m), \\
\mathrm{SafeTerminal}(m, t, C) &:= \neg \exists \langle a_i, g_i, \tau \rangle \in C_m \text{ with } \tau \ge t.
\end{aligned}
```

Phase 1 expands $`(q, t)`$ with the admissible and consistent SIC heuristic $`h_{\mathrm{SIC}}(q) := \sum_{a_i \in m} \mathrm{dist}(v_i, g_i)`$ while $`t \le H_m`$. Whenever $`t > H_m`$, Phase 2 calls timeless `ShortestPathNoTime` A* on the finite configuration graph $`V^{\lvert m \rvert}`$ using the identical SOL step cost $`\Delta_m`$ with duplicate pruning and suffix caching. Search terminates with exact optimality once $`c_{\text{best}} \le \min_{n \in \mathrm{OPEN}} f(n)`$.

## Code Map

| File | Responsibility & Interconnections |
| :--- | :--- |
| [cbs_star/mapf_types.py](cbs_star/mapf_types.py) | `GridMap`, `MAPFInstance` (distinct starts/goals and obstacle/bounds validation, static shortest-distance tables), `Constraint`, `Conflict` (canonical signatures & split constraints), `first_conflict`, `count_conflicts`, goal-clamped `loc_agent`/`loc_meta`, SOL/SOC/makespan cost evaluators, and independent `verify_solution`. |
| [cbs_star/low_level.py](cbs_star/low_level.py) | `TwoPhaseJointAStar` (Algorithm 3) and `LowLevelLimitExceeded`: `constraint_horizon`, `has_future_constraint`, `safe_terminal`, Phase 1 time-expanded A*, Phase 2 timeless `shortest_path_no_time` A* with duplicate pruning and suffix/result caches, multi-agent Pareto-pruned SOC support, plus independent `brute_force_joint_bfs` test oracle. |
| [cbs_star/cbs_star.py](cbs_star/cbs_star.py) | `CBSStarSolver` (Algorithm 1 with `detect_joint_loop`, `_replan_and_bypass`, branch-local $`H`$, and merge-and-restart), `StandardCBSSolver` (baseline CBS without merging), and `PrioritizedPlanner` (decoupled space-time reservation reference planner). |
| [cbs_star/benchmarks.py](cbs_star/benchmarks.py) | `UnsolvableInstanceGenerator` for all 6 unsolvable deadlock classes (`corridor_swap`, `capacity_limited_passing_bay`, `scalable_cycle_transposition`, `localized_cycle_transposition`, `cycle_leaf_swap`, `star_leaf_permutation`), 29 solvable grid benchmarks, preset resolver, and benchmark runners. |
| [cbs_star/diagnostics.py](cbs_star/diagnostics.py) | Deterministic natural-language deadlock-core explanation (`explain_deadlock_core`), ASCII grid renderer, and formatted solver reports. |
| [cbs_star/__init__.py](cbs_star/__init__.py) | Public package API exports across types, low-level search, high-level solvers, diagnostics, and benchmarks. |
| [cbs_star/__main__.py](cbs_star/__main__.py) | Command-line interface (`python -m cbs_star`) with `demo`, `bench-unsolvable`, `bench-solvable`, and `solve` subcommands. |
| [docs/architecture.svg](docs/architecture.svg) | Self-contained, light/dark-mode SVG architecture diagram illustrating the high-level CBS* loop and two-phase low-level A* flow. |
| [tests/__init__.py](tests/__init__.py) | Test package marker for `unittest` discovery. |
| [tests/test_mapf_types.py](tests/test_mapf_types.py) | Unit tests for grid/instance validation, canonical signatures, `FirstConflict` precedence, goal clamping, SOL/SOC/makespan semantics, and `verify_solution`. |
| [tests/test_low_level.py](tests/test_low_level.py) | Unit tests for $`H_m`$, `SafeTerminal`, delayed goal constraints, Phase 2 incumbent optimality, Phase 2 completeness, caches, and cross-checks against `brute_force_joint_bfs`. |
| [tests/test_cbs_star.py](tests/test_cbs_star.py) | Unit tests for `DetectJointLoop` off-by-one rules ($`t - 1`$ vs $`t`$), goal-clamped tracking, `ReplanAndBypass` immutability and heap priority, non-loop repeated-signature invariance, unaffected-path reuse, and `PYTHONHASHSEED` determinism. |
| [tests/test_benchmarks.py](tests/test_benchmarks.py) | End-to-end verification of all 66 unsolvable instances ($`k = 2 \dots 12`$) and all 29 solvable grid benchmarks across SOL, SOC, and makespan. |

## Setup & Usage

Requires **Python 3.10+** with standard library only (no external packages or API keys required).

### Run the Interactive Showcase

```bash
python -m cbs_star demo
```

### Run the 6-Class Unsolvable Benchmark Sweep ($`k = 2 \dots 12`$)

```bash
python -m cbs_star bench-unsolvable --k-min 2 --k-max 12 --cbs-cap 250
```

Expected highlights across all 66 instances:
- **CBS\*** certifies `NO_SOLUTION` on **66 / 66 (100%)** instances under both `sol` (primary objective) and `soc` with bounded maximum meta-agent size $`\le 5`$ (`corridor_swap`: 2, `capacity_limited_passing_bay`: 3, `scalable_cycle_transposition`: 3, `localized_cycle_transposition`: 3, `star_leaf_permutation`: 4, `cycle_leaf_swap`: 5).
- **Standard CBS** hits the node expansion cap on **66 / 66 (100%)** instances.
- Under `--objective makespan`, CBS* certifies 5 of the 6 classes rapidly across all $`k`$ (configurable via `--cbs-star-cap`), while large connected cycles (`scalable_cycle_transposition`) exhibit flat equal-makespan distractor plateaus before loop detection triggers.

### Run the 29-Instance Solvable Grid Benchmark Suite

```bash
python -m cbs_star bench-solvable --objective sol
python -m cbs_star bench-solvable --objective soc
python -m cbs_star bench-solvable --objective makespan
```

Expected highlights across all 29 instances:
- **CBS\*** solves **29 / 29 (100%)** and matches **Standard CBS** exact optimal cost on **29 / 29 (100%)** across SOL, SOC, and makespan.
- **PrioritizedPlanner** solves only **17 / 29** instances due to priority-inversion incompleteness.
- **Helpful-bypass replanning & merging** reduce total CT expansions from **1,952** (Standard CBS, SOL) to **378** (CBS*, SOL) — over a **5x** reduction.

### Solve Any Individual Preset (Text or JSON)

```bash
python -m cbs_star solve --preset passing_bay_priority_inversion --objective sol
python -m cbs_star solve --preset delayed_goal_step_off --objective soc
python -m cbs_star solve --preset repeated_sig_non_loop --json
python -m cbs_star solve --preset cycle_leaf_swap_k6 --solver cbs_star
```

## Running the Test Suite

```bash
python -B -m unittest discover -s tests -v
```
