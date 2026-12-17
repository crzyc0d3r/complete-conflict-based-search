# Complete Conflict-Based Search (CBS*) for Optimal Multi-Agent Path Finding

A standalone, pure-Python implementation of **Complete Conflict-Based Search (CBS*)** for optimal Multi-Agent Path Finding (MAPF), extending standard Conflict-Based Search with branch-local structural joint-loop detection, merge-and-restart meta-agent coupling, helpful-bypass replanning, and a two-phase complete joint low-level A* planner.

- **Paper Reference**: [Complete Conflict-Based Search (CBS*) for Optimal Multi-Agent Path Finding (arXiv:2612.24166)](https://arxiv.org/abs/2612.24166)
- **Upstream Reference**: [roiyeho/cbs-star](https://github.com/roiyeho/cbs-star)

## Why CBS*?

Standard Conflict-Based Search (CBS) is optimal on solvable MAPF instances, but **incomplete**: on unsolvable topologies such as narrow-corridor swaps, capacity-limited passing bays, or occupied cycle transpositions where every individual agent still has an unconstrained path, standard CBS expands its constraint tree forever by pushing the same conflict forward in time. Global coupled solvers guarantee termination, but couple unrelated distractor agents and suffer combinatorial explosion.

CBS* couples only the groups involved in a detected loop.

1. **Find the first conflict.** Pop a minimum-cost node from the constraint tree. At each timestep, `FirstConflict` checks vertices before edge swaps, breaking ties by agent IDs $`i \lt j`$.
2. **Try a helpful bypass.** `ReplanAndBypass` replans one group under $`C \cup \{c\}`$. Accept it only if the group and total costs stay unchanged and the number of pairwise conflicts falls, $`F(\Pi') \lt F(\Pi)`$. Keep the original constraints $`C`$, partition $`M`$ and history $`H`$. The bypass takes priority over other nodes of equal cost.
3. **Split or merge.** If the bypass fails, `DetectJointLoop` checks the two groups for a repeated joint state. Without a loop, split the node, update the branch history and queue feasible children. With a loop, combine the groups into $`m^\ast=\mathrm{sort}(m_i\cup m_j)`$ and clear OPEN. If the merged group has no unconstrained path, return `NO_SOLUTION`. Otherwise restart from a fresh root, reusing unaffected groups’ unconstrained paths.
4. **Plan each group with joint A*.** `LowLevelSearch` serves the initial search, bypass attempts and merged groups. It tracks time until constraints expire, then searches the finite graph of joint configurations.

## Architecture

![Architecture diagram of Complete Conflict-Based Search (CBS*) showing the high-level constraint tree, helpful-bypass replanning, Algorithm 2 joint-loop detection, merge-and-restart, and Algorithm 3 two-phase joint low-level A*.](docs/architecture.svg)

## Mathematical Formulation

### Objectives

For a meta-agent $`m`$ transitioning from joint configuration $`q = (v_i)_{a_i \in m}`$ to $`q' = (v_i')_{a_i \in m}`$ with goals $`g_m = (g_i)_{a_i \in m}`$, the **Sum-of-Loss (SOL)** step cost is:

```math
\Delta_m(q, q') := \sum_{a_i \in m} \mathbf{1}\bigl[(v_i, v_i') \neq (g_i, g_i)\bigr]
```

An agent contributes zero only when both endpoints of the step are its goal. Arriving at the goal, leaving it or waiting elsewhere each cost one. The group cost $`\Delta_m`$ is zero only if every member waits at its goal.

For $`N`$ agents with paths $`\Pi=(\pi_0,\ldots,\pi_{N-1})`$, let $`t_{\mathrm{arr}}(\pi_i)`$ be the time at which agent $`i`$ reaches its goal permanently. **Sum-of-Loss** counts all steps except waits at the goal. **Sum-of-Costs** adds the permanent arrival times, and **makespan** takes the latest one.

```math
\begin{aligned}
\mathrm{SOL}(\Pi) &:= \sum_{i=0}^{N-1}\sum_{t=0}^{\lvert\pi_i\rvert-2}
    \mathbf{1}\bigl[(\pi_i[t],\pi_i[t+1])\ne(g_i,g_i)\bigr],\\
\mathrm{SOC}(\Pi) &:= \sum_{i=0}^{N-1}t_{\mathrm{arr}}(\pi_i),\\
\mathrm{Makespan}(\Pi) &:= \max_{0\le i\lt N}t_{\mathrm{arr}}(\pi_i).
\end{aligned}
```

### Structural Joint-Loop Detection (Algorithm 2)

A conflict $`\chi`$ between agents $`i \lt j`$ has a signature that omits time. A vertex conflict identifies the shared cell $`v`$. An edge swap records each agent’s directed move.

```math
\mathrm{sig}(\chi)=
\begin{cases}
(\text{vertex},i,j,v) & \text{shared cell},\\
(\text{edge},(i,u_i,v_i),(j,u_j,v_j)) & \text{edge swap}.
\end{cases}
```

For a conflict at time $`t`$, write $`\tau=H(\mathrm{sig}(\chi))`$ for the earliest split on this signature in the current branch. An unseen signature has $`\tau=+\infty`$. Only an ordinary split updates the history, setting $`H'(\mathrm{sig}(\chi))=\min(\tau,t)`$.

When $`\tau\lt t`$, `DetectJointLoop` compares the two groups’ positions at every timestep in $`[\tau,t_{\max}]`$. Each agent stays at its final position once its stored path ends.

```math
t_{\max} =
\begin{cases}
t-1 & \text{vertex conflict},\\
t & \text{edge swap}.
\end{cases}
```

```math
\begin{aligned}
\mathrm{loc}(a_i,s) &= \pi_i\bigl[\min(s,\lvert \pi_i\rvert-1)\bigr],\\
\mathrm{loc}(m,s) &= \bigl(\mathrm{loc}(a,s)\bigr)_{a\in m},\\
Q_s &= \bigl(\mathrm{loc}(m_i,s),\mathrm{loc}(m_j,s)\bigr).
\end{aligned}
```

Merge the distinct groups $`m_i`$ and $`m_j`$ if $`Q_{s_1}=Q_{s_2}`$ for some $`\tau\le s_1\lt s_2\le t_{\max}`$.

### Two-Phase Complete Joint Low-Level A* (Algorithm 3)

For group $`m`$ with constraints $`C_m`$, the horizon $`H_m`$ is the last constrained timestep, or $`-1`$ if there are no constraints.

```math
H_m=\max\bigl(\{-1\}\cup\{c.\mathrm{time}\mid c\in C_m\}\bigr)
```

**Through the horizon.** While $`t\le H_m`$, search states $`(q,t)`$. The `SafeTerminal` check prevents early termination if any member has a vertex constraint at its goal at time $`t`$ or later.

```math
\mathrm{SafeTerminal}(m,t,C)
\iff \nexists\,\langle a_i,g_i,\tau\rangle\in C_m
\ \text{with }\tau\ge t.
```

The heuristic uses the agents’ shortest distances to their own goals. Sum those distances for SOL and SOC, or take the longest distance for makespan.

```math
\begin{aligned}
h_{\mathrm{SIC}}(q) &= \sum_{a_i\in m}\mathrm{dist}(v_i,g_i),\\
h_{\mathrm{makespan}}(q) &= \max_{a_i\in m}\mathrm{dist}(v_i,g_i).
\end{aligned}
```

**Beyond the horizon.** Once $`t\gt H_m`$, `ShortestPathNoTime` searches the finite joint configuration graph $`V^{\lvert m\rvert}`$ with duplicate pruning and suffix caching. In SOL mode it uses the same step cost $`\Delta_m`$. The search can stop when no remaining node offers a better bound.

```math
c_{\mathrm{best}}\le\min_{n\in\mathrm{OPEN}}f(n)
```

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
| [docs/architecture.svg](docs/architecture.svg) | SVG diagram of the CBS* conflict loop and two-phase A* planner. |
| [tests/__init__.py](tests/__init__.py) | Test package marker for `unittest` discovery. |
| [tests/test_mapf_types.py](tests/test_mapf_types.py) | Unit tests for grid/instance validation, canonical signatures, `FirstConflict` precedence, goal clamping, SOL/SOC/makespan semantics, and `verify_solution`. |
| [tests/test_low_level.py](tests/test_low_level.py) | Unit tests for $`H_m`$, `SafeTerminal`, delayed goal constraints, Phase 2 incumbent optimality, Phase 2 completeness, caches, and cross-checks against `brute_force_joint_bfs`. |
| [tests/test_cbs_star.py](tests/test_cbs_star.py) | Unit tests for `DetectJointLoop` off-by-one rules ($`t - 1`$ vs $`t`$), goal-clamped tracking, `ReplanAndBypass` immutability and heap priority, non-loop repeated-signature invariance, unaffected-path reuse, and `PYTHONHASHSEED` determinism. |
| [tests/test_benchmarks.py](tests/test_benchmarks.py) | End-to-end verification of all 66 unsolvable instances ($`k = 2, \ldots, 12`$) and all 29 solvable grid benchmarks across SOL, SOC, and makespan. |

## Setup & Usage

Requires **Python 3.10+** with standard library only (no external packages or API keys required).

### Run the Interactive Showcase

```bash
python -m cbs_star demo
```

### Run the 6-Class Unsolvable Benchmark Sweep

```bash
python -m cbs_star bench-unsolvable --k-min 2 --k-max 12 --cbs-cap 250
```

Expected results across all 66 instances for $`k=2,\ldots,12`$
- **CBS\*** certifies `NO_SOLUTION` on **66 / 66 (100%)** instances under both `sol` (primary objective) and `soc` with at most five agents per group (`corridor_swap`: 2, `capacity_limited_passing_bay`: 3, `scalable_cycle_transposition`: 3, `localized_cycle_transposition`: 3, `star_leaf_permutation`: 4, `cycle_leaf_swap`: 5).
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
- **Helpful-bypass replanning & merging** reduce total CT expansions from **1,952** (Standard CBS, SOL) to **378** (CBS*, SOL) — over a **5×** reduction.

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
