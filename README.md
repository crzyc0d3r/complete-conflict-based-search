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
| [use_cases/__init__.py](use_cases/__init__.py) | Registry and public exports for the three practical operational CBS* use-case workflows. |
| [use_cases/__main__.py](use_cases/__main__.py) | CLI entrypoint (`python -m use_cases`) supporting human-readable reports, `--use-case <slug>`, and `--json`. |
| [use_cases/_common.py](use_cases/_common.py) | Shared strict input validation, deterministic serialization, multi-order `PrioritizedPlanner` runner, and `verify_solution` oracle helpers. |
| [use_cases/warehouse_amr_dispatch.py](use_cases/warehouse_amr_dispatch.py) | Warehouse AMR narrow-aisle dispatch, priority-inversion resolution, blocked-bay deadlock pre-flight audit, and automated bay-reopen / core-AMR deferral remediation. |
| [use_cases/fab_oht_interchange.py](use_cases/fab_oht_interchange.py) | Semiconductor fab cleanroom OHT dual-bay interchange scheduling (distinct SOL vs. makespan Pareto trade-offs & SLA tracking), closed-loop intrabay rail gridlock certification, and SLA-slack lot-split recovery. |
| [use_cases/hospital_courier_staging.py](use_cases/hospital_courier_staging.py) | Hospital autonomous courier multi-objective (SOL/SOC/makespan) policy coordinator, `SafeTerminal` parked-dock yield, and sterile airlock minimal two-wave staging via best-first deadlock-core peeling. |
| [benchmarks/__init__.py](benchmarks/__init__.py) | Offline use-case benchmark package exports. |
| [benchmarks/bench_use_cases.py](benchmarks/bench_use_cases.py) | Offline latency, throughput, caller-safe `tracemalloc` memory, fair-baseline, and independent-oracle benchmark runner (`python -m benchmarks.bench_use_cases`). |
| [tests/test_use_cases.py](tests/test_use_cases.py) | Unit tests covering all three practical use cases, exact oracle verification, counter-lexicographic ranking and mutation sensitivity, caller-safe `tracemalloc`, strict input validation, defensive isolation, `PYTHONHASHSEED` determinism, and CLI JSON contracts. |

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

## Practical Use Cases

Beyond synthetic MAPF presets, the repository includes three standalone, domain-grounded operational workflows under [use_cases/](use_cases/__init__.py) with custom domain layouts that exercise `CBSStarSolver`, `StandardCBSSolver`, `PrioritizedPlanner`, `explain_deadlock_core`, and `verify_solution` end-to-end with reusable typed inputs:

1. **Warehouse AMR Narrow-Aisle Dispatch & Deadlock Pre-Flight Audit** ([use_cases/warehouse_amr_dispatch.py](use_cases/warehouse_amr_dispatch.py), slug: `warehouse_amr_dispatch`)
   - **Solvable narrow-aisle dispatch**: coordinates 3 AMRs across a 7-cell shelving aisle with a recessed 2-deep passing bay (`(1, 3)`–`(2, 3)`) alongside 3 varied independent parallel fulfillment aisles. `CBSStarSolver` finds the exact optimal SOL plan (`cost = 36`, utilizing both passing-bay cells across `4` visits in `41` CT expansions with `5` helpful bypasses vs. `206` expansions for `StandardCBSSolver(use_bypass=True)` — a **5.02×** expansion reduction), while `PrioritizedPlanner` solves **0 / 6** aisle priority orderings (failing on all 6).
   - **Blocked-bay deadlock audit & remediation**: evaluates a 5-cell asymmetric loading T-aisle (`2` free cells) where maintenance closed adjacent alcove `(0, 3)` leaving only north bay `(0, 2)`. `CBSStarSolver` certifies `NO_SOLUTION` via `DetectJointLoop` and `Merge-and-Restart` with `max_meta_agent_size = 3` (diagnosing `AMR-L1`, `AMR-L2`, `AMR-L3` by domain ID and keeping all 3 parallel fulfillment aisles uncoupled), while `StandardCBSSolver(use_bypass=True)` hits `NODE_LIMIT` at `250` expansions. Both automated remediations — scanning `blocked_bays` to reopen `(0, 3)` (`SOL = 25`) and scanning deadlock-core AMRs ranked by `(priority, amr_id)` descending to defer `AMR-L3` (`SOL = 24`) — produce independently verified optimal `SOLVED` plans.

2. **Semiconductor Fab OHT Closed-Loop & Tool-Spur Interchange Scheduler** ([use_cases/fab_oht_interchange.py](use_cases/fab_oht_interchange.py), slug: `fab_oht_interchange`)
   - **Dual-bay interchange Pareto SOL vs. makespan trade-off**: schedules 5 cleanroom Overhead Hoist Transport (OHT) wafer-FOUP transfers across a single-connected 6×9 dual-bay rail interchange (`upper_litho_loop` + `lower_metrology_bay` + tool spur, validated against `FabRailLayout.bay_zones`). `SOL` and `MAKESPAN` yield genuinely distinct Pareto-optimal schedules: `SOL` minimizes total OHT steps (`sol = 24`, `makespan = 9`, `2` bypasses, `4 / 5` SLAs met as `OHT-02` dips into `(1, 2)` and `OHT-01` misses its tight 8-step lithography SLA by 1 step), while `MAKESPAN` yields `OHT-02` south into the central interbay bridge `(3, 4)` (`makespan = 8`, `sol = 26`, `4` bypasses) so `OHT-01` clears row 2 in 8 steps and meets **5 / 5** FOUP cycle-time SLAs. Across both objectives, CBS* matches `StandardCBSSolver(use_bypass=True)` exact optimal costs while cutting combined CT expansions from `551` to `179` (**3.08×** fewer expansions, driven primarily by CBS* merge-and-restart alongside `2` SOL + `4` makespan helpful bypasses accepted).
   - **Closed-loop intrabay rail gridlock audit & SLA-slack lot-split recovery**: certifies `NO_SOLUTION` on a 10-cell closed-loop intrabay OHT monorail (`max_meta_agent_size = 3`, isolating `OHT-S1`, `OHT-S2`, `OHT-S3`) without coupling any of 3 staggered independent 2×2 background tool-bay loops, contrasts against `StandardCBSSolver(use_bypass=True)` hitting `NODE_LIMIT` at `250` expansions, and defers the core lot with the highest true unconstrained SLA slack (`sla_steps - dist_to_goal`: `OHT-S3` / `LOT-203` transferring `(2, 2) -> (2, 1)` with `10 - 1 = 9` > `11 - 3 = 8`) into a verified `SOLVED` schedule (`SOL = 16`).

3. **Hospital Autonomous Courier Multi-Objective & Airlock Staging Coordinator** ([use_cases/hospital_courier_staging.py](use_cases/hospital_courier_staging.py), slug: `hospital_courier_staging`)
   - **Strict 3-way multi-objective separation**: optimizes the same 5-courier two-wing hospital floor under all three CBS* objectives, proving strict policy trade-offs — `SOL` minimizes active steps (**24** vs. 26/25), `SOC` minimizes sum of permanent arrivals (**26** vs. 28/29), and `MAKESPAN` minimizes worst-case STAT completion (**7** vs. 8/10) — all matching `StandardCBSSolver(use_bypass=True)` exact optimal costs.
   - **`SafeTerminal` parked-dock yield**: coordinates an ICU corridor where a parked pharmacy courier (`CR-DOCK-01`) performs **2** `SafeTerminal` dock step-offs into an alcove so opposing STAT couriers can pass (`SOL = 18`, `SOC = 23`; `29` vs. `136` CBS+Bypass expansions on SOL; default-order `PrioritizedPlanner` fails, solving `1 / 6` orders).
   - **T-shaped sterile airlock deadlock & minimal two-wave staging**: certifies `NO_SOLUTION` on an over-subscribed T-shaped sterile airlock with a 2-cell east decontamination vestibule (`max_meta_agent_size = 3`, isolating `CR-AIR-E`, `CR-AIR-S`, `CR-AIR-V` while keeping 3 varied independent ward corridors uncoupled) and runs best-first deadlock-core hitting-set peeling (ordered by Wave 2 cardinality, fewest STAT deferrals, and sorted courier IDs) to synthesize a verified two-wave schedule holding back only the single non-STAT airlock courier (`CR-AIR-E`) for Wave 2 while keeping all 3 STAT airlock couriers and all 3 ward wings (`6` couriers total) in Wave 1 (under the operational assumption that Wave 2 begins after all Wave 1 couriers finish and vacate the airlock).

Run all practical use cases (human-readable or deterministic JSON):

```bash
python -m use_cases
python -m use_cases --json
python -m use_cases --use-case warehouse_amr_dispatch --json
```

## Benchmarks

Run the offline practical use-case benchmark suite (`--runs 20 --seed 42 --warmup 2` by default):

```bash
python -m benchmarks.bench_use_cases --runs 20 --seed 42
python -m benchmarks.bench_use_cases --json --runs 20 --seed 42
```

Each benchmark measures:
- **End-to-end CBS\* operational workflow** latency (`time.perf_counter()` mean/p50/p95, throughput, and GC-stabilized caller-safe `tracemalloc` peak memory).
- **Apples-to-apples solvable comparison** over the same full `--runs` and `--warmup` iterations on the exact same prebuilt solvable `MAPFInstance`(s), comparing `CBSStarSolver(use_bypass=True, cap=1000)` directly against `StandardCBSSolver(use_bypass=True, cap=1000)` (including symmetric solvable `cbs_star_solvable_peak_memory_kb` vs. `baseline_peak_memory_kb`) plus a `StandardCBSSolver(use_bypass=False)` ablation. On `hospital_courier_staging`, the symmetric solvable suite covers the 3 multi-objective solves (`SOL`/`SOC`/`makespan`) plus `dock_yield` (`SOL`) and intentionally excludes `dock_yield` (`SOC`) because `StandardCBSSolver(use_bypass=True, cap=1000)` hits `NODE_LIMIT` on `dock_yield` `SOC` (omitting it prevents mixing cap spin-time into solvable speedups; `dock_yield` `SOC` is still solved and oracle-verified in the end-to-end workflow).
- **Separate deadlock certification comparison** (`CBSStarSolver` time-to-certify `NO_SOLUTION` vs. `StandardCBSSolver(use_bypass=True, cap=250)` hitting `NODE_LIMIT`, measured over `min(runs, 5)` repetitions with `min(warmup, 1)` warmup) and seeded 6-order `PrioritizedPlanner` sweeps.
- **Independent oracle verification**: every returned trajectory, baseline reference plan, remediation, lot-split, two-wave fleet partition (non-empty, duplicate-free, pairwise disjoint, full-fleet union), and `meta_partition` singleton isolation is re-verified directly from decoded coordinates via `verify_solution`, `first_conflict`, and `evaluate_solution_cost`.

Measured offline results (`python -B -W error -m benchmarks.bench_use_cases --json --runs 20 --seed 42`, deterministic quality metrics, pure Python stdlib; wall-clock timings vary by host CPU):

| Use Case | Workflow Mean / p50 / p95 (ms) | Throughput (ops/s) | Peak Mem (KB) | Solvable CBS\* vs. CBS+Bypass (ms) | Solvable Expansion & Deadlock Audit Highlights |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `warehouse_amr_dispatch` | 25.87 / 25.79 / 26.37 | 38.7 | 320.8 | 16.28 vs. 34.30 (**2.11× faster**; 2.04× vs. no-bypass) | Exact optimal SOL (`36`, `41` vs. `206` CBS+Bypass exp — **5.02×** fewer; solvable mem `303.4` vs. `373.2 KB`); Prioritized solves `0/6`; deadlock certified in `6.23 ms` (`max_meta=3`, 3 distractor aisles isolated) while CBS+Bypass hits `NODE_LIMIT`; `2/2` remediations verified. |
| `fab_oht_interchange` | 49.84 / 49.57 / 51.20 | 20.1 | 440.6 | 26.03 vs. 61.15 (**2.35× faster**; 2.27× vs. no-bypass) | Distinct Pareto SOL (`24`, `ms=9`, `2` bypasses, `4/5` SLAs) & makespan (`8`, `sol=26`, `4` bypasses, `5/5` SLAs), `179` vs. `551` CBS+Bypass exp (**3.08×** fewer; solvable mem `294.7` vs. `467.2 KB`); closed-loop rail certified in `19.71 ms` (`max_meta=3`, 3 bg bays isolated) while CBS+Bypass hits `NODE_LIMIT`; SLA-slack lot-split verified. |
| `hospital_courier_staging` | 60.39 / 60.22 / 61.81 | 16.6 | 670.5 | 16.40 vs. 24.95 (**1.52× faster**; 1.60× vs. no-bypass) | All 3 objectives strictly separated & optimal (`SOL=24`, `SOC=26`, `MS=7`), `2` `SafeTerminal` dock step-offs (`SOL=18`, `SOC=23`; `29` vs. `136` CBS+Bypass exp on `dock_yield` SOL; `50` vs. `162` combined across the 4-solve solvable suite — **3.24×** fewer; solvable mem `322.2` vs. `316.9 KB`; default Prioritized fails); T-airlock certified in `24.80 ms` (`max_meta=3`, 3 wards isolated) + full-fleet disjoint two-wave staging (`6` + `1`) verified while CBS+Bypass hits `NODE_LIMIT`. |

## Running the Test Suite

```bash
python -B -m unittest discover -s tests -v
```
