# Phase 3: Baselines

**Status:** first comparison at N = 6 done (2026-12-02); PPO deferred
**Done when (plan.txt):** one metrics table compares all methods.

## Motivation

Phase 2 trained a shared, decentralized policy that forms shapes at N = 6: 99.7 ± 0.3% goal coverage on validation shapes and 88.7 ± 3.2% on unseen glyphs (3 seeds). Those numbers mean little on their own. Phase 3 puts them next to standard ways of solving the same task, flown in the same simulator and scored with the same metrics:

- **Hungarian assignment + PD controller (classical).** Assign every drone a goal centrally, then fly to it with a hand-tuned feedback law. This is the natural upper reference: it has information the policy doesn't have (a central assignment).
- **Reynolds-style rules + goal attraction (hand-designed).** A decentralized rule set using the same local information as the policy. This shows what hand-written local rules achieve without learning.
- **(Optional) PPO with the same policy network (RL).** Same network and observations, trained by reinforcement learning instead of backpropagation through the simulator. This isolates the effect of the training method.

The question: how close does the learned decentralized policy get to the centralized classical controller, and how much better is it than hand-written local rules?

## Setup

### Decisions (agreed 2026-12-02)

| Item | Decision |
| --- | --- |
| Hungarian + PD | `a = kp (g − p) − kd v`, capped at 2 m/s² by the simulator. **Two rows:** goals matched once on the start positions, and re-matched on the current positions every step. Matching = Hungarian, minimum total squared distance. |
| PD gains | 10 × 10 log-spaced grid, kp 0.5–8, kd 0.5–6, scored on validation. Best = highest coverage, then fewest collisions, then **fastest median time to form** (28 of 100 pairs tie at 100% coverage and 0 collisions; picked: kp 5.88, kd 3.45). |
| Boids + goal | full Reynolds rules + goal arrival, **hand-set textbook values** (no tuning): each rule's steering = desired velocity − own velocity; max speed 1 m/s; separation 1.5 (neighbours < 0.3 m, weighted 1/distance); alignment 1.0 and cohesion 1.0 (neighbours < 0.6 m); arrive 1.0 toward the nearest goal not taken, slowing linearly inside 0.5 m. Weighted sum capped at 2 m/s². |
| Boids sensing | **exactly the policy's observation**: 6 nearest drones (relative position and velocity), 6 nearest goals, the same 0.2 m taken flags |
| PPO | skipped for now; decide after the classical baselines |
| Policy row | the 3 Phase 2 seeds (best checkpoints), mean ± std |

All methods use:
- the Phase 1 simulator (plain point mass, semi-implicit Euler, dt = 0.05 s, 100 steps, acceleration capped at 2 m/s²);
- the Phase 2 fixed sets at N = 6: validation (50 geometric scenes) and test (30 glyphs × 5 start layouts = 150 scenes);
- the Phase 2 metrics: goal coverage (one-to-one within 0.1 m), final error, collisions (pair-steps under 0.15 m), share formed, time to form.

Extra metric: **effort** = mean |a|² over drones and steps.

Code: [swarm/baselines.py](../swarm/baselines.py) (`uv run python -m swarm.baselines`, writes `runs/phase3/results.json`) · Notebook: [notebooks/phase3.ipynb](../notebooks/phase3.ipynb)

## Results

### Comparison at N = 6

**Validation (50 geometric scenes)**

| Method | Coverage | Final error | Collisions | Formed | Time to form | Effort |
| --- | --- | --- | --- | --- | --- | --- |
| Hungarian (start) + PD | 100.0% | 0.000 m | 0.0 | 100% | 1.68 s | 0.67 |
| Hungarian (every step) + PD | 100.0% | 0.000 m | 0.0 | 100% | 1.68 s | 0.67 |
| Boids + goal | 44.3% | 0.208 m | 0.0 | 2% | 4.20 s | 0.54 |
| Learned policy (3 seeds) | 99.7 ± 0.3% | 0.029 ± 0.002 m | 0.3 ± 0.2 | 98.0 ± 1.6% | 3.11 ± 0.04 s | 0.75 |

**Test (30 glyphs × 5 start layouts = 150 scenes)**

| Method | Coverage | Final error | Collisions | Formed | Time to form | Effort |
| --- | --- | --- | --- | --- | --- | --- |
| Hungarian (start) + PD | 100.0% | 0.000 m | 0.0 | 100% | 1.65 s | 0.62 |
| Hungarian (every step) + PD | 100.0% | 0.000 m | 0.0 | 100% | 1.65 s | 0.62 |
| Boids + goal | 37.2% | 0.218 m | 0.0 | 0.7% | 3.90 s | 0.59 |
| Learned policy (3 seeds) | 88.7 ± 3.2% | 0.061 ± 0.011 m | 0.8 ± 0.3 | 74.4 ± 6.9% | 3.21 ± 0.10 s | 0.66 |

### What it shows

- **Centralized Hungarian + PD is perfect at N = 6** and forms about twice as fast as the policy (1.7 s vs 3.1 s). With 6 drones in a 4 × 4 m box, straight-line paths to a minimum-squared-distance matching never cross, so a tuned PD law has nothing left to solve. Re-matching every step changes nothing here: the matching never changes along those straight paths.
- **The learned policy gets close without being told its goal**: 99.7% on training shapes and 88.7% on unseen glyphs, using only local information, with almost no collisions.
- **Textbook boids fail at formation** (44% / 37%), for two reasons (checked on validation): (1) **goal conflicts**: at the end, 30% of drones share their nearest goal with another drone; the taken flag sends a drone away from a goal as soon as another is within 0.2 m, so pairs keep displacing each other and are still moving at 0.17 m/s at 5 s; (2) **cohesion and alignment** pull drones toward their neighbours (median nearest-neighbour distance at the end 0.30 m, the separation radius). Turning alignment and cohesion off (diagnostic only, not a reported row) raises validation coverage from 44% to 70%; the remaining 30 points are lost to goal conflicts. Boids never collide.
- The fair comparison for "decentralized, same sensing" is policy vs boids; Hungarian + PD is the centralized upper reference, and its advantage is the assignment, not the controller.

### Same scenes, three methods

Each line is one drone's path (x = start, red dot = end, open circle = goal). Rows: a validation pentagon, test glyph 'A', and the policy's hardest glyph 'I' (this start layout happens to be one it solves).

![Paths of the three methods on the same scenes](figures/phase3/compare_paths.png)

- **Hungarian + PD:** straight lines, every drone told its goal; done in 1.5–1.8 s.
- **Boids + goal:** drones drift toward each other (cohesion) and fight over the same goals; on 'I' five drones bunch around the top two goals, the three goals below them stay empty, and only 1 of 6 is covered.
- **Learned policy:** curved paths, no assigned goals; drones sort themselves out on the way (the red drone on 'I' loops round to the free goal in the middle). Slower than PD (2.5 s on the pentagon and 'A', 4.7 s on 'I').

### Flights (real time, 5 s)

| | Hungarian + PD | Boids + goal | Learned policy |
| --- | --- | --- | --- |
| 'A' | ![](figures/phase3/hungarian_pd_A.gif) | ![](figures/phase3/boids_A.gif) | ![](figures/phase3/policy_A.gif) |
| 'I' | ![](figures/phase3/hungarian_pd_I.gif) | ![](figures/phase3/boids_I.gif) | ![](figures/phase3/policy_I.gif) |

### PD gain search

![PD grid: validation coverage and time to form](figures/phase3/pd_grid.png)

**Open:** the same table at N = 12–24 once Phase 2 covers them (that is where centralized matching and straight paths should start to cause crossings and collisions); PPO.

