# Phase 1: Differentiable simulator

**Status:** done (2026-12-01)
**Done when:** gradients flow through a full rollout, and gradient descent through the simulator gets the drones to their goals. ✅

Code: [swarm/sim.py](../swarm/sim.py), [swarm/viz.py](../swarm/viz.py) · Tests: [tests/test_sim.py](../tests/test_sim.py) · Notebook: [notebooks/phase1.ipynb](../notebooks/phase1.ipynb) · Settings: [configs/default.yaml](../configs/default.yaml) (`sim:`)

## Motivation

The project trains the drones by backpropagating a loss through the flight. Before adding any network, Phase 1 answers one question: **does differentiable programming work to get the drones to their goals?** If gradient descent through the simulator can't fly drones onto a shape when it controls every command directly, a policy trained the same way won't either.

The test also compares how the goals are handed out, which the later phases depend on: a fixed assignment set at the start, or a loss that lets the drones work out who goes where (Chamfer, energy distance, Hungarian matching).

## Setup

**Decisions** (agreed 2026-12-01):

| Choice | Decision |
| --- | --- |
| Physics | Plain Newtonian point mass, no drag, no lag |
| Integrator | Semi-implicit Euler |
| Acceleration cap | In the simulator, 2 m/s² |
| Losses compared | Fixed goals, Chamfer, energy distance, Hungarian matching inside the loss |
| Animations | GIFs of the final flights |

**Simulator** (`dt` = 0.05 s, 100 steps = 5 s), per drone:

```
a       = u * min(1, a_max / |u|)     command capped at a_max = 2 m/s²
v_{t+1} = v_t + dt * a
p_{t+1} = p_t + dt * v_{t+1}
```

The gradients are checked in [tests/test_sim.py](../tests/test_sim.py) (3 tests, all passing):
- autograd matches the exact gradient at all 100 steps;
- it matches finite differences with the cap active;
- the gradient reaches the first command of a full rollout.

**Experiment.** No network. The 100 × 12 acceleration commands of one scene are optimized directly with Adam (learning rate 0.1 → 0.001, cosine, 300 iterations). The goal is for 12 drones starting at random positions in a 4 × 4 m box to end on 12 points of a circle (radius 1.5 m) and stop. The four runs differ only in the position term on the final positions:

| Run | Position term | Who decides which drone goes where |
| --- | --- | --- |
| **A. Fixed goals** | squared distance from drone *i* to goal *i* | assigned once at the start |
| **B. Chamfer** | each drone to its nearest goal + each goal to its nearest drone (squared) | nobody; no one-to-one rule |
| **C. Energy distance** | `2·mean\|p − g\| − mean\|p − p'\| − mean\|g − g'\|` | the loss, by comparing the two point sets; the middle term pushes drones apart |
| **D. Hungarian matching** | squared distance to the matched goal | a one-to-one assignment recomputed every iteration, used only inside the loss |

All four also penalize the final speed (so the drones stop) and a small effort term (1e-3 · mean |a|²). The runs are done on one scene for the figure and GIFs, and on 10 random scenes for coverage. "Covered" means a goal has a drone within 5 cm.

## Results

**One scene:**

| | A. Fixed goals | B. Chamfer | C. Energy distance | D. Hungarian matching |
| --- | --- | --- | --- | --- |
| Loss, start → end | 5.66 → 1.5e-4 | 1.07 → 0.067 | 0.18 → 2.9e-4 | 0.89 → 5.2e-5 |
| Goals covered | **12 / 12** | **8 / 12** | **12 / 12** | **12 / 12** |
| Drone to nearest goal, mean / max | 0.1 / 0.1 mm | 43 / 259 mm | 1.8 / 3.8 mm | 0.0 / 0.1 mm |
| Final speed, max | 0.2 mm/s | 0.2 mm/s | 1.3 mm/s | 0.1 mm/s |
| Total path length, 12 drones | 26.4 m | 19.7 m | **11.8 m** | 15.6 m |

![toy optimization](figures/phase1/toy_optimization.png)

| A. Fixed goals | B. Chamfer |
| --- | --- |
| ![](figures/phase1/toy_fixed_goals_flight.gif) | ![](figures/phase1/toy_chamfer_flight.gif) |
| **C. Energy distance** | **D. Hungarian matching** |
| ![](figures/phase1/toy_energy_distance_flight.gif) | ![](figures/phase1/toy_hungarian_matching_flight.gif) |

**10 random scenes** (scene 1 is the one above):

| | Mean goals covered | Scenes with 12/12 |
| --- | --- | --- |
| A. Fixed goals | 12.0 / 12 | 10 / 10 |
| B. Chamfer | 9.4 / 12 | 2 / 10 |
| C. Energy distance | 12.0 / 12 | 10 / 10 |
| D. Hungarian matching | 12.0 / 12 | 10 / 10 |

**What this shows.**
- **Differentiable programming works.** Gradient descent through the 100-step simulator flies every drone onto an assigned goal and stops it there (A).
- **When the drones choose their own goals, the loss decides the outcome.**
  - *Chamfer* (B) has no one-to-one rule. It gets stuck with drones sharing a goal and others sitting between goals: 9.4 of 12 goals on average.
  - *Energy distance* (C) fills every goal in every scene with the shortest flights, and needs no assignment step. Its loss was still falling at 300 iterations, so its drones end a few mm off their goals.
  - *Hungarian matching* (D) fills every goal and is the most precise. It needs a central assignment each iteration, which is fine inside a training loss but isn't something a drone would know when flying on its own.
- **For Phase 3:** the plan lists "Chamfer or energy distance" as the shape term. These results favour energy distance (or matching) over Chamfer.
