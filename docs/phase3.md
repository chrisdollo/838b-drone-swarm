# Phase 3: Baselines

**Status:** classical baselines done (2026-12-06); PPO written and tested, not trained yet.
**Done when (plan.txt):** one metrics table compares all methods.

## Motivation

The Phase 2 policy forms shapes without anyone assigning goals. The baselines show what that is worth:
- **Hungarian + PD** is the upper reference. A central planner tells every drone its goal, and a tuned feedback law flies it there.
- **Boids** is the hand-designed alternative with the same information as the policy: decentralized rules on the same observation.
- **PPO** trains the same network on the same objective with reinforcement learning instead of backpropagation through the simulator. It tests the "why differentiable" claim.

## Setup (decided 2026-12-06)

| Method | Details | Tuning |
| --- | --- | --- |
| Hungarian + PD | `a = kp (g − p) − kd v`, capped at 2 m/s². Goals matched (Hungarian, minimum total squared distance) once at the start, or again at every step. | kp, kd: 10 × 10 log grid (kp 0.5–8, kd 0.5–6) on validation |
| Boids + goal | Reynolds steering (desired − own velocity): separation (neighbours < 0.3 m, weighted 1/distance), alignment and cohesion (< 0.6 m), arrive at the nearest goal not taken (slowing inside 0.5 m). Sees exactly the policy's observation: all 15 drones, all 16 goals, taken flags. | separation {0.5, 1.5, 3}, alignment {0, 0.5, 1}, cohesion {0, 0.5, 1}, goal {1, 2}, max speed {0.5, 1, 2}: 162 settings on validation |
| PPO | The policy's network and observation as a shared actor (Gaussian on the pre-tanh output, learned std). A centralized critic (mean over drones of each drone's view, plus time) is used in training only. Team reward = minus the per-step Phase 2 loss, so the rewards sum to −T × the policy's loss. γ 0.99, GAE λ 0.95, clip 0.2, 4 epochs × 4 minibatches, 32 scenes per iteration. | none (standard values) |

Selection on validation: highest coverage, then fewest collisions, then fastest median time to form. All methods fly 10 s on the Phase 2 sets (200 validation, 115 test scenes).

Metrics:
- The Phase 2 metrics: coverage, formed, time to form, collisions (pair-steps < 0.15 m), contact (scenes with some pair ever < 0.10 m) and the median closest pair.
- Effort: mean |a|² per drone and step.

PPO training budget: until validation coverage gains less than 0.5 points over 640,000 flights, or at most 6.4M flights (5× the policy's 1.28M). One flight is one 10 s scene; the policy trained on 40,000 × 32 = 1.28M.

```bash
uv run python -m swarm.baselines                                        # grids + table, docs/figures/phase3/results.json
uv run python -m swarm.ppo --seed 0 --resume --out runs/phase3_ppo/seed0   # or: sbatch slurm/ppo.sbatch on the cluster
```

Code: [swarm/baselines.py](../swarm/baselines.py), [swarm/ppo.py](../swarm/ppo.py).

## Results

### Classical baselines (2026-12-06)

Chosen settings:
- **Hungarian + PD:** kp 0.50, kd 1.14 for both variants. Every PD setting in the grid reached 100% coverage, so the collision tie-break picked the gentlest gains.
- **Boids:** separation 1.5, alignment 0, cohesion 0, goal 2, max speed 1 m/s. That is no flocking at all, and the goal weight is at the edge of the grid.

Test set (115 scenes, 10 s):

| Method | Coverage | Formed | Time to form | Collisions | Contact | Closest pair (median) | Effort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hungarian (start) + PD | 100.0% | 100% | 4.75 s | 0.7 | 0% | 22.5 cm | 0.01 |
| Hungarian (every step) + PD | 100.0% | 100% | 4.75 s | 0.7 | 0% | 22.5 cm | 0.01 |
| Boids, tuned | 95.1% | 87% | 6.47 s | 1.6 | 4% | 17.2 cm | 0.38 |
| **Phase 2 policy** | **99.9%** | **99%** | **3.70 s** | 22.2 | 55% | 8.6 cm | 0.26 |

By test subset (coverage / formed / contact):

| Method | Held-out characters (40) | Held-out shapes (75) |
| --- | --- | --- |
| Hungarian + PD (either) | 100% / 100% / 0% | 100% / 100% / 0% |
| Boids, tuned | 86.7% / 72% / 8% | 99.5% / 95% / 3% |
| Phase 2 policy | 100% / 100% / 70% | 99.9% / 99% / 47% |

Validation: Hungarian + PD 100%, Boids 97.2% (86% formed, contact 4%), policy 99.6% (96% formed, contact 50%).

- **The central planner is perfect and gentle.** It reaches 100% coverage with almost no close pairs and 1/25 of the policy's effort. Re-matching every step changes nothing: with a minimum-squared-distance matching and straight paths, the matching never changes.
- **Tuned Boids is a strong decentralized baseline.** It reaches 95.1% on the test set and almost never gets two drones within 10 cm. The textbook values reached only 44% at N = 6 in attempt 2; the tuning turned flocking off. It is weakest on held-out characters (87%), where goals are close together and the taken flags make drones displace each other.
- **The policy forms faster and more completely than Boids**: 99% of scenes formed vs 87%, in 3.7 s vs 6.5 s, and 100% vs 87% on characters. But it flies much closer to its neighbours: contact in 55% of scenes, against 4% for Boids and 0% for the planner. Collisions remain the policy's weak point (open decision 3 in plan.txt).

![](figures/phase3/comparison_test.png)

The same test scene flown by all three methods, same start positions. A red ring marks a drone that is within 10 cm of another at that moment.
- **Held-out character 'L':** test scene 22, chosen as the character scene where Boids' coverage (87.5%) is closest to its mean on held-out characters, so it is a typical scene, not the worst. The policy forms first but brushes two drones together early on. At the bottom of the L, two Boids drones keep displacing each other and leave goals empty. The planner flies straight, non-crossing paths.
- **Held-out shape 'star':** test scene 65, the first star scene. All three reach 100%. The policy is fastest, with a brief contact at 2.2 s.

![](figures/phase3/side_L.gif)

![](figures/phase3/side_star.gif)

Figures: `uv run python scripts/phase3_figures.py` ([scripts/phase3_figures.py](../scripts/phase3_figures.py)), after `swarm.baselines`.

### PPO

Not trained yet.
