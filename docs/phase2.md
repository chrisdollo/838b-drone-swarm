# Phase 2: Shared decentralized policy at N = 16

**Status:** first run training (seed 0, started 2026-12-03).
**Done when (plan.txt):** ≥ 95% goal coverage on the N = 16 validation set, and test results (held-out characters and shapes) recorded.

## Motivation

The first two attempts tried one policy for N = 6–24 (both archived; the second is in [archive/attempt2_dec2026/](../archive/attempt2_dec2026/README.md)). What they showed:
- At N = 6 the recipe works: 99.7% coverage on training shapes, 88.7% on unseen letters.
- From N = 12 up, a drone that sees only its 6 nearest drones and 6 nearest goals plateaus around 60–67%. With the whole swarm in view, N = 12 reached 94.5%: the limit was what drones could see, not the network or the training.
- A policy trained at one N does not transfer to another, and one policy trained on N = 6–24 reached only 62–71% at every size.

So this phase fixes the swarm at **N = 16**, lets every drone **see all 16 goals and its 8 nearest drones**, and trains on **shapes and characters** so the network sees every kind of target, holding some of each out for testing.

## Setup (decided 2026-12-03)

| Item | Decision |
| --- | --- |
| Swarm | N = 16, every batch |
| Simulator | point mass, dt 0.05 s, 100 steps (5 s), \|a\| ≤ 2 m/s² (Phase 1) |
| Policy | shared MLP, 2 × 64 SiLU, per-axis output cap a = 2 · tanh |
| Observation (82 numbers) | own velocity (2); 8 nearest drones: relative position + velocity (32); all 16 goals, nearest first: relative position (32) + taken flag, another drone within 0.2 m (16) |
| Loss | squared distance to the goal under a one-to-one Hungarian matching, recomputed every step (loss only); collision 10 (d_min 0.15 m); acceleration 0.01; jerk 0.001; stop 1; uniform over the 100 steps |
| Training | full backpropagation with temporal gradient decay 0.92 /s; Adam 3e-3 → 3e-4 cosine; batch 32; 40,000 iterations; CPU; 1 seed (0); validation every 100 iterations, best checkpoint kept; full state saved every 1,000 iterations (`--resume`) |
| Training shapes | circle, ellipse, square, rectangle, triangle, pentagon, convex polygon, spiral, polyline; random size (1–2 m), rotation and offset (±0.5 m) |
| Training characters | C D E F H K M N O Q S T U V W X Y Z 0 3 4 5 6 7 8 (25); Hershey single-stroke font, random size (half-height 1–2 m), rotation and offset |
| Batch mix | half the batches one random training shape family, half random training characters (one per scene) |
| Held out (test only) | characters **A G I J L P 1 2** (seeded: ~25% of the 24 drawable letters and 9 drawable digits; B, R, 9 need more than 16 points); shapes **heart, star, hexagon** |
| Validation | 200 fixed scenes: 100 training shapes (families cycled), 100 training characters (cycled), new draws (`data/val_n16_200.pt`) |
| Test | 115 fixed scenes: each held-out character upright, centred, half-height 1.5 m, from 5 start layouts (40), and 25 scenes of each held-out shape with random placement (75) (`data/test_n16_5x25.pt`) |
| Starts | uniform in a 4 × 4 m box, at least 0.15 m apart, at rest |

Metrics: goal coverage (one-to-one matched drone within 0.1 m), final error, collisions (drone pairs closer than 0.15 m, per step), share of scenes formed (≥ 95% coverage held to the end), time to form.

```bash
uv run python -m swarm.train --seed 0 --resume --out runs/phase2/seed0      # all settings from configs/default.yaml
uv run python -m swarm.run_report --runs phase2 --name n16 --seed 0          # figures in docs/figures/phase2/n16/
```

Code: [swarm/dataset.py](../swarm/dataset.py) (split, batches, fixed sets), [swarm/train.py](../swarm/train.py), [swarm/run_report.py](../swarm/run_report.py).

## Results

Pending.
