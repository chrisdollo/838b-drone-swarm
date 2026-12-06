# Phase 2: Shared decentralized policy at N = 16

**Status:** run 1 (8 nearest drones) done: 69.2% validation, short of the target. Run 2 (full view, all 15 drones, diagnostic) done: 91.7% validation, 89.8% test, still short of 95%.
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

### Run 1: 8 nearest drones + all 16 goals (seed 0, 40,000 iterations, 1.9 h CPU)

Best checkpoint at iteration 35,300. Figures: [docs/figures/phase2/n16/](figures/phase2/n16/).

| Set | Coverage | Final error | Collisions | Formed | Time to form |
| --- | --- | --- | --- | --- | --- |
| Validation (200 scenes) | **69.2%** | 0.085 m | 25.3 | 15.5% | 4.35 s |
| Test, all (115 scenes) | 66.4% | 0.093 m | 32.5 | 9.6% | 4.00 s |
| Test, held-out characters (40) | 81.3% | 0.064 m | 68.1 | 12.5% | 3.95 s |
| Test, held-out shapes (75) | 58.4% | 0.108 m | 13.4 | 8.0% | 4.00 s |

Per held-out item: L 89%, 2 85%, 1 84%, P 83%, A 79%, I 79%, J 78%, G 75%; star 64%, heart 58%, hexagon 54%.

- **Far below the 95% target.** The best validation coverage was 62% from iteration 9,800 to 20,000, and rose to 69% only once the learning rate had decayed. Until then, readings swung between 14% and 62%.
- **Shapes and characters are equally hard** on validation (66.5% vs 65.7% at iteration ~20k). Even a circle reached only 66%. So the type of target is not the limit.
- **It lands in the same 62–69% band as every partial-view run in the archive.** At N = 12, seeing 6 of 11 drones gave 66.8% and seeing all 11 gave 94.5%. Seeing all goals is not enough. A drone also has to see the drones heading for those goals; otherwise two drones go for the same goal without knowing it.
- Held-out characters (upright, centred, the test placement) scored higher than held-out shapes. The test shapes are closed outlines with random placement, like the weakest training families (square 54%, triangle 52%).

![](figures/phase2/n16/loss_history.png)

| Validation | | Test best | Test worst |
| --- | --- | --- | --- |
| ![](figures/phase2/n16/val_circle.gif) | ![](figures/phase2/n16/val_C.gif) | ![](figures/phase2/n16/test_best_L.gif) | ![](figures/phase2/n16/test_worst_hexagon.gif) |

### Run 2: full view, all 15 drones + all 16 goals (diagnostic, decided 2026-12-03)

Same as run 1 except `policy.k_neighbors=15`, so each drone sees the whole swarm (110 inputs): `--out runs/phase2_full/seed0 --set policy.k_neighbors=15`. It tests whether the limited drone view is what caps run 1.

Best checkpoint at iteration 37,200 (seed 0, 40,000 iterations, about 2 h of CPU time). Figures: [docs/figures/phase2/n16_full/](figures/phase2/n16_full/).

| Set | Coverage | Final error | Collisions | Formed | Time to form |
| --- | --- | --- | --- | --- | --- |
| Validation (200 scenes) | **91.7%** (run 1: 69.2%) | 0.045 m | 29.8 | 63.0% | 3.95 s |
| Test, all (115 scenes) | 89.8% (66.4%) | 0.047 m | 36.3 | 60.0% | 3.90 s |
| Test, held-out characters (40) | 94.2% (81.3%) | 0.033 m | 77.9 | 62.5% | 3.75 s |
| Test, held-out shapes (75) | 87.4% (58.4%) | 0.054 m | 14.1 | 58.7% | 4.00 s |

Per held-out item: L 100%, J 99%, P 98%, A 96%, 1 94%, 2 91%, I 89%, G 88%; hexagon 95%, heart 85%, star 82%.

- **The drone view was the limit.** Seeing all 15 drones instead of the 8 nearest raised validation from 69% to 92%, test from 66% to 90%, and formed scenes from 16% to 63%. Everything else was identical.
- **It is still below the 95% target.** Best validation by iteration: 80.1% at 10k, 89.6% at 20k, 91.0% at 30k, 91.7% at 37.2k. It was still unstable at mid-run, with drops to 57% at 14k and 26k.
- **The held-out items generalize well.** The held-out characters (94%) are close to validation, and hexagon reaches 95%. Star (82%) and heart (85%) are the hardest: they have concave parts and sharp tips.
- **Collisions did not drop.** There are 30 close pairs per step on validation, and 78 on the held-out characters, where narrow glyphs put goals close together.
- **This run is not decentralized in the strict sense.** Every drone sees the whole swarm, so the result is an upper bound on what a fully local policy can reach.

| Validation | | Test best | Test worst |
| --- | --- | --- | --- |
| ![](figures/phase2/n16_full/val_circle.gif) | ![](figures/phase2/n16_full/val_C.gif) | ![](figures/phase2/n16_full/test_best_P.gif) | ![](figures/phase2/n16_full/test_worst_star.gif) |

![](figures/phase2/n16_full/loss_history.png)

### Flying 10 s instead of 5 s (no retraining)

Both policies were trained on 5 s flights. Here the same best checkpoints fly the same validation and test scenes for 200 steps (10 s), with metrics taken at 5 s and at 10 s of the same flight (`docs/figures/phase2/test_5s_vs_10s.json`).

| Policy | Set | Coverage 5 s → 10 s | Formed 5 s → 10 s | Final error 5 s → 10 s | Collisions 5 s → 10 s |
| --- | --- | --- | --- | --- | --- |
| Full view | validation | 91.7% → **96.6%** | 63% → 84% | 0.045 → 0.031 m | 30 → 43 |
| Full view | test, held-out characters | 94.2% → **98.3%** | 63% → 83% | 0.033 → 0.024 m | 78 → 132 |
| Full view | test, held-out shapes | 87.4% → **95.7%** | 59% → 80% | 0.054 → 0.036 m | 14 → 15 |
| 8 nearest | validation | 69.2% → 86.0% | 16% → 46% | 0.085 → 0.061 m | 25 → 32 |
| 8 nearest | test, held-out characters | 81.2% → 90.3% | 13% → 48% | 0.064 → 0.047 m | 68 → 135 |
| 8 nearest | test, held-out shapes | 58.4% → 80.7% | 8% → 35% | 0.108 → 0.073 m | 13 → 16 |

- **Many drones are still on their way at 5 s.** Given more time they finish, and the full-view policy clears 95% on validation and on both test groups.
- **The 8-nearest policy gains the most** (+17 points on validation). Part of its gap is slower assignment rather than wrong assignment.
- **Collisions rise on characters.** Collisions are counted per step, so they also grow with the extra steps. Drones settled on closely spaced glyph goals sit near each other for the whole extra 5 s.
- The 95% target was set for 5 s flights. Judging at 10 s would change the success criterion.
