# Phase 2: Shared decentralized policy at N = 16

**Status:** ✅ completed 2026-12-06. Validation coverage is 99.6% and test coverage 99.9% (10 s flights), against a target of 95%.
**Done when (plan.txt):** ≥ 95% goal coverage on the N = 16 validation set, and test results (held-out characters and shapes) recorded.

This file describes the chosen policy only. The runs that led to it, including the earlier version of this file, are in [archive/attempt3_dec2026/](../archive/attempt3_dec2026/README.md). Every variation tried since the project started is listed in [process.txt](process.txt).

## Motivation

Earlier attempts (archived) found three limits, and the final setup answers each one:
- **What a drone sees.** No drone is assigned a goal, so a drone has to see the drones competing for the same goal. With the 8 nearest drones, coverage stalled at 69%. With all 15 other drones, it reached 92% on 5 s flights.
- **Flight length.** At 5 s many drones were still on their way. The same policy flown 10 s reached 96.6%, so the policy is now trained and judged on 10 s flights.
- **Collisions.** With collision weight 10, two drones came closer than 0.10 m in 55–74% of scenes. A weight of 100 more than halves the close pair-steps, and coverage doesn't drop. A barrier penalty and a weight ramp were also tried; they either cost too much coverage or were stopped early (see the comparison below).

## Setup

| Item | Decision |
| --- | --- |
| Swarm | N = 16, every batch |
| Simulator | point mass, dt 0.05 s, **200 steps (10 s)**, \|a\| ≤ 2 m/s² (Phase 1) |
| Policy | shared MLP, 2 × 64 SiLU, per-axis output cap a = 2 · tanh |
| Observation (110 numbers) | own velocity (2); **all 15 other drones**, nearest first: relative position + velocity (60); all 16 goals, nearest first: relative position (32) + taken flag, another drone within 0.2 m (16) |
| Loss | squared distance to the goal under a one-to-one Hungarian matching, recomputed every step (loss only); **collision 100** (squared, d_min 0.15 m); acceleration 0.01; jerk 0.001; stop 1; uniform over the 200 steps |
| Training | full backpropagation with temporal gradient decay 0.92 /s; **gradient-norm clip 1.0**; Adam 3e-3 → 3e-4 cosine; batch 32; 40,000 iterations; seed 0; validation every 100 iterations |
| Checkpoint | the final one (iteration 40,000), saved as `best.pt`. The highest-validation checkpoint (iteration 29,000, 100.0% validation) scored lower on the test set (99.6%, 25.6 collisions) and is kept as `best_val29k.pt`. |
| Training shapes | circle, ellipse, square, rectangle, triangle, pentagon, convex polygon, spiral, polyline; random size (1–2 m), rotation and offset (±0.5 m) |
| Training characters | C D E F H K M N O Q S T U V W X Y Z 0 3 4 5 6 7 8 (25); Hershey single-stroke font, random size (half-height 1–2 m), rotation and offset |
| Batch mix | half the batches one random training shape family, half random training characters (one per scene) |
| Held out (test only) | characters **A G I J L P 1 2** (seeded: ~25% of the 24 drawable letters and 9 drawable digits; B, R, 9 need more than 16 points); shapes **heart, star, hexagon** |
| Validation | 200 fixed scenes: 100 training shapes (families cycled), 100 training characters (cycled), new draws (`data/val_n16_200.pt`) |
| Test | 115 fixed scenes: each held-out character upright, centred, half-height 1.5 m, from 5 start layouts (40), and 25 scenes of each held-out shape with random placement (75) (`data/test_n16_5x25.pt`) |
| Starts | uniform in a 4 × 4 m box, at least 0.15 m apart, at rest |

Metrics, all at the end of the 10 s flight:
- **Coverage:** share of goals whose one-to-one matched drone is within 0.1 m.
- **Final error:** distance from each goal to its matched drone, averaged.
- **Collisions:** drone pairs closer than 0.15 m, counted at each of the 200 steps and summed over the flight, mean per scene.
- **Formed:** share of scenes that reach ≥ 95% coverage and hold it to the end.
- **Time to form:** when a formed scene first reaches ≥ 95% coverage.
- **Contact:** share of scenes in which some pair is ever closer than 0.10 m, about a Crazyflie's width.

The settings above are the defaults in `configs/default.yaml`, so no overrides are needed:

```bash
uv run python -m swarm.train --seed 0 --resume --out runs/phase2/seed0
uv run python -m swarm.run_report --runs phase2 --name policy --seed 0     # figures in docs/figures/phase2/policy/
uv run python scripts/eval_phase2.py                                       # comparison table below
```

How it was trained:
- Iterations 0–18,000 ran on a cluster GPU (RTX A4000) without clipping. A gradient spike at iteration 13,500 collapsed coverage to 7%, and it recovered by 16,000.
- From the iteration-18,000 checkpoint, the run resumed on the Mac CPU with clipping at 1.0 and finished in about 3 h (0.49 s per iteration).
- Clipping capped 136 of those 22,000 steps, including spikes with a gradient norm of 427, 320 and 257.
- It did not prevent every dip. Single validation checks fell to 51% at 20.2k and 75% at 24.2k, recovering within 100–200 iterations each time, and after 24.2k validation stayed between 94.9% and 100%.

Code: [swarm/dataset.py](../swarm/dataset.py) (split, batches, fixed sets), [swarm/train.py](../swarm/train.py), [swarm/run_report.py](../swarm/run_report.py), [scripts/eval_phase2.py](../scripts/eval_phase2.py).

## Results

Final checkpoint (iteration 40,000). Figures: [docs/figures/phase2/policy/](figures/phase2/policy/).

| Set | Coverage | Final error | Collisions | Formed | Time to form | Contact |
| --- | --- | --- | --- | --- | --- | --- |
| Validation (200 scenes) | **99.6%** | 0.012 m | 17.3 | 96.5% | 3.75 s | 50% |
| Test, all (115 scenes) | **99.9%** | 0.010 m | 22.2 | 99.1% | 3.70 s | 55% |
| Test, held-out characters (40) | 100.0% | 0.010 m | 42.3 | 100% | 3.95 s | 70% |
| Test, held-out shapes (75) | 99.9% | 0.010 m | 11.5 | 98.7% | 3.65 s | 47% |

Per held-out item: every held-out character and shape (A G I J L P 1 2, heart, star, hexagon) averages 100% coverage, rounded.

- **The target is met.** Validation coverage is 99.6%, against a target of 95%. Every scene in the held-out characters forms, and so do 74 of the 75 held-out shape scenes.
- **Shapes form in under 4 s.** The 10 s flight leaves time to spare. The extra time is what lets late drones finish, not what makes most scenes form.
- **Collisions remain the open problem.** Close pair-steps fell sharply (see the comparison). Still, in half the scenes two drones come closer than 0.10 m at some point. On held-out characters it is 70% of scenes, because narrow glyphs put goals close together.
- **Not strictly local.** Every drone sees the whole swarm. Execution is decentralized (one shared network, no communication, no assignment), but sensing is global. With a 1 m sensing radius, the policy reached only 46% (comparison below).

![](figures/phase2/policy/loss_history.png)

| Validation | | Test best | Test worst |
| --- | --- | --- | --- |
| ![](figures/phase2/policy/val_circle.gif) | ![](figures/phase2/policy/val_C.gif) | ![](figures/phase2/policy/test_best_star.gif) | ![](figures/phase2/policy/test_worst_hexagon.gif) |

## Comparison with the five earlier policies

The same 115 test scenes, every policy flown 10 s, whatever length it was trained on (`docs/figures/phase2/comparison.json`). The earlier runs are archived in `archive/attempt3_dec2026/runs/`.

| Policy | What differs from the chosen policy | Iteration | Coverage | Formed | Collisions | Contact | Closest pair (median) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Chosen policy** | | 40,000 | **99.9%** | **99%** | 22.2 | 55% | 8.6 cm |
| Full view, weight 10 | collision weight 10, no clipping; stopped at 27.2k | 20,400 | 98.8% | 91% | 66.2 | 74% | 5.2 cm |
| Run 2: full view, 5 s | trained on 5 s flights, weight 10 | 37,200 | 96.6% | 81% | 56.1 | 55% | 9.4 cm |
| Run 1: 8 nearest, 5 s | sees the 8 nearest drones, 5 s, weight 10 | 35,300 | 84.0% | 39% | 57.5 | 57% | 7.2 cm |
| Barrier penalty | inverse barrier (1/d − 1/d_min)², weight 0.1; collapsed at 13.5k, stopped at 18k | 13,400 | 80.3% | 40% | 10.8 | 17% | 16.2 cm |
| Sensing radius 1 m | sees only drones and goals within 1 m, weight 10; stopped at 16.1k | 14,700 | 46.3% | 1% | 134.4 | 77% | 4.3 cm |

By test subset (coverage / collisions):

| Policy | Held-out characters (40) | Held-out shapes (75) |
| --- | --- | --- |
| **Chosen policy** | **100.0% / 42.3** | **99.9% / 11.5** |
| Full view, weight 10 | 98.3% / 127.2 | 99.1% / 33.7 |
| Run 2: full view, 5 s | 98.3% / 132.3 | 95.7% / 15.4 |
| Run 1: 8 nearest, 5 s | 90.3% / 135.1 | 80.7% / 16.1 |
| Barrier penalty | 86.1% / 23.3 | 77.2% / 4.2 |
| Sensing radius 1 m | 49.1% / 217.0 | 44.8% / 90.3 |

- **Collision weight 100 costs no coverage.** Compared with the same setup at weight 10, coverage rose from 98.8% to 99.9% and close pair-steps fell by two thirds (66 to 22). On held-out characters they fell from 127 to 42.
- **Only the barrier penalty kept drones further apart**: contact in 17% of scenes, closest pair 16 cm. But it covered only 80% before it collapsed. It was stopped at 18k, so it is not a finished comparison.
- **Seeing the whole swarm is what makes the task solvable.** The 8-nearest view and the 1 m sensing radius both fall far short.
- The ramp run (collision weight rising 0 → 100 over the first half) is not in the table: it was stopped at 17.7k, before its first saved best checkpoint.
