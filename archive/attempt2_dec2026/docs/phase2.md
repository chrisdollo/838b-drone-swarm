# Phase 2: Shared decentralized policy

**Status (2026-12-03):** N = 6 meets the target on all 3 seeds (99.7 ± 0.3% validation coverage, 88.7 ± 3.2% on unseen glyphs). N = 12–24 does not: best decentralized N = 12 policy 66.8% (run 14); full information reaches 94.5% at N = 12 (run 19, diagnostic); one mixed-N policy gets 62–71% at every N from 6 to 24 (run 20). Attention runs (21–22) pending. Every run: [All training runs](#all-training-runs).
**Done when (plan.txt):** ≥ 95% goal coverage on training shapes for every N from 6 to 24, and the unseen-font test results are recorded. Phase 2 now covers the old Phases 2–4: policy, loss, stable training and generalization.

## Motivation

Phase 1 showed that gradient descent through the simulator flies drones onto their goals. But it optimized a fixed command sequence for one scene, which is useless for any other scene. Phase 2 replaces that sequence with a **policy**: one small neural network, copied onto every drone, that maps what the drone senses to its acceleration at each step.

Three properties matter:
- **Decentralized:** each drone sees only local, relative information, with no communication and no central planner at run time.
- **Shared:** every drone runs the same weights, so the swarm size N can change (6 to 24) without retraining (tested in Phase 4).
- **Differentiable:** the policy plugs into the simulator's `controller(state, t)` slot, so a loss on the flight can be backpropagated through all steps to the network weights.

Phase 2 builds the policy and its observations, the datasets, and the loss, then trains the policy and tests it on shapes it has never seen.

## Setup

### Decisions (agreed 2026-12-01, revised 2026-12-02)

| Item | Decision |
| --- | --- |
| Network | MLP, 2 hidden layers of 64, SiLU, shared by all drones (changed from 2 × 32 tanh after the archive comparison) |
| Neighbours | the 6 nearest other drones, **no sensing-radius limit**: relative position + relative velocity each |
| Empty neighbour slot | zero-padded, no flag (only happens at N = 6, where each drone has 5 neighbours) |
| Goals | relative positions of the 6 nearest goal points |
| Goal "taken" flag | per goal, 1 if another drone (not this one) is within 0.2 m of it, else 0 |
| Input scaling | none (raw metres and m/s) |
| Output | per-axis cap `a = a_max · tanh(r)`, a_max = 2 m/s² (changed from the radial cap; diagonal commands above 2 m/s² are then clipped by the simulator) |
| Swarm size | **N = 6 only** (decided 2026-12-02: the weakest case, 2.7% with per-step matching). Was N = 6 to 24; validation and test use the same N = 6 scenes as before. |
| Goal assignment | none at run time: the policy is never told its goal, so the swarm decides who goes where. The **loss** uses a one-to-one matching (Step 4). |

**Size.** 44 inputs: own velocity (2), 6 neighbours × (position 2 + velocity 2) = 24, 6 goals × position 2 = 12, 6 taken flags. That's 44 → 64 → 64 → 2, which comes to 7,170 weights.

**Notes on the choices.**
- *No radius limit:* every drone always sees 6 teammates, however far away. It's still decentralized (local, relative information only, no communication), but "local" here means nearest, not within reach.
- *Taken flags:* they are a hard 0/1 threshold, so no gradient flows through them. They tell the drone which goals to skip, while the gradient flows through the positions.

### Planned checks (Done when + correctness)

1. **Any N from 6 to 24:** the forward pass runs and returns one acceleration per drone, for every N in 6–24 and for batches of scenes.
2. **Decentralized:** a drone's output depends only on its 6 nearest drones and 6 nearest goals. Moving a drone that isn't among them, and stays outside them, doesn't change it.
3. **Shared and order-free:** reordering the drones reorders the outputs the same way (permutation equivariance), and translating or rotating the whole scene doesn't change behaviour more than the inputs allow.
4. **Cap respected:** no output axis exceeds a_max.
5. **Gradients reach the weights:** run the untrained policy closed-loop through a full 100-step rollout, put a loss on the final positions, and check that the gradient is finite and non-zero for every weight.
6. **Untrained rollout GIF:** an untrained policy flying a scene, as a baseline picture before training.

## Step implementation

Step-by-step plan. Every choice below was agreed on 2026-12-01.

> **Scope (decided 2026-12-01):** Phase 2 covers everything below, from dataset to trained policy. The old Phases 3 (loss + stable training) and 4 (train + generalize) are merged into it, and the later phases are renumbered in plan.txt.

### Step 1: Dataset generation

A **scene** is a target shape, a swarm size N, N goal points on the shape, and N start positions (all drones start at rest).

| Item | Choice |
| --- | --- |
| Training shapes | circle, ellipse, square, rectangle, triangle, regular pentagon, regular hexagon, random convex polygon with 3–6 corners (decided; all closed outlines, no line segment). No shape has more than 6 corners, so every corner gets a drone even at N = 6. |
| Goal points | **corners first, then even** (decided): one point on every corner, and the remaining N − corners points spread evenly by arc length along the edges. Smooth shapes (circle, ellipse) have no corners, so their points are evenly spaced from a random start. |
| Swarm size | **N = 6** (decided 2026-12-02; was uniform in 6–24) |
| Shape placement | size 1–2 m (circle radius or half-width), random rotation, centre at the origin ± 0.5 m (decided) |
| Start positions | uniform in a 4 × 4 m box around the origin (decided; a 1 × 1 m box was tried and dropped: 7% validation coverage), at least d_min = 0.15 m between drones, by rejection sampling (decided) |
| Training data | generated fresh every iteration from a random seed, so it's effectively unlimited (decided) |
| Fixed sets | validation and test scenes generated once with fixed seeds and saved to `data/`, so every run is scored on identical scenes (decided) |

### Step 2: Train / test split

| Split | Contents | Used for |
| --- | --- | --- |
| Training | geometric shapes from Step 1, fresh each iteration | gradient updates |
| Validation | geometric shapes, fixed set: 50 scenes at each of N = 6, 12, 18, 24 (200 total), seeds never used in training (decided). **Currently only the 50 N = 6 scenes are used.** | choosing the checkpoint, tuning |
| Test (unseen shapes) | font glyphs A–Z and 0–9 (plan: "a specific font"), at N = 6, 12, 18, 24 in the Hershey Roman Simplex single-stroke font (`futural` in `hershey-fonts`, already a dependency) (decided). Each glyph is flown from **5 random start layouts** (decided 2026-12-02; was 1), so N = 6 has 150 test scenes. **Currently only N = 6 is used.** | final generalization numbers only, never used for decisions |

**No stacked goals (implementation fix):** where strokes meet (the corner of "E", the junction of "4"), two goal points can land on the same spot, and two drones could only fill both by colliding. Goals closer than d_min = 0.15 m are merged, and the sampler retries with more points until exactly N distinct goals remain. A training shape that still can't fit N goals (1.4% of random convex polygons, which can have a very short edge) is redrawn. A glyph that can't fit is skipped at that N. The test set ends up with 30, 32, 33 and 34 of the 36 characters at N = 6, 12, 18 and 24.

**Font glyphs (decided):** for multi-stroke characters (e.g. "E", "4"), the N points are shared across strokes in proportion to stroke length. Points are placed with the same corners-first rule as the training shapes: stroke ends and sharp turns (> 45°) first, the rest spread evenly. A glyph is skipped at any N where some stroke would get fewer than 2 points, or where it has more corners than N.

### Step 3: Neural network

| Item | Choice |
| --- | --- |
| Layers | 44 inputs → **[64, 64]** hidden → 2 outputs (decided; was [32, 32]) |
| Activation | SiLU (decided; was tanh) |
| Inputs | own velocity (2); 6 nearest drones, relative position + velocity (24); 6 nearest goals, relative position (12); goal-taken flags (6) (decided) |
| Output | per-axis cap `a = 2 · tanh(r)` (decided; was the radial cap) |
| Weights | 7,170, one copy shared by every drone |
| Initialisation | PyTorch default (decided) |
| Frame | world-aligned axes (decided): offsets are (other − me) in fixed x/y. The policy is translation-invariant but not rotation-invariant; training on random rotations covers that. |
| Slot order | nearest first, for both neighbours and goals (decided) |

### Step 4: Loss functions

The plan says the loss is accumulated over the whole flight: a shape term + a collision penalty + smoothness penalties. Per scene, with positions `p_t` and accelerations `a_t` over T = 100 steps:

```
L = Σ_t w_t · L_shape(p_t, goals)        shape term, weighted over time
  + λ_col · L_collision                   penalty when two drones get too close
  + λ_acc · mean |a_t|²                   smoothness: acceleration
  + λ_jerk · mean |(a_t − a_{t−1})/dt|²   smoothness: jerk
  + λ_stop · mean |v_T|²                  stop at the end (used in Phase 1)
```

| Item | Choice |
| --- | --- |
| Shape term | **distance to matched goal** `|p_i − g_σt(i)|²` (decided 2026-12-01), σ_t = Hungarian matching on the **current** positions, recomputed every step, used **only in the loss** (the policy still sees only the nearest goals + taken flags). History: energy distance 18.4%; matching fixed once on the start positions 16.1%, with N = 6 at 0% because a drone that isn't told its goal flies to the average of the goals it might own. |
| Time weights w_t | **uniform** over all 100 steps, w_t = 1/T (decided). Risk from the archived study: scoring early steps can make drones rush and overshoot. The validation metrics will show whether that happens. |
| Collision penalty | `mean over pairs of max(0, d_min − |p_i − p_j|)²`, every step, with **d_min = 0.15 m** (decided). That's below the tightest goal spacing (~0.26 m at N = 24 on a 1 m shape), so a perfect formation never counts as a collision. |
| Smoothness | acceleration and jerk penalties (plan) |
| Stop term | kept from Phase 1, so drones arrive at rest (decided) |
| Weights λ | start at collision λ_col = 10, acceleration λ_acc = 0.01, jerk λ_jerk = 0.001, stop λ_stop = 1, then adjust one at a time based on validation coverage and collisions (decided) |

### Step 5: Training choices

| Item | Choice |
| --- | --- |
| Optimiser | Adam, learning rate 3e-3 → 3e-4 cosine decay (decided) |
| Batch | 32 scenes per iteration, one shape family per batch, drawn at random each iteration; N = 6 (decided) |
| Iterations | **10,000** (decided 2026-12-02; was 3,000, then 6,000: 93.3% at N = 6), cosine learning rate over the whole run |
| Rollout | 100 steps (5 s), backpropagation through the whole flight |
| Gradient stability | **temporal gradient decay α = 0.92 /s** (Back to Newton's Laws value, per-step factor 0.955), **no clipping, no truncated BPTT** (decided 2026-12-01). History: α = 2 gave 6.4% vs 16.4% without decay (energy loss); clipping 1.0 + cut every 25 steps gave 8.2% (2×64 SiLU). |
| Precision / hardware | float32 on **CPU** (decided after a timing test: MPS 0.2 s/iteration vs CPU 0.1 s/iteration, because the network is too small for the GPU to pay off). About 11 min per 10,000-iteration run at N = 6. |
| Checkpoint | keep the weights with the best validation coverage, checked every 100 iterations (decided) |
| Metrics (plan) | logged on validation during training and on test at the end, defined below (decided) |
| Seeds | 3 training seeds for the final configuration, reporting mean ± spread (decided) |

### Metric definitions (decided)

| Metric | Definition |
| --- | --- |
| Goal coverage | Drones are matched to goals one-to-one (Hungarian, for scoring only). A goal is covered if its matched drone is within **0.1 m** at the end of the flight. Two drones on one goal count once. |
| Mean final error | mean distance from each drone to its **nearest** goal at the end (no assignment, since the drones have none) |
| Collisions | **pair-steps**: the number of (drone pair, step) combinations with distance < d_min = 0.15 m, summed over the flight (long contacts count more) |
| Time to form | the first time from which coverage stays ≥ 95% until the end of the flight; "never" if it isn't reached. Reported as the median over the scenes that formed, together with the share of scenes that formed. |

### Implementation details (small choices made while coding)

| Item | Choice |
| --- | --- |
| Ellipse, rectangle | aspect ratio uniform in 0.5–0.8 |
| Triangle, pentagon, hexagon | regular; irregular shapes come from the random convex polygon |
| Random convex polygon | 3–6 corners at random angles on a circle (always convex), neighbouring corners at least 20° apart |
| Glyphs | upright (not rotated), centred, half-height 1.5 m |
| Neighbour velocity | relative (theirs − mine) |

Code: [swarm/shapes.py](../swarm/shapes.py), [swarm/dataset.py](../swarm/dataset.py), [swarm/observations.py](../swarm/observations.py), [swarm/policy.py](../swarm/policy.py), [swarm/losses.py](../swarm/losses.py), [swarm/metrics.py](../swarm/metrics.py), [swarm/train.py](../swarm/train.py) · Tests: [tests/test_phase2.py](../tests/test_phase2.py) · Notebook: [notebooks/phase2.ipynb](../notebooks/phase2.ipynb) · Train: `uv run python -m swarm.train --seed k`

## Results

### All training runs

Every training configuration run so far, in order. Coverage is the best validation coverage on the swarm size(s) it was validated on.

**Shared by every run unless the table says otherwise:**
- **Simulator:** dt 0.05 s, 100 steps, |a| ≤ 2 m/s².
- **Data:** 8 geometric training families, fresh scenes every iteration.
- **Optimiser:** Adam, learning rate 3e-3 → 3e-4 on a cosine over the run, batch 32 (one N and one family per batch).
- **Loss weights:** collision 10 (d_min 0.15 m), acceleration 0.01, jerk 0.001, stop 1; uniform weighting over the 100 steps.
- **Policy view:** 6 nearest drones and 6 nearest goals (with taken flags).
- **Checking and hardware:** validation every 100 iterations, best checkpoint kept, CPU.

| # | Run | Folder (`runs/…`) | Train N (val N) | Shape loss | Network, output cap, view | Gradient handling | Starts | Iterations | Seeds | Best val coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | First planned setup | not kept | 6–24 (6, 12, 18, 24) | energy distance | 2×32 tanh, radial cap | temporal decay α = 2 /s | 4×4 m | 3,000 | 0 | ~7% (mean over N) |
| D1–D5 | Diagnostics, one change each from run 0 | `phase2_diag/<name>` | 6–24 | energy (D2: Hungarian per step; D5: final step only) | 2×32 tanh, radial | α = 2, except D1 (α = 0) | 4×4 m | 1,000 | 0 | baseline 6.4%; D1 no decay **16.4%**; D2 Hungarian 15.5%; D3 no acc/jerk 7.5%; D4 lr 1e-2 6.2%; D5 final step only 4.6% |
| 1 | No decay | `phase2_prev/seed0_tanh32_box4` | 6–24 | energy distance | 2×32 tanh, radial | none | 4×4 m | 3,000 | 0 | 18.4% (N = 6: 3.0%) |
| 2 | Archive network | `phase2_prev/seed0_silu64_box1` | 6–24 | energy distance | **2×64 SiLU, per-axis tanh** | none | **1×1 m** | 3,000 | 0 | 4.9% |
| 3 | + archive stabilizers | `phase2_prev/seed0_silu64_box1_stab` | 6–24 | energy distance | 2×64 SiLU, per-axis | **clip 1.0 + truncated BPTT every 25 steps** | 1×1 m | 3,000 | 0 | 7.0% |
| 4 | Back to the big box | `phase2_prev/seed0_silu64_box4_stab` | 6–24 | energy distance | 2×64 SiLU, per-axis | clip 1.0 + TBPTT 25 | **4×4 m** | 3,000 | 0 | 8.2% |
| 5 | Assignment fixed at start | `phase2_prev/seed0_assigned_start` | 6–24 | **Hungarian once on start positions**, \|p − g\|² | 2×64 SiLU, per-axis | **decay α = 0.92 /s**, no clip, no TBPTT | 4×4 m | 3,000 | 0 | 16.1% (N = 6: 0.0%) |
| 6 | Assignment every step | `phase2_prev/seed0_hungarian_n6-24` | 6–24 | **Hungarian every step**, \|p − g\|² | 2×64 SiLU, per-axis | α = 0.92 | 4×4 m | 3,000 | 0 | 23.4% (N = 6: 2.7%) |
| 7 | N = 6 only | `phase2_prev/seed0_n6_6k` | **6 (6)** | Hungarian every step | 2×64 SiLU, per-axis | α = 0.92 | 4×4 m | **6,000** | 0 | 93.3% |
| 8 | **N = 6, longer** (Phase 2 result) | `phase2/seed{0,1,2}` | 6 (6) | Hungarian every step | 2×64 SiLU, per-axis | α = 0.92 | 4×4 m | **10,000** | 0, 1, 2 | **99.7 ± 0.3%** |
| 9 | N = 12 | `phase2_n12/seed{0,1,2}` | **12 (12)** | Hungarian every step | 2×64 SiLU, per-axis | α = 0.92 | 4×4 m | 10,000 | 0, 1, 2 | 54.9 ± 1.0% |
| 10 | N = 12, longer + early stopping | `phase2_n12_20k/seed{0,1,2}` | 12 (12) | Hungarian every step | 2×64 SiLU, per-axis | α = 0.92 | 4×4 m | **up to 20,000; stop after 2,000 without a 0.5-point gain** (stopped at 6,400 / 6,600 / 6,800) | 0, 1, 2 | 51.0 ± 1.4% (**MPS**, 3.4 h) |
| 11 | N = 12, **4 neighbours** | `phase2_n12_k4/seed{0,1,2}` | 12 (12) | Hungarian every step | 2×64 SiLU, per-axis, **4 nearest drones** (36 inputs) | α = 0.92 | 4×4 m | up to 20,000, same early stopping (stopped at 5,900 / 10,100 / 8,600) | 0, 1, 2 | 46.9 ± 4.5% (**MPS**, 3.5 h) |
| 12 | **N = 12, 20k, no early stopping** | `phase2_n12_20k_cpu/seed{0,1,2}` | 12 (12) | Hungarian every step | 2×64 SiLU, per-axis | α = 0.92 | 4×4 m | **20,000** (best at 17,000 / 7,000 / 17,800) | 0, 1, 2 | **62.1 ± 5.0%** (CPU, 58 min) |
| 13 | N = 6, **4 neighbours** | `phase2_n6_k4/seed0` | 6 (6, **200 scenes**) | Hungarian every step | 2×64 SiLU, per-axis, 4 nearest drones | α = 0.92 | 4×4 m | **50,000** (best at 38,500) | 0 | **98.4%** (CPU, 1.6 h) |
| 14 | N = 12, 6 neighbours, 50k | `phase2_n12_k6_50k/seed0` | 12 (12, 200 scenes) | Hungarian every step | 2×64 SiLU, per-axis | α = 0.92 | 4×4 m | 50,000 (best at 49,700) | 0 | 66.8% (CPU, 2.3 h) |
| 15 | N = 12, 4 neighbours, 50k | `phase2_n12_k4_50k/seed0` | 12 (12, 200 scenes) | Hungarian every step | 2×64 SiLU, per-axis, **4 nearest drones** | α = 0.92 | 4×4 m | 50,000 (best at 49,600) | 0 | 48.2% (CPU, 2.3 h) |
| 16–18 | N = 12, **bigger networks** | `phase2_n12_k6_h128x2`, `…_h64x3`, `…_h128-128-64` | 12 (12, 200 scenes) | Hungarian every step | **2×128 / 3×64 / 128-128-64** SiLU | α = 0.92 | 4×4 m | 50,000 planned, **stopped** at ~38,700 / 47,100 / 34,500 | 0 | 55.5% / 54.4% / 58.4% (none ahead of run 14) |
| 19 | N = 12, **full information** | `phase2_n12_full/seed0` | 12 (12, 200 scenes) | Hungarian every step | 2×64 SiLU, per-axis, **all 11 drones + 12 goals** (82 inputs) | α = 0.92 | 4×4 m | 50,000 (best at 46,500) | 0 | **94.5%** (CPU, 1.7 h) |
| 20 | **Mixed N**, 50k | `phase2_mixed_mlp/seed0` | **6–24 (6, 12, 18, 24 × 50)** | Hungarian every step | 2×64 SiLU, per-axis | α = 0.92 | 4×4 m | 50,000 (best at 48,600) | 0 | 64.7% mean (71.0 / 62.3 / 61.9 / 63.7%) (CPU, 2.7 h) |
| 21 | Mixed N, **attention** | `phase2_mixed_attn/seed0` | 6–24 (6, 12, 18, 24 × 50) | Hungarian every step | **attention over 12 drones + 12 goals** | α = 0.92 | 4×4 m | 20,000 | 0 | pending (Colab GPU) |
| 22 | N = 12, attention | `phase2_n12_attn/seed0` | 12 (12, 200 scenes) | Hungarian every step | attention over 12 drones + 12 goals | α = 0.92 | 4×4 m | 20,000 | 0 | pending (Colab GPU) |

Bold marks what changed from the run before it. How each run is started:

```bash
uv run python -m swarm.train --seed 0                                    # run 8 (current config)
uv run python -m swarm.train --seed 0 --out runs/phase2_n12/seed0 --set data.n_min=12 data.n_max=12 "data.val_ns=[12]"     # run 9
uv run python -m swarm.train --seed 0 --device mps --out runs/phase2_n12_20k/seed0 --set data.n_min=12 data.n_max=12 "data.val_ns=[12]" train.iters=20000 train.patience=2000 train.min_delta=0.005      # run 10
# run 11: run 10 + policy.k_neighbors=4, --out runs/phase2_n12_k4/seed0
uv run python -m swarm.train --seed 0 --device cpu --out runs/phase2_n12_20k_cpu/seed0 --set data.n_min=12 data.n_max=12 "data.val_ns=[12]" train.iters=20000      # run 12
# runs 13-19: train.iters=50000 data.val_per_n=200, with the N and policy.* overrides in the table, e.g. run 19:
uv run python -m swarm.train --seed 0 --device cpu --out runs/phase2_n12_full/seed0 --set data.n_min=12 data.n_max=12 "data.val_ns=[12]" data.val_per_n=200 train.iters=50000 policy.k_neighbors=11 policy.k_goals=12
uv run python -m swarm.train --seed 0 --device cpu --out runs/phase2_mixed_mlp/seed0 --set data.n_min=6 data.n_max=24 "data.val_ns=[6,12,18,24]" data.val_per_n=50 train.iters=50000      # run 20
# runs 21-22: notebooks/colab_attention.ipynb (policy.arch=attention policy.k_neighbors=12 policy.k_goals=12, train.iters=20000)
```

### How the recipe was found (seed 0, best validation coverage)

| Run | Change from the previous run | N = 6 | Mean over N = 6–24 |
| --- | --- | --- | --- |
| 1 | energy distance, 2×32 tanh, radial cap, no decay, 4×4 m starts | 3.0% | 18.4% |
| 2 | 2×64 SiLU, per-axis cap, starts in 1×1 m | 1.7% | 4.9% |
| 3 | + gradient clip 1.0, truncated BPTT every 25 steps | 0.7% | 7.0% |
| 4 | starts back to 4×4 m | 0.7% | 8.2% |
| 5 | Hungarian matching fixed at the start (loss only), decay 0.92, no clip/TBPTT | 0.0% | 16.1% |
| 6 | Hungarian matching recomputed every step | 2.7% | 23.4% |
| 7 | train on N = 6 only, 6,000 iterations | 93.3% | – |
| **8** | **10,000 iterations** | **99.7%** | – |

Earlier diagnostics (1,000 iterations, energy loss, α = 2 baseline 6.4%): no decay 16.4%, Hungarian 15.5%, no smoothness 7.5%, lr 1e-2 6.2%, final step only 4.6%.

What each step showed:
- **Energy distance** pulls each drone toward all goals at once; at the end drones sat near the shape but between goals, and ~25% headed for a goal another drone was nearest to.
- **Matching fixed at the start** failed because the policy isn't told its goal: a squared loss on an unknown target is minimised by flying to the average of the candidate goals.
- **Matching recomputed every step** gives each drone the goal it is actually closest to; goal sharing dropped to 13–17%.
- **Training on one N, for longer** was the big step: coverage only started to rise after ~1,000 iterations and kept rising until ~8,000, while the loss looked almost flat after 5,000 (the shape term averages the whole flight, so the last few centimetres barely move it).

### Current result: N = 6, run 8 (seed 0, best checkpoint at iteration 8,600)

| Set | Coverage | Final error | Collisions (pair-steps) | Formed | Time to form (median) |
| --- | --- | --- | --- | --- | --- |
| Validation (50 geometric scenes) | **99.7%** | 0.029 m | 0.1 | 98% | 3.05 s |
| Test (30 unseen glyphs, 1 start each) | **93.9%** | 0.043 m | 0.1 | 80% | 3.18 s |

- Every training family is at 100% except pentagon (97%).
- 25 of 30 glyphs are at 100%. The misses: 4 (50%), L, Q, Z (67%), G, N (83%).
- Training: gradient norm median 0.2, max 31, no clipping needed. Validation coverage is noisy until ~7,000 iterations (two drops to 58% around 6,000) and stays at 96–99% after the learning rate has decayed.
- Figures: [loss evolution](figures/phase2/n6_k6/loss_evolution.png), [per shape and glyph](figures/phase2/n6_k6/coverage_per_shape.png), GIFs in [figures/phase2/n6_k6/](figures/phase2/n6_k6/).

### Three seeds (same config, seeds 0–2)

Test = 150 scenes: 30 glyphs × 5 start layouts (on the earlier 30-scene test set, 1 start per glyph, the seeds scored 93.9%, 91.7%, 91.7%: 92.4 ± 1.0%, which flattered the policy).

| Seed | Best iteration | Validation coverage | Test coverage | Test formed |
| --- | --- | --- | --- | --- |
| 0 | 8,600 | 99.7% | 92.2% | 79% |
| 1 | 9,800 | 99.3% | 89.6% | 80% |
| 2 | 9,100 | 100.0% | 84.4% | 65% |

| Set (mean ± std over 3 seeds) | Coverage | Final error | Collisions (pair-steps) | Formed | Time to form |
| --- | --- | --- | --- | --- | --- |
| Validation | **99.7 ± 0.3%** | 0.029 ± 0.002 m | 0.3 ± 0.2 | 98.0 ± 1.6% | 3.11 ± 0.04 s |
| Test (unseen glyphs, 150 scenes) | **88.7 ± 3.2%** | 0.061 ± 0.011 m | 0.8 ± 0.3 | 74.4 ± 6.9% | 3.21 ± 0.10 s |

- The result is reproducible on training shapes: every seed clears 95% on validation. The glyph gap is about 11 points and varies more between seeds (84–92%).
- Hardest glyphs (mean over 3 seeds × 5 starts): I 26%, Z 72%, 1 73%, 6 and T 78%, L 82%. "I" is 6 goals stacked in one short vertical line, unlike any training shape.
- Late training is still unstable: after iteration 7,500, validation coverage dropped as low as 93% (seed 0), 52% (seed 1) and 69% (seed 2) at single checks before recovering (late means 97%, 94%, 95%). Gradient norm maxima were 31, 78 and 64. The best-checkpoint rule protects the reported numbers, but the final weights of a run are not guaranteed to be good.

### Trained at N = 12 instead (decided 2026-12-02)

Same recipe as Phase 2 (per-step Hungarian loss, decay 0.92, 2 × 64 SiLU, 10,000 iterations, 3 seeds), but every training batch has **N = 12** and the checkpoint is chosen on the 50 N = 12 validation scenes. Weights: `runs/phase2_n12/seed{0,1,2}/best.pt`.

```bash
uv run python -m swarm.train --seed 0 --out runs/phase2_n12/seed0 --set data.n_min=12 data.n_max=12 "data.val_ns=[12]"
uv run python -m swarm.generalization --runs phase2_n12
```

Training: best validation coverage at N = 12 of 54.8%, 53.7% and 56.2% (seeds 0–2), about 32 min for 3 seeds in parallel. Coverage was still rising slowly at the end (seed 0: 9% at 1k, 27% at 2k, 40% at 5k, 49% at 10k).

#### Coverage (mean ± std over 3 seeds)

| N | Families: trained at 6 | Families: trained at **12** | Glyphs: at 6 | Glyphs: at **12** | Unseen: at 6 | Unseen: at **12** |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | **99.7 ± 0.3%** | 9.8 ± 2.6% | **88.7 ± 3.2%** | 9.0 ± 2.2% | **87.0 ± 2.0%** | 13.6 ± 0.9% |
| 12 | 23.0 ± 1.7% | **54.9 ± 1.0%** | 35.6 ± 4.8% | 36.3 ± 1.5% | 32.7 ± 4.9% | 34.1 ± 1.3% |
| 16 | 21.3 ± 2.7% | **54.2 ± 7.0%** | 32.2 ± 2.8% | **46.5 ± 3.8%** | 37.2 ± 0.8% | **48.4 ± 1.7%** |
| 20 | 25.1 ± 1.3% | **53.4 ± 3.3%** | 32.1 ± 1.5% | **50.1 ± 3.0%** | 38.3 ± 1.7% | **49.2 ± 1.6%** |
| 24 | 27.5 ± 3.9% | **55.9 ± 2.9%** | 34.0 ± 2.1% | **52.2 ± 1.8%** | 33.4 ± 1.5% | **49.6 ± 2.5%** |

N = 12 policy, other metrics (training families): final error 0.30 / 0.12 / 0.11 / 0.10 / 0.08 m and collisions 3 / 15 / 32 / 67 / 162 pair-steps at N = 6 / 12 / 16 / 20 / 24; formed 0% / 18% / 11% / 7% / 2%.

![Coverage vs N, policies trained at N = 6 and N = 12](figures/phase4/trained_n6_vs_n12.png)

#### What it shows

- **Trained at 12, it holds up for bigger swarms.** Coverage on the training families stays flat at 53–56% from N = 12 to 24 instead of collapsing, and glyphs and unseen shapes even improve with N (glyphs 36% → 52%). Generalization upward works: dense scenes look alike to a drone that sees only its 6 nearest neighbours and goals.
- **It does not generalize down to N = 6** (10–14%). At N = 6 drones stop about 0.25 m short of their goals, inside the shape (the swarm ends at 0.87 of the goal ring's radius), and are still moving at 0.09 m/s at 5 s. At N = 12 the 6th neighbour slot is always a real drone, and goals are ~0.7 m apart; at N = 6 that slot is always empty and goals are ~1.3 m apart, both never seen in training.
- **The N = 12 problem is precision, not assignment.** Only 4% of drones share a nearest goal at N = 12 (18% for the N = 6 policy there), but the median distance to the nearest goal is 0.09 m, right at the 0.1 m coverage radius. The swarm is in the right place but not quite on the points, so coverage sits near 50%.
- **Collisions still grow with N** (162 pair-steps at N = 24), though fewer than the N = 6 policy at the same N (180).
- Each policy works best near the swarm size it was trained on. A single policy for every N would need several N in training (the original Phase 2 plan of N = 6–24).

| Best N = 12 policy (run 12, seed 2) | | | |
| --- | --- | --- | --- |
| ![](figures/phase4/n12policy_pentagon_n6.gif) | ![](figures/phase4/n12policy_pentagon_n12.gif) | ![](figures/phase4/n12policy_circle_n24.gif) | ![](figures/phase4/n12policy_heart_n24.gif) |

### N = 12 variants: longer with early stopping, and 4 neighbours (decided 2026-12-02)

Runs 10 and 11 of the settings table, both on Apple MPS, 3 seeds each, all 6 runs in parallel:
- **Early stopping:** up to 20,000 iterations, cosine learning rate over 20,000, stop when validation coverage hasn't beaten its reference by 0.5 points for 2,000 iterations (best checkpoint kept). Weights: `runs/phase2_n12_20k/seed{0,1,2}/best.pt`.
- **4 neighbours:** the same, but each drone sees only its **4 nearest drones** (still 6 goals; 36 inputs instead of 44). Weights: `runs/phase2_n12_k4/seed{0,1,2}/best.pt`.

#### Coverage on the training families (mean ± std over 3 seeds)

| N | N = 12, 10k its (run 9) | N = 12, early stopping (run 10) | N = 12, 4 neighbours (run 11) |
| --- | --- | --- | --- |
| 6 | 9.8 ± 2.6% | 6.7 ± 2.8% | 3.0 ± 1.0% |
| **12** | **54.9 ± 1.0%** | 50.9 ± 1.4% | 46.9 ± 4.5% |
| 16 | 54.2 ± 7.0% | 57.8 ± 2.9% | 46.8 ± 2.0% |
| 20 | 53.4 ± 3.3% | 55.1 ± 2.7% | 48.9 ± 4.7% |
| 24 | 55.9 ± 2.9% | 53.0 ± 2.9% | 50.1 ± 0.8% |

| N | Glyphs: run 9 / 10 / 11 | Unseen families: run 9 / 10 / 11 | Collisions at N = 24 (families): run 9 / 10 / 11 |
| --- | --- | --- | --- |
| 12 | 36.3 / 34.7 / 33.3% | 34.1 / 35.6 / 36.2% | |
| 16 | 46.5 / 50.2 / 42.6% | 48.4 / 48.1 / 47.6% | |
| 20 | 50.1 / 50.5 / 47.5% | 49.2 / 51.4 / 45.9% | |
| 24 | 52.2 / 53.7 / 49.4% | 49.6 / 51.0 / 48.4% | 162 / 174 / 209 pair-steps |

The plot under "Trained at N = 12 instead" shows all four policies.

#### What it shows

- **Early stopping stopped too early.** All three seeds stopped at 6,400–6,800 iterations. Validation at N = 12 is noisy (single checks swing by 20 points), so 2,000 iterations without a 0.5-point gain happened while the learning rate was still high: with the cosine set for 20,000 iterations it was still about 2.3e-3 at iteration 6,600. In the 10,000-iteration run the best checkpoints came late, after the learning rate had decayed. Result: 50.9% at N = 12 against 54.9%; at N = 16–24 the two are within noise of each other.
- **4 neighbours is a bit worse everywhere** (46.9% at N = 12 against 50.9% with 6 under the same early stopping; 4–9 points lower at N = 16–20 on the training families) and **collides more at N = 24** (209 pair-steps against 174). Seeing fewer teammates doesn't help the precision problem; it makes the swarm slightly worse at keeping apart.
- **MPS was much slower than CPU here:** about 1.9 s per iteration per run with 6 runs sharing the GPU (3.4–3.5 h), against about 0.19 s per iteration per run for 3 runs in parallel on CPU (run 9, 32 min). The network is too small for the GPU to pay off, and the per-step Hungarian matching runs on the CPU, so every step copies data back and forth.

### N = 12 for 20,000 iterations on CPU, no early stopping (decided 2026-12-02)

Run 12 of the settings table: run 9's recipe, but 20,000 iterations (cosine learning rate over 20,000) and no early stopping, CPU, 3 seeds in parallel (58 min). Weights: `runs/phase2_n12_20k_cpu/seed{0,1,2}/best.pt`.

Best validation coverage at N = 12: 63.7% (seed 0, iteration 17,000), 55.3% (seed 1, iteration 7,000) and 67.3% (seed 2, iteration 17,800). Two of three seeds found their best after iteration 17,000, once the learning rate had decayed, which is exactly what early stopping cut off in run 10. Seed 1 peaked early and never recovered.

#### All N = 12 variants, training families (mean ± std over 3 seeds)

| N | Run 9: 10k its | Run 10: early stop | Run 11: 4 neighbours | **Run 12: 20k its** |
| --- | --- | --- | --- | --- |
| 6 | 9.8 ± 2.6% | 6.7 ± 2.8% | 3.0 ± 1.0% | 14.1 ± 5.7% |
| **12** | 54.9 ± 1.0% | 50.9 ± 1.4% | 46.9 ± 4.5% | **62.1 ± 5.0%** |
| 16 | 54.2 ± 7.0% | 57.8 ± 2.9% | 46.8 ± 2.0% | **62.4 ± 3.3%** |
| 20 | 53.4 ± 3.3% | 55.1 ± 2.7% | 48.9 ± 4.7% | **57.6 ± 2.8%** |
| 24 | 55.9 ± 2.9% | 53.0 ± 2.9% | 50.1 ± 0.8% | **57.8 ± 2.8%** |

Run 12, all sets:

| N | Families | Glyphs | Unseen | Final error (families) | Collisions (families / glyphs / unseen) | Formed (families) |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 14.1 ± 5.7% | 12.3 ± 3.6% | 18.3 ± 4.7% | 0.277 m | 1 / 2 / 5 | 1% |
| 12 | 62.1 ± 5.0% | 42.0 ± 4.4% | 38.1 ± 2.9% | 0.111 m | 11 / 20 / 25 | 28% |
| 16 | 62.4 ± 3.3% | 51.3 ± 4.7% | 52.6 ± 4.0% | 0.100 m | 21 / 55 / 77 | 19% |
| 20 | 57.6 ± 2.8% | 53.8 ± 3.7% | 53.8 ± 2.3% | 0.089 m | 56 / 116 / 130 | 13% |
| 24 | 57.8 ± 2.8% | 54.4 ± 2.4% | 53.4 ± 2.0% | 0.077 m | 144 / 182 / 227 | 6% |

#### What it shows

- **Longer training helps at N = 12:** 62.1% against 54.9% after 10,000 iterations, the best N = 12 result, and it is better at every N and on every set, with fewer collisions (144 against 162 pair-steps at N = 24 on the families). Formed scenes rise to 28% at N = 12.
- **Most of the gain comes late,** after the learning rate decays (best checkpoints at 17,000–17,800 for two seeds), which is why early stopping (run 10) hurt.
- **Seeds vary a lot** (55–67%); one seed peaked at 7,000 and stayed there.
- Generalization keeps the same shape: flat from N = 12 to 24 (58–62%), poor at N = 6 (14%). Glyphs and unseen shapes trail the families at N = 12 (42% and 38%) but catch up at N = 16–24 (51–54%).
- Still far from the 95% target at N = 12: drones mostly end near, but not within 0.1 m of, their goals (final error 0.11 m).

### Neighbour count and N, 50,000 iterations (seed 0, 2026-12-02)

Same recipe as above (2 × 64 SiLU, Hungarian loss, decay 0.92 /s, Adam 3e-3 → 3e-4 cosine over 50,000 iterations, CPU, no early stopping). One seed per config. Validation enlarged to **200 scenes per N** (`data/phase2_val_200.pt`). Glyph test: the 150-scene Phase 2 test set at N = 6; the Phase 4 glyph set at N = 12. Figures for each config: `docs/figures/phase2/<config>/` (loss history, 3 family GIFs, best 3 and worst 2 glyphs).

| Config | Best iteration | Val coverage | Val final error | Val collisions | Val formed | Glyph coverage | Glyph collisions | Glyph formed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N = 6, 4 neighbours | 38,500 | **98.4%** | 0.028 m | 0.5 | 95.5% | **94.6%** | 0.4 | 81.3% |
| N = 12, 6 neighbours | 49,700 | **66.8%** | 0.098 m | 7.3 | 27.0% | 50.6% | 15.5 | 6.9% |
| N = 12, 4 neighbours | 49,600 | 48.2% | 0.133 m | 8.2 | 8.5% | 37.6% | 17.9 | 3.1% |
| N = 12, full information (11 drones, 12 goals) | 46,500 | **94.5%** | 0.040 m | 3.7 | 77.5% | **59.9%** | 7.1 | 12.5% |

- **N = 6 with 4 neighbours** reaches 98.4% on validation and 94.6% on glyphs. The glyph score is above the 6-neighbour, 10k-iteration runs (88.7 ± 3.2%), but this is one seed trained 5× longer, so the comparison is not like for like.
- **At N = 12, 6 neighbours beats 4** by 19 points on validation and 13 on glyphs. Fewer neighbours means less information about nearby drones competing for the same goal.
- **N = 12 with 6 neighbours (66.8%) is the best N = 12 result so far** (20k CPU run: 62.1 ± 5.0% on the 50-scene set). Validation swung between 15% and 55% until about iteration 33,000, then climbed steadily to 66% once the learning rate was low. Both N = 12 runs had their best checkpoint in the last 500 iterations, so they were still improving at the end.
- The N = 12 training loss is dominated by the shape term and barely falls after the first few thousand iterations (left panel). Collisions are not the issue (collision loss ≈ 3 × 10⁻⁵).
- **Why N = 12 misses (validation, final step).** It is not crowded goals: the median spacing to the next goal is 0.73 m at N = 12 (1.27 m at N = 6), and missed goals are no closer to their neighbours than other goals.
  - Most drones arrive near a goal but approach too slowly. Median distance to the matched goal at 1/2/3/4/5 s: N = 6 0.46/0.13/0.04/0.02/0.02 m; N = 12 0.42/0.24/0.14/0.09/0.075 m. Drones are still moving at 5 s (0.019 vs 0.006 m/s) and sit 2.5 cm inward on average.
  - A tail goes to the wrong place: 10% of drones end more than 0.24 m away, and 1% more than 0.6 m.
  - Hypothesis: at N = 6 each drone observes all 6 goals and all 5 other drones, so its Hungarian target is a function of what it sees. At N = 12 it sees only half of each, so the target is ambiguous and the squared loss rewards hedging between candidate goals.

| Config | Loss history and validation |
| --- | --- |
| N = 6, 4 neighbours | ![](figures/phase2/n6_k4/loss_history.png) |
| N = 12, 6 neighbours | ![](figures/phase2/n12_k6/loss_history.png) |
| N = 12, 4 neighbours | ![](figures/phase2/n12_k4/loss_history.png) |
| N = 12, full information | ![](figures/phase2/n12_full/loss_history.png) |

| | Circle | Square | Convex polygon |
| --- | --- | --- | --- |
| N = 6, k = 4 | ![](figures/phase2/n6_k4/family_circle.gif) | ![](figures/phase2/n6_k4/family_square.gif) | ![](figures/phase2/n6_k4/family_convex_polygon.gif) |
| N = 12, k = 6 | ![](figures/phase2/n12_k6/family_circle.gif) | ![](figures/phase2/n12_k6/family_square.gif) | ![](figures/phase2/n12_k6/family_convex_polygon.gif) |
| N = 12, k = 4 | ![](figures/phase2/n12_k4/family_circle.gif) | ![](figures/phase2/n12_k4/family_square.gif) | ![](figures/phase2/n12_k4/family_convex_polygon.gif) |
| N = 12, full | ![](figures/phase2/n12_full/family_circle.gif) | ![](figures/phase2/n12_full/family_square.gif) | ![](figures/phase2/n12_full/family_convex_polygon.gif) |

| | Best glyphs | | | Worst glyphs | |
| --- | --- | --- | --- | --- | --- |
| N = 6, k = 4 | ![](figures/phase2/n6_k4/glyph_best_0.gif) | ![](figures/phase2/n6_k4/glyph_best_C.gif) | ![](figures/phase2/n6_k4/glyph_best_H.gif) | ![](figures/phase2/n6_k4/glyph_worst_L.gif) | ![](figures/phase2/n6_k4/glyph_worst_Q.gif) |
| N = 12, k = 6 | ![](figures/phase2/n12_k6/glyph_best_D.gif) | ![](figures/phase2/n12_k6/glyph_best_O.gif) | ![](figures/phase2/n12_k6/glyph_best_S.gif) | ![](figures/phase2/n12_k6/glyph_worst_M.gif) | ![](figures/phase2/n12_k6/glyph_worst_N.gif) |
| N = 12, k = 4 | ![](figures/phase2/n12_k4/glyph_best_0.gif) | ![](figures/phase2/n12_k4/glyph_best_D.gif) | ![](figures/phase2/n12_k4/glyph_best_S.gif) | ![](figures/phase2/n12_k4/glyph_worst_2.gif) | ![](figures/phase2/n12_k4/glyph_worst_M.gif) |
| N = 12, full | ![](figures/phase2/n12_full/glyph_best_O.gif) | ![](figures/phase2/n12_full/glyph_best_0.gif) | ![](figures/phase2/n12_full/glyph_best_D.gif) | ![](figures/phase2/n12_full/glyph_worst_W.gif) | ![](figures/phase2/n12_full/glyph_worst_M.gif) |

**Bigger networks (stopped early).** N = 12, 6 neighbours, same recipe, 50,000 iterations planned. Stopped by choice (2026-12-02); none was ahead of 2 × 64. Best validation coverage when stopped, against 2 × 64 at the same iteration:

| Network | Stopped at | Best | 2 × 64 at same iteration |
| --- | --- | --- | --- |
| 3 × 64 | ~47,100 | 54.4% | 65.2% |
| 2 × 128 | ~38,700 | 55.5% | 64.0% |
| 128-128-64 | ~34,500 | 58.4% | 56.7% |

Network size does not look like the bottleneck at N = 12 (one seed each; validation is noisy).

**Full information at N = 12** (all 11 drones and all 12 goals observed, 82 inputs; otherwise identical to the 2 × 64, 6-neighbour run; 6,143 s on CPU).
- **The partial-information hypothesis holds on training shapes.** Validation coverage went from 66.8% to 94.5%, final error from 0.098 to 0.040 m, and formed scenes from 27% to 77.5%. Best validation by iteration: 76.9% at 10k, 84.4% at 20k, 92.5% at 30k, 93.4% at 40k, 94.5% at 46.5k.
- **Glyphs barely improve** (50.6% to 59.9%). The policy is solid on training families and weak on letters. On glyphs the median miss is 0.081 m (0.029 m on validation), 10% of drones end more than 0.43 m off, and drones are still moving at 5 s (0.021 vs 0.009 m/s).
- Glyphs differ from the training families. They are narrower (median 2.0 × 3.0 m vs 2.85 × 2.81 m) with closer goals (median spacing 0.62 vs 0.73 m; 10th percentile 0.38 vs 0.48 m), and many are open strokes. So the remaining gap is shape generalization, not observation. The same gap exists at N = 6 (99.7% vs 88.7%), but it is much larger here.
- Full information is a diagnostic, not a decentralized policy: each drone sees the whole swarm.
- **It does not transfer across N** (no retraining, Phase 4 sets). Training shapes: 90.0% at N = 12, 67.5% at N = 16, 50.4% at N = 20; collisions grow from 4.6 to 138 pair-steps. Beyond N = 12 its fixed view of 11 drones and 12 goals is partial again. The 6-neighbour policy degrades more gently (68.8 / 64.2 / 56.7%).
- **N = 12 policies fail at N = 6** (no retraining): 3–28% coverage, and drones end 0.24–0.37 m from their goals. The 4-neighbour policy has no empty input slots at N = 6 and still gets 3%, so the change in goal spacing alone breaks it. A policy trained at one N specialises to that density, in both directions.

### Mixed N and attention (started 2026-12-02)

| Run | Network | N in training | Iterations | Device | Validation |
| --- | --- | --- | --- | --- | --- |
| `phase2_mixed_mlp` | 2 × 64 MLP, 6 neighbours + 6 goals | uniform 6–24 per batch | 50,000 | CPU (2.7 h) | N = 6, 12, 18, 24 × 50 (`data/phase2_val_50.pt`) |
| `phase2_mixed_attn` | attention, nearest 12 drones + 12 goals | uniform 6–24 per batch | 20,000 | Colab GPU (pending) | N = 6, 12, 18, 24 × 50 |
| `phase2_n12_attn` | attention, nearest 12 drones + 12 goals | 12 | 20,000 | Colab GPU (pending) | N = 12 × 200 |

The attention runs were first started locally (Apple GPU and CPU), then stopped after ~1,000 iterations because they slowed the machine down; they run in [notebooks/colab_attention.ipynb](../notebooks/colab_attention.ipynb) instead.

**Mixed-N MLP result** (best checkpoint at iteration 48,600; no retraining for the other sets; Phase 4 sets, whose N = 6 and N = 12 family scenes are the validation scenes):

| N | Training families | Glyphs | Unseen families | Final error (families) | Collisions (families) | Formed (families) |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 71.0% | 56.7% | 59.1% | 0.093 m | 0 | 44% |
| 12 | 62.3% | 56.4% | 46.4% | 0.109 m | 6 | 26% |
| 16 | 67.1% | 57.1% | 55.3% | 0.092 m | 13 | 24% |
| 20 | 66.9% | 61.9% | 57.3% | 0.087 m | 46 | 22% |
| 24 | 61.7% | 60.8% | 57.9% | 0.073 m | 129 | 14% |

- **One policy now works at every size:** 62–71% on training shapes from N = 6 to 24, where every single-N policy collapsed away from its own N (N = 6 policy: 21–28% at N ≥ 12; N = 12 policies: 3–28% at N = 6).
- **But it is far from the target everywhere,** and well below single-N training at the small end (71% at N = 6 vs 99.7%). It roughly matches the best 6-neighbour N = 12 policy at N = 12 (62.3% vs 66.8%).
- Validation climbed slowly: best 52.2% by 10k, 58.1% by 20k, 60.8% by 30k, 62.2% by 40k, 64.7% at 48.6k.
- Likely limits: partial view at N ≥ 12 (the 6-neighbour ceiling seen at N = 12) and one set of raw-distance inputs having to cover goal spacings from ~1.3 m (N = 6) to ~0.36 m (N = 24).

**Attention network** ([swarm/policy.py](../swarm/policy.py), `AttnPolicy`, `policy.arch: attention`):
- Each sensed drone (dx, dy, dvx, dvy) and each sensed goal (dx, dy, taken) becomes a 64-dim token, through a per-type 2-layer SiLU MLP.
- The drone's own velocity, embedded the same way, is the query. One 4-head attention layer pools the tokens.
- Empty slots (fewer drones or goals than 12) are masked out instead of read as zeros. A test checks that adding more empty slots leaves the action unchanged.
- Head: [query, pooled] → 64 → 64 → 2, a = a_max · tanh per axis.
- The input size no longer ties the network to one N, and the output does not depend on the order of the sensed drones and goals.
- About 10× slower per step than the MLP (24 tokens per drone), hence 20,000 iterations. Apple GPU and CPU speeds were about the same (0.9 vs 1.05 s per iteration).

**Pending:** the two attention runs (Colab).
