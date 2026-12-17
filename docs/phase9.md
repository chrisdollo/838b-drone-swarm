# Phase 9: Depth camera for obstacle avoidance, and robustness to losing drones

**Status:** planned 2026-12-16; put on standby, then restarted the same day as runs E1 and E2, which replace runs 1–4. E1 finished (15k iterations), E2 finished (25k iterations, 17:02 EST). E3 (obstacle contact weight 10) collapsed and was cancelled; E3b (weight 1) finished (15k iterations, 17:37 EST). E2b (E2 continued from final.pt for 15k more iterations, 3e-4 → 1e-5) finished 2026-12-17 01:30 EST and is the best Phase 9 policy. No jobs are running.
**Question:** can a forward depth camera, added to the 3D policy's relative-state inputs, let the swarm fly around obstacles to its shape without losing formation quality? And can the same policy keep forming the shape when drones are knocked out mid-flight?

## Motivation

The Phase 7/8 3D policy forms shapes with 16 drones at about 98% coverage and few contacts, but only in empty space and only with exactly 16 drones. A deployable swarm needs two more things:

1. **Obstacle robustness.** Drones must find their way around things between them and their goals. Following *Back to Newton's Laws* (Zhang et al., arXiv 2407.10648; code HenryHuYu/DiffPhysDrone), each drone gets a low-resolution forward depth image, rendered by ray casting in our differentiable simulator. As in their work, the image is an input only: no gradient flows through the rendering. Gradients flow through the dynamics, as in every earlier phase.
2. **Robustness to losing drones.** If drones are knocked out, the rest should re-form the shape at the new size. A k-nearest observation with "present" flags works for any number of drones. Training with mid-flight knock-outs teaches the policy to use it.

Real hardware and sim-to-real transfer are out of scope for this phase.

## Restart: runs E1 and E2 (decided 2026-12-16)

Phase 10 showed that the all-drones observation with present flags already handles knock-outs (B loses nothing with 1–4 drones gone). So the camera's job here is **obstacles**, and the k-nearest runs (2, 3) are dropped. Runs 1–4 below are replaced by:

| | **E1: B + depth branch** | **E2: Back to Newton-style, from scratch** |
| --- | --- | --- |
| Network | B_scratch's MLP (64, 64, world frame). Back to Newton's CNN (32/64/128) on the depth image adds into B's first hidden layer through a projection that starts at zero, so E1 starts as an exact copy of B. | Back to Newton's CNN + state branch → GRU(192) (`DepthPolicy`, heading frame) |
| State inputs | All 15 drones + all 16 goals with present flags (the Phase 10 C layout, 188), plus cos/sin of the camera heading: 190 | All 15 + all 16 with flags (run 4's layout, 188) |
| Start | Fine-tuned from B_scratch | From scratch |
| Optimizer | Adam 3e-4 → 3e-5 cosine (as C) | AdamW 1e-3 → 1e-5 cosine (their settings) |
| Iterations | 15k | 25k, then continued if still improving |
| Validation | Every 250 | Every 500 |
| a_max | 2 m/s² (B's) | 2 m/s² |
| Where | Cluster, one RTX A5000 (job 8978320_0) | Cluster, one RTX A5000 (job 8978320_1) |

**E3 (added 2026-12-16, job 8979209_2, third RTX A5000):** E1 with a stronger obstacle loss, because E1's obstacle contact stalled at about 52% from iteration 1,500 to 3,000. Same as E1 in every other setting (fine-tuned from B_scratch again, so E1 vs E3 isolates the loss). Added term, built like the Phase 4 drone contact term: 10 × sum over drones of max(0, 0.15 m − the drone's closest approach to any obstacle surface over the flight, while alive)², mean over scenes (`phase9.w_obst_contact`, `phase9.d_safe_obst`; `obstacle_contact_term` in [swarm/train9e.py](../swarm/train9e.py); test `test_e3_obstacle_contact_term`). The per-step obstacle hinge (weight 100) stays. Why: the per-step hinge averages over all drones and steps, so one drone grazing an obstacle for a few steps barely moves it (about 0.024 against a shape loss of 0.23 in E1). At B (iteration 0) the new term is 0.13 × 10 = 1.35, against a shape loss of 0.25.

Common to all runs (changes from the plan below in bold):
- Camera, heading, obstacle types and sizes as below.
- **Obstacle kind drawn once per obstacle** (`phase9.fixed_kind`, data version 2). In version 1 it was redrawn on every placement try, so pillars, which fail the clearance checks more often, ended up only 19% of obstacles. Now 49%, still about 5 per scene (mean radius 0.24 m), 22% of scenes empty.
- Knock-outs: 0–4 drones at 1–6 s, shape redrawn for the survivors; start N = 16.
- 10 s flights, batch 32, gradient decay 0.92 /s, clip 1.0, full BPTT.
- **Loss:** B's loss on live drones **including the Phase 4 contact term (weight 10)**, plus the drone–obstacle hinge (0.15 m, weight 100).
- **Checkpoint:** `best.pt` = highest validation coverage among checks with drone contact ≤ 5% **and obstacle contact ≤ 5%**.
- Validation: `data/val9_v2_drop_200.pt` (200 scenes, N = 16, obstacles v2, knock-outs).

Code: [swarm/phase9e.py](../swarm/phase9e.py) (`BDepthPolicy`, `init_from_b`, `make_e2`, `rollout9e`), [swarm/train9e.py](../swarm/train9e.py) (`--run E1|E2`), [slurm/phase9_E.sbatch](../slurm/phase9_E.sbatch), progress table [scripts/progress9e.py](../scripts/progress9e.py) → `runs/phase9/E1/seed0/progress.txt`. Tests: `test_e1_starts_as_b_and_its_image_branch_learns` (E1 at start flies exactly like B in obstacle scenes with knock-outs; the loss reaches the image branch), `test_e2_rollout_matches_rollout9`.

**Speed (2026-12-16).** The first E1 job (plain PyTorch, RTX A4000) took 6.85 s per iteration and about 50 s per validation: about 30 h for 15k. It was cancelled at iteration 250 (files in `runs/phase9/E1_eager_aborted/`) and restarted with the changes below.
- **Profile** (`scripts/profile9e.py`, one iteration, A4000): rendering the depth images took 5.5 of 7 s. Every step casts 3,072 rays per drone for 512 drones against 12 obstacle slots (each tested as both sphere and pillar) and 16 drones, and plain PyTorch writes every intermediate array to GPU memory. Everything else (network, backward, matching, scene generation) took about 1.5 s.
- **Changes**, none of which change what is computed:
  1. `torch.compile` on the renderer (`scripts/bench_render.py`: 27.4 → 3.0 ms per step on an A4000, image difference 8e-5).
  2. `torch.compile` on the rest of the control step: observation, network, dynamics, heading (`scripts/bench_speed9e.py`: 6.09 → 1.27 s per iteration with change 1, → 0.89 s with both, A4000).
  3. The next batch of scenes (0.4–0.6 s on the CPU) is generated in a background process while the GPU trains. Same scenes as before: the generator state is passed along and saved in `last.pt`.
  4. RTX A5000 instead of A4000 (the class partition has only these two; the A5000 has 1.7× the memory bandwidth).
- **Check** (`scripts/check_compiled9e.py`, A5000): compiled vs plain, one batch. E1 4.05 → 0.68 s per iteration, E2 4.14 → 0.74 s. Positions after the first step agree to 1e-7 m; loss within 0.2%; gradient cosine 0.9975 (E1) and 1.0000 (E2). Over 10 s a few drones end up elsewhere: 16 of 512 drones (2 of 32 scenes) differ by more than 1 cm. That is the flights' sensitivity, not an error: nudging the plain run's start positions by 1e-6 m changes 12 drones (3 scenes) the same way.
- **In training:** about 0.81 s (E1) and 0.86 s (E2) per iteration, validation 5 s. E1 about 3.5 h, E2 about 6 h.

## Original setup (decided 2026-12-16; runs 1–4 superseded by E1/E2)

### Runs

| Run | Depth | Drones observed | Goals observed | Drop-out | Policy inputs besides the image |
| --- | --- | --- | --- | --- | --- |
| **0** | no | all 15 | all 16 | no | Baseline, no training: Phase 7 B_scratch (the Phase 8 "3D B" demo policy) flown in obstacle scenes |
| **1** | yes | all 15 | all 16 | no | 3 + 15 × 6 + 16 × 4 = 157 |
| **2** | yes | k = 8 nearest | k = 8 nearest | no | 3 + 8 × 6 + 8 × 4 = 83 |
| **3** | yes | k = 8 nearest, present flag | k = 8 nearest, present flag | yes; start N in [12, 20] | 3 + 8 × 7 + 8 × 5 = 99 |
| **4** | yes | all 15 slots, padded, present flag | all 16 slots, padded, present flag | yes; start N = 16 | 3 + 15 × 7 + 16 × 5 = 188 |

One seed per run at first; runs 1–4 train in parallel, one cluster GPU each.

### Depth camera (Back to Newton settings)

- Ray cast at 64 × 48 (W × H), max-pooled 4 × 4 to **12 × 16**. Horizontal field of view 78.8° (half-angle tangent 0.82, their multi-agent setting); vertical from the 4:3 aspect ratio. Camera pitched 10° up.
- Depth clamped to [0.3, 24] m. Network input 3 / depth − 0.6, plus Gaussian pixel noise σ = 0.02.
- The rays hit obstacles **and the other drones**: each drone is an ellipsoid with a horizontal radius of 0.15 m and a vertical semi-axis of 0.075 m (their values). A knocked-out drone is no longer drawn.
- Rendered every control step (0.05 s, 20 Hz). No gradient through rendering.

### Heading

Our drones had no yaw. The camera faces along a heading that follows the direction of horizontal velocity, through a first-order lag at rate 6 /s (their yaw rate). When the drone barely moves, the heading is held. The heading is outside the gradient, as in their code.

All other inputs (own velocity, neighbour offsets and velocities, goal offsets) are rotated into the **heading frame**: x forward and level, z up. The image and the numbers then agree on what "ahead" means.

### Network (Back to Newton architecture)

- Image branch: Conv(1→32, 2 × 2, stride 2) → Conv(32→64, 3 × 3) → Conv(64→128, 3 × 3), LeakyReLU(0.05) after each, then flatten (1024) → Linear(1024, 192).
- State branch: Linear(inputs, 192).
- Fusion: the two are added, then LeakyReLU, then a GRU cell (192).
- Head: Linear(192, 3), a 3D acceleration, squashed to |a| ≤ a_max as before.
- Their velocity-estimate output is dropped, because our drones observe their own velocity.

### Obstacles

- **Types:** spheres and vertical cylinders (closed-form distance and ray hits).
- **Count and size:** 0–12 per scene, radius 0.1–0.5 m.
- **Placement:** mostly in the space between the start box and the shape. No start position or goal inside an obstacle, and no goal within 0.3 m of one.
- About 20% of training scenes have no obstacles, so formation quality is maintained.

### Dynamics

- Same point mass as Phase 7.
- Flights **10 s** (200 steps), as in Phase 7. 15 s was planned for detours, but was cut on 2026-12-16 to reduce training time.
- **a_max 3 m/s²** (2 before), to leave room to dodge.

### Drop-out (runs 3 and 4)

- 0–4 drones are knocked out at one random time in [1, 6] s.
- A knocked-out drone vanishes: no longer observed, drawn or counted in the loss.
- At that moment the shape is redrawn with the same sampler for the remaining number of drones. The shape loss re-matches every step, so the targets update at once.

### Loss

Phase 7 loss unchanged, plus one new term:

- Hungarian shape loss.
- Pairwise drone collision: squared hinge, d_min = 0.15 m, weight 100.
- Acceleration weight 0.01, jerk 0.001, stop 1.0, as before.
- **New, drone–obstacle:** squared hinge on the distance from each drone to the nearest obstacle surface, d_min = 0.15 m, weight 100.

### Training

| Setting | Value |
| --- | --- |
| Optimizer | AdamW (weight decay 0.01), lr 1e-3 → 1e-5 cosine (their settings) |
| Iterations | 25k (50k planned; cut on 2026-12-16; the most promising runs are continued afterwards) |
| Validation | Every 500 iterations (100 before; changed on 2026-12-16 to reduce training time) |
| Batch | 32 (64–128 planned; cut on 2026-12-16 to reduce training time) |
| Gradient decay | 0.92 /s |
| Gradient clip | 1.0 |
| Backprop through time | Full |
| Curriculum | None; a density ramp is the fall-back if training stalls |
| Device | Cluster GPU |

## Metrics

**All earlier metrics stay** ([swarm/metrics.py](../swarm/metrics.py)): goal coverage, final error, collisions, share formed, time to form, contact (some pair closer than 0.10 m), and median closest pair.

**New:**

| Metric | Definition |
| --- | --- |
| Obstacle contact | Share of scenes where some drone's centre comes within 0.05 m of an obstacle surface (half a Crazyflie's width; matches the pairwise 0.10 m) |
| Obstacle collisions | Drone-steps closer than d_min = 0.15 m to an obstacle surface (the counterpart of `collisions`) |
| Median closest obstacle clearance | Per scene, the smallest drone–obstacle distance; median over scenes |
| Success | Share of scenes that form the shape with no drone–drone contact and no obstacle contact |
| Path efficiency | Path length flown ÷ straight-line distance to the final matched goal, mean over drones |
| Coverage after drop-out | Coverage of the redrawn shape at the end of the flight |
| Recovery time | Time from the knock-out until coverage of the redrawn shape stays ≥ 95% |

### Evaluation sets

All runs are evaluated on all sets that apply:

- Obstacle-free 3D test set (190 scenes; compare with Phase 7/8).
- Obstacle test set: the same shapes, with held-out obstacle layouts.
- Knock-out scenes: 1, 2 and 4 drones removed mid-flight.
- Runs 2 and 3 only: N = 8 and N = 24.

### Implementation (2026-12-16)

Code: [swarm/obstacles.py](../swarm/obstacles.py), [swarm/phase9.py](../swarm/phase9.py) (camera, heading, observation, network, rollout, loss, metrics), [swarm/dataset9.py](../swarm/dataset9.py), [swarm/train9.py](../swarm/train9.py), settings in the `phase9` section of [configs/default.yaml](../configs/default.yaml), checks in [tests/test_phase9.py](../tests/test_phase9.py). Earlier phases' code is untouched.

Details the setup above leaves open, as implemented:
- **Depth** is z-depth (distance along the camera axis), as a real depth camera reports.
- **Obstacles:**
  - Cylinders are infinite vertical pillars.
  - There is no ground or ceiling (the point mass has no gravity).
- **Initial heading:** toward the centroid of the goals.
- **Knock-outs:**
  - A knocked-out drone freezes in place, and nothing sees or scores it any more.
  - The shape loss matches only live drones to the redrawn goals.
  - The collision, acceleration, jerk and stop terms average over live drones (or live pairs) only.
- **Loss normalisation:** the drone–obstacle term is a mean over live drone-steps, while the pairwise term is a mean over pairs. At equal weight (100), one obstacle near-miss therefore weighs about (N − 1) / 2 ≈ 7.5 times more than one drone near-miss.
- **Shapes too small to draw:** the cube cannot be drawn with fewer than 12 points, nor the cylinder with fewer than 10, nor a few characters with 8–10. A scene whose shape cannot be drawn with N or N − m points switches to another random training shape. This only matters in run 3, whose drone counts go down to 8.
- **Obstacle placement, measured over 640 training scenes:**
  - About 5 obstacles per scene on average, with about 20% of scenes empty.
  - Only about 20% of placed obstacles are cylinders, not 50%. A full-height pillar fails the start and goal clearance checks far more often than a sphere does, which also shifts placed radii down (mean 0.25 m).
- **Validation:** 200 scenes with N = 16, obstacles as in training, and knock-outs when the run has them. Cached as `data/val9_v1_{drop,nodrop}_200.pt`.
- **Checkpoint selection:** `best.pt` = highest validation coverage, as before. `train.select=success` is also available: it picks the check with the most scenes that formed with no contact of either kind.

## Results

### B in obstacle scenes (E1 at iteration 0)
E1 at iteration 0 is B_scratch unchanged. On the validation set (200 scenes, obstacles v2, 0–4 knock-outs, 10 s): coverage 96.0%, formed 82%, drone contact 2.5%, **obstacle contact 64.5%**, success (formed with no contact of either kind) 27%, recovery 3.05 s. B forms the shape but flies through obstacles in about two thirds of scenes.


### E1 (finished 2026-12-16, 15k iterations, about 3.2 h on an RTX A5000)
Validation (200 scenes, obstacles v2, 0–4 knock-outs, 10 s); full table in `runs/phase9/E1/seed0/progress.txt`.

| Iteration | Coverage | Formed | Drone contact | Obstacle contact | Success |
| --- | --- | --- | --- | --- | --- |
| 0 (= B) | 96.0% | 82% | 2.5% | 64.5% | 27% |
| 3,000 | 95.9% | 81% | 2.5% | 51.5% | 38% |
| 11,000 (`best.pt`) | 97.4% | 84% | 1.5% | 42.0% | 48% |
| 15,000 (`final.pt`) | 96.9% | 86% | 2.5% | 43.5% | 46% |

- Obstacle contact fell from 64.5% to about 42–44%, and success rose from 27% to 46–48%, with formation quality kept (coverage 96–97%).
- Progress stalled from iteration 1,500 to 3,000 and stayed slow after; it levels off around 42–45% obstacle contact.
- No check reached ≤ 5% obstacle contact, so `best.pt` is simply the highest coverage (iteration 11,000).
- E2 (from scratch) passed it by iteration 4,500 on success and has about half its obstacle contacts.

### E2 (finished 2026-12-16, 25k iterations, about 5.9 h on an RTX A5000)
Validation as above; full table in `runs/phase9/E2/seed0/progress.txt`.

| Iteration | Coverage | Formed | Drone contact | Obstacle contact | Success | Recovery |
| --- | --- | --- | --- | --- | --- | --- |
| 3,000 | 66.0% | 20% | 10.0% | 31.5% | 12% | 4.35 s |
| 9,000 | 98.0% | 88% | 3.0% | 22.0% | 68% | 2.80 s |
| 15,000 | 99.1% | 96% | 0.0% | 19.0% | 76% | 2.53 s |
| 24,000 | 99.9% | 98% | 1.5% | 16.5% | 81% | 2.05 s |
| 25,000 (`final.pt`) | 99.8% | 98% | 3.0% | 17.5% | 79% | 2.05 s |

- The strongest depth policy: near-perfect shapes (98% formed, against B's 82% in the same scenes), obstacle contact down from B's 64.5% to 17.5%, success 79% against B's 27% and E1's 46–48%.
- It plateaued at about 19–22% obstacle contact from iteration 9,000 to 17,000; the low learning rate of the last third lowered it to 16.5–18% and raised success to about 80%. Recovery after a knock-out fell from 2.8 s to 2.05 s.
- **Use `final.pt`, not `best.pt`.** The random initial policy (iteration 0) had 0.5% obstacle contact because it never moved, so it was the only check to pass the ≤ 5% contact gate, and `best.pt` holds it. No later check passed the gate. `final.pt` (iteration 25,000) is the checkpoint to evaluate; `last.pt` holds the same weights plus the optimiser.

### E3 and E3b (E1 plus an obstacle contact term)
E3 (weight 10) collapsed: the obstacle term (about 1.35) dwarfed the shape loss (about 0.25), and clipped gradients drove coverage to 18%; it was cancelled at about iteration 8,750. E3b uses weight 1. Finished 2026-12-16 17:37 EST, 15k iterations, about 3.5 h on an RTX A5000; full table in `runs/phase9/E3b/seed0/progress.txt`.

| Iteration | Coverage | Formed | Drone contact | Obstacle contact | Success | Closest obstacle (median) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (= B) | 96.0% | 82% | 2.5% | 64.5% | 27% | −0.075 m |
| 1,500 | 67.5% | 16% | 5.0% | 45.0% | 14% | 0.069 m |
| 7,500 | 88.2% | 54% | 1.5% | 19.5% | 46% | 0.128 m |
| 12,000 | 91.6% | 62% | 3.5% | 16.5% | 52% | 0.133 m |
| 15,000 (`final.pt`) | 93.6% | 70% | 1.5% | 15.5% | 60% | 0.135 m |

- The contact term works on obstacles: E3b ends with the lowest obstacle contact of any run (15.5%, against E2's 17.5% and E1's 43.5%) and the widest median clearance (13.5 cm).
- It costs shape quality. The term first knocked coverage from 96% to 67.5%, and after 15k iterations coverage (93.6%) and formed (70%) are still below B's. Both were still rising at the end, so a longer run would likely close more of the gap.
- **Use `final.pt`, not `best.pt`.** No check passed the ≤ 5% contact gate, so `best.pt` holds the highest-coverage check, which is iteration 0, that is, B itself.
- Overall, E2 is the best policy (79% success); E3b (60%) is second, ahead of E1 (46–48%) and B (27%).

### Test sets (2026-12-16)
`scripts/eval_phase9.py` (cluster job 8986014, about 8 min on an RTX A5000). Scenes: the Phase 10 knock-out test set (185 held-out test items: held-out characters, held-out 2D shapes and TEST_3D families; m = 0, 1, 2, 4 knocked out at 1–6 s, shape redrawn), as it is ("no obstacles") and with obstacles added as in training (v2, seed 9009: 4.9 per scene, 21% of scenes empty, 46% pillars; `data/obstacle_test3d_n16_5x25.pt`). One obstacle layout per item, shared by every m. Checkpoints: B (= E1 at iteration 0), E1 `best.pt`, E2 and E3b `final.pt`. Full tables: `docs/figures/phase9/test_results.txt` (10 s) and `test_results_15s.txt`.

10 s flights, averaged over m = 0, 1, 2, 4:

| Policy | Obstacles: coverage | formed | obstacle contact | success | No obstacles: coverage | formed | success | Recovery |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B | 96.6% | 81% | 69% | 26% | 96.6% | 81% | 80% | 3.05–3.33 s |
| E1 | 95.8% | 78% | 42% | 44% | 95.9% | 80% | 78% | 2.95–3.40 s |
| **E2** | **99.6%** | **98%** | 20% | **77%** | **99.8%** | **98%** | **98%** | **2.05–2.38 s** |
| E3b | 89.6% | 58% | 22% | 46% | 91.4% | 65% | 64% | 3.45–4.07 s |

- The validation ranking holds on held-out shapes: E2 first by a wide margin, then E1 and E3b, then B.
- E2 is better than B even without obstacles (98% vs 81% formed, 0–0.5% drone contact vs 2.7%, recovery 2.1–2.4 s vs 3.1–3.3 s), so the camera policy costs nothing in open space; it is the best policy of the project on the knock-out test set (Phase 10 C reached 89–94% formed with 15 s flights).
- Knock-outs barely matter for E2: 96–98% formed whether 0, 1, 2 or 4 drones are lost, and 94–96% when they are lost late (4.5–6 s).
- E3b's lowest obstacle contact on validation does not carry over: on the test set it is 22% against E2's 20%, with much worse shapes.
- At 15 s, B and E1 gain (most of their failures are running out of time, as in Phase 10) and E3b gains most (formed 58% → 74% with obstacles), but E2 loses 2–6 points of formed (99% → 92–96%): trained only on 10 s flights, it drifts slightly after forming. Obstacle contact does not change with flight length for any policy (contacts happen on the way).

### What are E2's obstacle contacts? (diagnosis, 2026-12-16)
`scripts/diagnose_obstacles9.py` (cluster job 8991007): E2 `final.pt` on the obstacle test set (740 scenes, 10 s, noise off); for every drone that comes within 5 cm of a surface, its first contact. Full output: `docs/figures/phase9/obstacle_diagnosis_E2.txt` (per-drone records in the `.json`).

- 150 of 740 scenes (20%) have a contact, 219 drones in all; two thirds of those scenes have a single contacting drone.
- **Contacts happen at the start of the flight.** Median 0.9 s (IQR 0.7–1.25 s), none after the shape first formed, only 5% after a knock-out. The contacting drone is still about 0.9 m from its goal.
- **They are shallow grazes.** Deepest point median 0.0 m from the surface (IQR −4 to +4 cm), 4 steps (0.2 s) within 5 cm.
- **Mostly spheres:** 81% of contacts, though spheres are about half of all obstacles.
- **Drones are moving steeply.** Speed 1.3 m/s, approach speed toward the surface 0.57 m/s, and 62% of the velocity vertical (median flight-path angle 38° from horizontal). The camera covers 42° above to 22° below the horizontal (±31.6° about a 10° upward pitch); 79% of contacting drones fly steeper than 22°.
- **Not crowding:** no other drone within 0.3 m (median 0).
- **Mostly seen, but late or partially:** 73% had the obstacle in view in the step before contact, 22% never saw it in the last 0.5 s; median 70% of the 10 steps in view (IQR 10–100%).
- Not a heading lag: the camera heading is within 5° of the horizontal velocity.

Reading: the remaining contacts come from the first second, when drones climb or dive steeply out of the start box toward a shape 1–2 m away, past obstacles placed on the start–goal lines. The camera's heading follows only the horizontal velocity and its vertical view is narrow, so a steep path skims spheres at the edge of, or outside, the image; the per-step hinge (15 cm) leaves about 0.25 s at the measured approach speed.

### E2 past 10 s: its memory drifts (found while porting it to the demo, 2026-12-17)
E2 `final.pt` in the browser demo's JavaScript port (checked against PyTorch: depth images, observations, actions and GRU state agree to 1e-6, and a 20-step closed-loop flight to 5e-7 m). The flights below use lag, drag and gravity, the demo's defaults; the ideal simulator gave the same picture. 4 scenes per shape, N = 16, no obstacles.

| What | GRU state kept | GRU state reset to zero |
| --- | --- | --- |
| Hold a formed helix or pyramid (coverage at 10 / 20 / 30 / 40 s) | 16 / 13–16 / 0–2 / 0–2 of 16 | 16 of 16 at every check (reset every 10 s) |
| New target (upright A) picked after a 10 s cube flight, 9 s later | 0–3 of 16 | 16 of 16 |
| 3 knocked out at 10 s, shape redrawn, 10 s later | 1–6 of 13 | 13 of 13 |
| 3 knocked out at 4 s (as in training), 10 s later | 12–13 of 13 | — |

- **E2 only works inside the 10 s horizon it was trained on.** It forms and holds the shape for 10 s, and its test numbers (all 10 s flights) stand. But its GRU state is never trained past 200 steps. After about 20 s it drifts far enough that the swarm leaves a formed shape, and reacts badly to anything new.
- **B (no memory) doesn't have this problem:** it retargets and recovers from late knock-outs at 13–16 of 16.
- The demo resets E2's state to zero on every new target, every knock-out and every 10 s of flight. A proper fix would be to train with longer flights or with retargets, or to reset the state on purpose as part of the method.

### E2b: E2 trained for longer (finished 2026-12-17 01:30 EST)
E2 continued from `final.pt` for 15k more iterations (fresh AdamW, 3e-4 → 1e-5 cosine; otherwise as E2; job 8989994_4, about 3.6 h). Validation table: `runs/phase9/E2b/seed0/progress.txt`.

- **Validation:** after an early dip from the higher learning rate (success 71% at iteration 1,500), it hovered at 15–19% obstacle contact and 78–82% success through the run, then ended at 99.7% coverage, 98% formed, 1.5% drone contact, **16.5% obstacle contact, 81% success** (E2: 17.5%, 79%). Recovery after a knock-out 1.90 s (E2: 2.05 s). `best.pt` is iteration 14,000 (100% coverage); use `final.pt` for consistency with E2.
- **Test sets** (added to `docs/figures/phase9/test_results{,_15s}.txt`), 10 s, averaged over m = 0, 1, 2, 4:

| | With obstacles: formed | Drone contact | Obstacle contact | Success | Without obstacles: formed | Success |
| --- | --- | --- | --- | --- | --- | --- |
| E2 | 98% | 1.1% | 20.3% | 77% | 98% | 98% |
| **E2b** | 98% | 1.8% | **15.9%** | **81%** | 98% | 98% |

- On held-out shapes the longer training lowers obstacle contact by about 4 points (20% → 16%) and raises success by about 4 points, with shapes and knock-out handling unchanged; drone contact rises slightly (one more scene in 185). E2b is the best Phase 9 policy.
- The 15 s drift after forming remains (formed 98% → 92–98% at 15 s, as for E2): longer training on 10 s flights does not fix it.
- The diagnosis above still applies: what is left are first-second grazes on steep climbs and dives, which more training on the same camera does not reach.

### E2b vs the baselines, and under realistic dynamics (2026-12-17)
Both on the knock-out test set without obstacles (185 scenes; m = 0, 1, 2, 4), 10 s, averaged over m.
- **Baselines** ([scripts/eval_baselines9.py](../scripts/eval_baselines9.py), [figures/phase9/baselines_test.txt](figures/phase9/baselines_test.txt)). Hungarian + PD re-matches the survivors at the knock-out; Boids is the tuned Phase 3 rule set in 3D.
  - Hungarian + PD: 99.7% coverage, 98% formed, 0% contact, recovery 3.8–4.2 s.
  - Boids: 95.1%, 76%, 8.8%, 4.4–4.6 s.
  - E2b: 99.8%, 98%, 0.5%, 2.2–2.3 s. It matches the centralized planner and re-forms about 1.7 s faster.
- **Realistic dynamics** ([scripts/eval_realistic9.py](../scripts/eval_realistic9.py), [figures/phase9/realistic_test.txt](figures/phase9/realistic_test.txt); Phase 8 effects, no retraining, cluster job 8995445).
  - E2b keeps 98.9–100% coverage under every effect.
  - Lag alone: contact in about 49% of scenes (B: 31%).
  - Drag alone: 0%.
  - All three: 99.6% coverage, 96% formed, 6.5% contact, recovery 2.7 s (B: 95.5%, 76%, 1.6%, 3.7 s).
