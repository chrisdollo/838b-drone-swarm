# Phase 10: Robustness to drones knocked out mid-flight

**Status:** baseline and C done 2026-12-16 (tested with 10 s and 15 s flights); D started on the cluster 2026-12-16 and cancelled after about 300 iterations (8 min) on request. Phase 9 (depth camera, obstacles) is on standby.
**Question:** when drones are knocked out mid-flight and the shape is redrawn for the survivors, how well does the 3D policy re-form it, and does training with knock-outs make it better?

## Motivation

A real swarm loses drones: battery, collisions, hardware faults. The 3D policy (Phase 7 B_scratch, flown in Phase 8) was only ever trained with exactly 16 drones. This phase measures what happens when 1–4 of them disappear in flight, then trains for it.

## Setup (decided 2026-12-16)

**Knock-out model.**
- At one moment per scene, m drones are knocked out. They freeze, and from then on no drone observes them and no loss or metric counts them.
- At that same moment the **shape is redrawn for the survivors**: the same placed shape, with as many goal points as live drones (16 − m), from the same goal sampler.
- The loss and the metrics match live drones to the new goals.

**Policies.**

| Name | What | Inputs | Training |
| --- | --- | --- | --- |
| **B (baseline)** | Phase 7 B_scratch, unchanged | All 15 others + all 16 goals, world axes (157). Knocked-out drones and unused goal slots read as zeros. | None |
| **C: B fine-tuned** | B_scratch fine-tuned with knock-outs | All 15 + all 16, plus a present flag per slot. The flag weights start at zero, so C starts out identical to B. | Fine-tune, knock-outs of 1–4 drones in flight |
| **D: from scratch, k nearest** | B's recipe from scratch | k nearest drones + k nearest goals | From scratch, knock-outs of 1–4 drones in flight |

**Training (decided 2026-12-16)** ([swarm/train10.py](../swarm/train10.py)):

Common to C and D:
- **Scenes:** the Phase 7 3D mix (no obstacles), from the Phase 9 generator with knock-outs on.
  - **0–4** drones knocked out per scene, uniformly, at a time drawn uniformly from 1–6 s, so some scenes keep practising plain formation.
  - The shape is redrawn for the survivors, so there are always as many goals as live drones.
  - A shape that cannot be drawn with that many points is swapped for another training shape (the cube below 12 points).
- **Loss:** Phase 7 B's loss, counted over live drones and live pairs only:
  - shape
  - collision, weight 100
  - acceleration 0.01, jerk 0.001, stop 1
  - closest-approach contact term, weight 10
- **Validation:** 200 scenes, N = 16, knock-outs as in training (`data/val10_v1_200.pt`), every 100 iterations.
- **Checkpoint selection:** `best.pt` = highest coverage among checks with contact ≤ 5%, as for B.

| | C | D |
| --- | --- | --- |
| Start | From B_scratch, first layer widened for the present flags (flag weights 0) | From scratch |
| Inputs | All 15 drones + all 16 goals, with flags (188) | k = 8 nearest drones + 8 nearest goals, with flags (99) |
| Drones at the start | 16 | Uniform over 12–20 per batch, so the policy handles any swarm size (tested at 16) |
| Iterations | 10k | 40k |
| Learning rate (Adam, cosine) | 3e-4 → 3e-5 | 3e-3 → 3e-4 |
| Where | Mac CPU, started 2026-12-16 | Cluster, one RTX A4000 (job 8977378, `slurm/phase10_D.sbatch`); cancelled 2026-12-16 at about it 300 |

**Knock-out test set** ([swarm/phase10.py](../swarm/phase10.py) `build_knockout_test`, cached in `data/knockout_test3d_n16_5x25.pt`):
- The Phase 7 test items, with new random placements: held-out characters × 5, held-out 2D shapes × 25, and test-only 3D families × 25.
- Each scene has one start layout, one knock-out time drawn uniformly from 1–6 s, and one random order of drones.
- It is flown with m = 0, 1, 2 and 4 knocked out (the first m in that order). The four sets differ only in the knock-out.
- The held-out "P" cannot be drawn with 12 points, so it is left out: 185 scenes.
- 10 s flights, a_max 2 m/s² (as in Phase 7).

**Metrics.** All earlier metrics, computed on live drones against the goals in force at the end. Added:
- **Recovered:** the share of scenes where coverage of the redrawn shape reaches 95% and stays there.
- **Recovery time:** median time from the knock-out until that happens.

## Results

### Step 1: baseline (B_scratch, no retraining)

[scripts/eval_phase10_baseline.py](../scripts/eval_phase10_baseline.py), [figures/phase10/baseline.json](figures/phase10/baseline.json). 185 scenes.

| Knocked out | Coverage | Formed (≥ 95% at the end) | Time to form (median) | Contact | Closest pair (median) | Recovery time (median) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 98.2% | 84% | 5.12 s | 2.7% | 20.7 cm | — |
| 1 | 96.2% | 77% | 6.40 s | 2.7% | 20.6 cm | 3.05 s |
| 2 | 95.5% | 79% | 6.90 s | 2.7% | 20.9 cm | 3.20 s |
| 4 | 96.4% | 83% | 7.10 s | 2.7% | 20.9 cm | 3.33 s |

By knock-out time (share of scenes formed at 10 s):

| Knocked out | at 1–3 s (65 scenes) | at 3–4.5 s (71) | at 4.5–6 s (49) |
| --- | --- | --- | --- |
| 1 | 91% | 68% | 71% |
| 2 | 83% | 79% | 73% |
| 4 | 92% | 76% | 82% |

**Findings.**
1. **The unchanged policy already copes reasonably well.** Coverage falls by only 2–3 points (98.2% → 95.5–96.4%), and the survivors re-form the new shape in a median of about 3.1–3.3 s. The policy re-picks its goal every step from what it sees, so a redrawn shape is just a new set of goals to it.
2. **The cost is time, not safety.** No contacts happen after a knock-out: contact is 2.7% for every m, the same pre-knock-out contacts. The zero-filled slots ("a drone on top of me") don't make drones swerve into each other.
3. **Late knock-outs hurt most, because the 10 s flight runs out.** A knock-out at 3–6 s plus about 3 s of recovery ends close to 10 s, so 68–82% of those scenes form, against 83–92% for early knock-outs.
4. **More knock-outs is not clearly worse.** m = 4 does as well as m = 1. Fewer drones means fewer goals to share out and more room, which offsets the disruption. Differences of a few points here are within scene-to-scene noise.

What training has to improve is **recovery speed**: re-forming faster than about 3 s, especially after late knock-outs.

### Step 2: C (B fine-tuned with knock-outs)

**Training** (Mac CPU, 10k iterations in 1 h 47 min, about 0.64 s per iteration): validation every 1000 iterations in [runs/phase10/C_finetune/seed0/progress.txt](../runs/phase10/C_finetune/seed0/progress.txt).
- Over the first 4000 iterations, validation formed rose from 83% to 90–93%. After that it stayed flat.
- Contact rose from 2% to 2.5–4%.
- Recovery stayed at 2.75–3.05 s the whole time.
- best.pt = iteration 4000: 98.5% coverage, 93% formed, 3.5% contact on validation.

**Test** (the same 185 knock-out scenes as the baseline; [scripts/eval_phase10.py](../scripts/eval_phase10.py), [figures/phase10/results.txt](figures/phase10/results.txt)):

| Method | Knocked out | Coverage | Formed | Contact | Recovery (median) | Formed, knock-out at 4.5–6 s |
| --- | --- | --- | --- | --- | --- | --- |
| B (no retraining) | 0 | 98.2% | 84% | 2.7% | — | — |
| | 1 | 96.2% | 77% | 2.7% | 3.05 s | 71% |
| | 2 | 95.5% | 79% | 2.7% | 3.20 s | 73% |
| | 4 | 96.4% | 83% | 2.7% | 3.33 s | 82% |
| C best (it 4000) | 0 | 97.5% | 84% | 2.2% | — | — |
| | 1 | 96.4% | 81% | 2.2% | 3.15 s | 76% |
| | 2 | 96.2% | 83% | 2.2% | 3.30 s | 78% |
| | 4 | 96.6% | 86% | 1.6% | 3.30 s | 84% |
| C final (it 10000) | 0 | 98.2% | 88% | 3.2% | — | — |
| | 1 | 96.8% | 88% | 3.2% | 3.20 s | 86% |
| | 2 | 96.3% | 82% | 3.2% | 3.20 s | 78% |
| | 4 | 96.2% | 83% | 3.2% | 3.10 s | 78% |

**Findings.**
1. **Fine-tuning helps a little, and less than validation suggested.**
   - With knock-outs, C best forms 2–4 points more scenes than B and covers up to 0.7 points more.
   - C final forms 11 points more at m = 1, but is level with B at m = 2 and m = 4.
   - With 185 scenes, one scene is 0.5 points, so differences of a few points are close to noise.
2. **Recovery did not get faster.** It is about 3.1–3.3 s for both B and C. What training improved is the share of scenes that finish re-forming, mostly after late knock-outs: 71% → 76–86% at m = 1.
3. **Nothing breaks.** Without knock-outs, C is as good as B (coverage 97.5–98.2%), and contact stays at 1.6–3.2%.
4. **About 3 s may be close to the floor at a_max = 2 m/s².** Redrawing the shape moves every goal, so every survivor has to fly to a new point and settle within 10 cm. A centralized reference (Hungarian matching + PD, as in Phase 3) on the same knock-out scenes would show how much faster recovery can physically be.

### Step 3: the same test with 15 s flights (2026-12-16)

**Why:** redrawing the shape moves every goal, so a scene knocked out at 5–6 s has only 4–5 s left to re-form in a 10 s flight. Flying 15 s separates "can't re-form" from "ran out of time". The policies were trained on 10 s flights; nothing else changes. Script: `scripts/eval_phase10.py --seconds 15`; table in `docs/figures/phase10/results_15s.txt`.

| Policy | m | Coverage | Formed | Contact | Recovery | Formed, late knock-out (4.5–6 s) |
| --- | --- | --- | --- | --- | --- | --- |
| B (no retraining) | 0 | 98.6% | 89% | 2.7% | — | — |
| | 1 | 98.4% | 91% | 2.7% | 3.45 s | 92% |
| | 2 | 98.4% | 91% | 2.7% | 3.65 s | 92% |
| | 4 | 98.3% | 89% | 2.7% | 3.45 s | 90% |
| C best (it 4000) | 0 | 98.3% | 89% | 2.2% | — | — |
| | 1 | 98.3% | 91% | 2.2% | 3.55 s | 94% |
| | 2 | 98.6% | 94% | 2.2% | 3.45 s | 94% |
| | 4 | 98.6% | 92% | 1.6% | 3.40 s | 94% |
| C final (it 10000) | 0 | 99.2% | 92% | 3.2% | — | — |
| | 1 | 97.5% | 91% | 3.2% | 3.30 s | 92% |
| | 2 | 98.6% | 94% | 3.2% | 3.45 s | 94% |
| | 4 | 98.7% | 91% | 3.2% | 3.30 s | 98% |

**Findings.**
1. **At 10 s, most of B's failures after a knock-out were running out of time.** With 15 s, B re-forms 89–91% of scenes for every m, as often as with no knock-out (89%), and 90–92% after late knock-outs (71–82% at 10 s).
2. **B already handles knock-outs.** Losing 1–4 drones costs it no coverage (98.3–98.6% for every m) and adds no contacts: contact is the same 2.7% at every m.
3. **C's gain over B shrinks to 0–3 points formed**, about 0–6 scenes. That is within noise.
4. **Recovery medians rose a little (about 3.3–3.65 s)** because slow re-formations that were cut off at 10 s now count. Recovery is still not faster with C.
5. **The extra 5 s of hovering adds no contacts** for any policy.
