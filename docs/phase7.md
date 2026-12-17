# Phase 7: 3D shape formation (experiment)

**Status:** done 2026-12-12 (cluster jobs 8883140 and 8883141; results below).
**Question:** does the recipe carry over from 2D to 3D unchanged: the same simulator, network sizes, loss and training, with one more axis?

## Motivation

Every earlier phase is 2D. Real swarms fly in 3D, and 3D targets (a cube, a helix) cannot be flattened into a plane. This experiment checks whether the same recipe still reaches high coverage in 3D, and whether the Phase 4 contact term still removes near-crashes there.

## Setup (decided 2026-12-12)

**What changes from 2D.** Only the number of axes: the simulator, loss and metrics already worked in any dimension.
- Observation: own velocity (3), all 15 other drones (relative position and velocity, 6 each), all 16 goals (relative position 3 + taken flag): 157 inputs, against 110 in 2D. Output: a 3D acceleration, |a| ≤ 2 m/s².
- Same network (2 × 64, SiLU), loss, collision weight 100, gradient decay 0.92 /s, gradient clip 1.0, batch 32, 10 s flights, learning rate 3e-3 → 3e-4 cosine. No gravity (point mass, as in 2D).
- Starts uniform in a 4 × 4 × 4 m box, at least 0.15 m apart.

**Shapes** (16 goal points, same sampler as 2D: corners first, then even by arc length). Every placement: random size 1–2 m, uniformly random 3D rotation, centre within ±0.5 m.

| | Training | Test only |
| --- | --- | --- |
| 3D wireframes | cube, cylinder (two rings + 4 vertical edges), helix (2 turns), saddle ring (a circle bent into a saddle), two stacked rings, random 3D zigzag | cone (base ring + 4 lines to the apex), square pyramid, triangular prism |
| 2D content, tilted | the 9 training shape families, the 25 training characters | heart, star, hexagon; the 8 held-out characters |

Training batches: one third each (a 3D family, a tilted 2D shape family, random tilted characters). Validation: 200 scenes cycling the three kinds. Test: 190 scenes (each test-only 3D family and held-out shape × 25, each held-out character × 5).

**Methods** (one GPU each):
- **A: Phase 2 recipe, then fine-tune.** 40k iterations with no contact term (`runs/phase7/A_base`, best.pt = highest validation coverage). Then the Phase 4 w10 fine-tune from A's best.pt (`runs/phase7/A_finetune`): 10k iterations, 3e-4 → 3e-5, contact weight 10, best.pt = highest validation coverage among checks with contact ≤ 5%.
- **B: from scratch with the contact term.** 40k iterations with contact weight 10 from the start (`runs/phase7/B_scratch`), same selection as A's fine-tune.

```bash
J=$(sbatch --parsable slurm/phase7_3d.sbatch)                          # A_base + B_scratch
sbatch --dependency=afterok:${J}_0 slurm/phase7_3d_finetune.sbatch     # A_finetune after A_base
```

Code: [swarm/shapes3d.py](../swarm/shapes3d.py), [swarm/dataset3d.py](../swarm/dataset3d.py); `sim.dim=3 policy.dim=3` switches [swarm/train.py](../swarm/train.py) to 3D.

## Results

**Training** (cluster GPU, about 0.62 s per iteration): A_base and B_scratch took about 7 h each for 40k iterations, and A_finetune took 1.7 h for 10k. The best checkpoints come from A_base at iteration 33900, A_finetune at 7100 and B_scratch at 34000.

- A_base's validation coverage reached about 99% by 10k iterations and stayed at 99.2–99.8%. Contact never dropped: it stayed at about 50–55% of scenes for the whole run, with the closest pair at about 9.5 cm (median), the same as the 2D Phase 2 policy.
- In A_finetune, contact fell from 53% to about 10% within the first 1000 iterations and to 4–7% after that. Validation coverage stayed at 99.0–99.8% throughout.
- B_scratch's contact stayed at 0.5–2.5% in the second half of training. Its coverage varied more from check to check (97.3–99.4%).

**Evaluation** ([scripts/eval_phase7.py](../scripts/eval_phase7.py), Mac CPU, 10 s flights, N = 16; raw numbers in [figures/phase7/results.json](figures/phase7/results.json)). Contact = share of scenes where some pair is ever closer than 10 cm; collisions = pair-steps closer than 15 cm per scene. Hungarian + PD is the centralized reference (it is told every drone's goal) and uses the gains tuned in 2D in Phase 3.

| Test set (190 scenes) | Coverage | Formed | Time to form | Collisions | Contact | Closest pair (median) | Effort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A_base | 99.1% | 93% | 5.05 s | 22.1 | 56.3% | 9.3 cm | 0.48 |
| **A_finetune** | **99.2%** | **95%** | **4.90 s** | 2.5 | 5.3% | 21.3 cm | 0.43 |
| B_scratch | 98.1% | 89% | 5.45 s | **0.9** | **2.6%** | 20.1 cm | 0.44 |
| Hungarian + PD | 100% | 100% | 5.05 s | 0.8 | 0% | 34.3 cm | 0.03 |

On validation (200 scenes), the same order holds: A_base 99.9% coverage with 53.5% contact, A_finetune 99.9% with 3.5%, B_scratch 99.1% with 1.5%.

**By kind of test content** (coverage / contact):

| | Held-out characters (40) | Held-out 2D shapes (75) | Held-out 3D shapes (75) |
| --- | --- | --- | --- |
| A_base | 99.7% / 80.0% | 99.1% / 57.3% | 98.8% / 42.7% |
| A_finetune | 98.4% / 15.0% | 99.1% / 5.3% | **99.8% / 0%** |
| B_scratch | 98.0% / 7.5% | 98.2% / 2.7% | 98.2% / 0% |

**By test family** (coverage / contact, 25 scenes each): cone A_finetune 100% / 0% (A_base 97.2% / 56%), pyramid 99.5% / 0%, prism 99.8% / 0%, heart 100% / 0%, hexagon 99.5% / 4%, star 97.8% / 12%. B_scratch's weakest family is star at 96.2%, and its contact is 4% or less on every family.

**Findings.**
1. **The recipe carries over to 3D unchanged.** With only the input and output sizes changed, the policy forms unseen 3D wireframes (cone, pyramid, prism) at 98.8–99.8% coverage, close to the 2D numbers (Phase 4 test set: 98.9%).
2. **The contact problem also carries over, and so does the fix.** Without the contact term, about half of the scenes have a near-crash, the same as in 2D. The Phase 4 fine-tune cuts test contact from 56% to 5% without losing coverage (99.1% → 99.2%), and the median closest pair goes from 9 cm to 21 cm.
3. **Two-stage training beats training with the contact term from the start on coverage; training from the start wins on safety.** A_finetune covers 1.1 points more on test, forms 6 points more scenes and forms them 0.55 s sooner. B_scratch has half the contact (2.6% vs 5.3%) and a third of the collisions. A_finetune also took less compute: 40k + 10k iterations, but the 40k base run could be shared with a policy that has no contact term.
4. **Tilted characters are the hardest case.** Their strokes are closest together, so contact is highest there for every policy (A_finetune 15%, B_scratch 7.5%). 3D wireframes are the easiest: their goals are spread through space, and both contact-trained policies have no contact on them.
5. **Hungarian + PD remains the upper bound.** It is centralized (every drone knows its assigned goal) and uses about 15× less effort.

**Status:** done 2026-12-12. Recommended 3D policy (not yet decided): A_finetune, for higher coverage at about 5% contact. B_scratch is the alternative if contact matters more than coverage.
