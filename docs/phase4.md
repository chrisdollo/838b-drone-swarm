# Phase 4: Collision reduction

**Status:** done 2026-12-12. The full-length w10 rerun (`runs/phase4/w10_full`, it 7100) has 99.8% validation coverage with 3.0% contact (97% of scenes contact-free) and 98.9% / 0.9% on test; it is the demo's 2D policy. Crazyflow check done in Phase 8 (docs/phase8.md): 99.1% test coverage, 4.3% contact.
**Done when (decided 2026-12-11):** ≥ 95% of validation scenes with no pair of drones closer than 10 cm, at validation coverage ≥ 98.6% (Phase 2 minus 1 point); test results recorded, and the chosen policy checked in Crazyflow.

## Motivation

The Phase 2 policy forms shapes faster than both baselines, but two drones come within 10 cm in 55% of test scenes (Boids 4%, Hungarian + PD 0%). Measured on the Phase 2 policy (200 validation and 115 test scenes):
- **The collision term has almost no effect.** `max(0, 0.15 − d)²` averaged over 200 steps and 120 pairs adds 0.0002–0.0003 to a loss of about 0.13 (shape term 0.08). A brief near-crash adds almost nothing.
- **The contacts are crashes, not touches.** In a quarter of all scenes some pair comes within 3.1–3.7 cm (5th percentile 1.2–1.4 cm).
- **They happen in transit, not at the goals.** The median first contact is at 1.35 s (test) and 1.5 s (validation). The goals are at least 0.15 m apart, so the finished formation does not force contact.
- About 1.3 pairs per scene come closer than 12 cm.

## Setup (decided 2026-12-11)

- **New loss term (closest approach):** `w_contact × Σ_pairs max(0, d_safe − min_t d_ij)²` per scene, with d_safe = 0.12 m (contact radius 0.10 m plus a 2 cm margin). Each pair is penalized once, at its closest moment. On the Phase 2 policy it is about 5 × 10⁻³ per scene. The existing collision term (weight 100) stays.
- **Fine-tuning:** start from the Phase 2 policy (`runs/phase2/seed0/best.pt`), 10,000 iterations, learning rate 3e-4 → 3e-5 cosine, gradient clip 1.0. Everything else as in Phase 2 (batch 32, decay 0.92 /s, 10 s flights, same data).
- **Weights:** w_contact = 10, 30, 100, one cluster GPU each.
- **Selection:** validation every 100 iterations. Among the checks with coverage ≥ 98.6%, take the one with the fewest scenes with contact (ties: higher coverage). Every check is kept in `ckpts/`, so all three runs can be compared afterwards.

```bash
sbatch slurm/phase4.sbatch      # cluster, array 0-2 -> runs/phase4/w{10,30,100}/seed0
# one run locally:
uv run python -m swarm.train --seed 0 --resume --out runs/phase4/w30/seed0 --set train.init=runs/phase2/seed0/best.pt \
    train.iters=10000 train.lr=3.0e-4 train.lr_min=3.0e-5 train.select=contact train.keep_checkpoints=true loss.w_contact=30
```

Code: `closest_approach_penalty` in [swarm/losses.py](../swarm/losses.py); `train.init`, `train.select` in [swarm/train.py](../swarm/train.py); contact and closest pair added to [swarm/metrics.py](../swarm/metrics.py).

**Rerun (decided 2026-12-12): w10, full length.** The early-stopped w10 run lost coverage in the first 200 iterations (97.8%), then recovered to 99.5–99.7% by iterations 1300–1500 while the learning rate was still high. The rerun is the same w10 fine-tune from the Phase 2 policy, run to the full 10k iterations (3e-4 → 3e-5 cosine) with no early stopping and no ramp. best.pt = highest validation coverage among checks with contact ≤ 5% (`train.select=coverage_under_contact`). `sbatch slurm/phase4_w10full.sbatch` → `runs/phase4/w10_full/seed0`.

## Results

### Training (2026-12-11)

Early stopping replaced the planned 10k iterations (decided 2026-12-11): a run stopped once 1000 iterations passed without its lowest validation contact (among checks with coverage ≥ 98.6%) dropping by 1 point. A watcher on the cluster login node applied the rule ([runs/phase4/watch_phase4.py](../runs/phase4/watch_phase4.py); every check in `runs/phase4/track.tsv`).

| Weight | Stopped at | Selected (best.pt) | Val coverage | Val contact | Test coverage | Test formed | Test contact | Test closest (median) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Phase 2 | – | 40000 | 99.6% | 50.5% | 99.9% | 99% | 54.8% | 8.6 cm |
| 10 | 2100 | 1100 | 99.4% | 3.5% | 98.9% | 94% | 0.9% | 20.3 cm |
| 30 | 1400 | 400 | 99.1% | 2.0% | 98.6% | 89% | 3.5% | 21.1 cm |
| 100 | 2000 | 1100 | 98.8% | 0.5% | 97.2% | 84% | 0.9% | 21.2 cm |

All three meet the target on validation. The selection rule picks w100 (fewest validation contacts), but it loses the most coverage on test.

### w10 rerun, full length (2026-12-12)

10,000 iterations, 70 minutes on one A4000 (job 8882010; log in `runs/phase4/phase4_w10full.out`). The first ~2000 iterations repeat the early-stopped run. After that, contact settles at 2.5–5% (mean 3.5% over the last 2000 iterations) and coverage varies between 98.6% and 99.8% (mean 99.2% over the last 2000). Selected: iteration 7100, the highest validation coverage among checks with contact ≤ 5%.

| Policy | Val coverage | Val formed | Val contact | Test coverage | Test formed | Test contact | Extended coverage | Extended formed | Extended contact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Phase 2 | 99.6% | 96% | 50.5% | 99.9% | 99% | 54.8% | 99.7% | 98% | 55.9% |
| w10, early-stopped (it 1100) | 99.4% | 96% | 3.5% | 98.9% | 94% | 0.9% | 98.7% | 93% | 3.6% |
| **w10, full (it 7100)** | **99.8%** | **98%** | **3.0%** | **98.9%** | **90%** | **0.9%** | **99.3%** | **95%** | **3.1%** |

- **Best fine-tuned policy on validation and on the extended set.** On validation it beats Phase 2 (99.8% vs 99.6%) at 3.0% contact. On the extended set it is 0.4 points below Phase 2, with contact at 3.1% instead of 55.9%. Time to form is 4.05 s, against 4.00 s for Phase 2 (early-stopped w10: 4.25 s).
- **On the 115-scene test set the gain doesn't show:** 98.9% coverage, the same as the early-stopped run. The upright held-out characters are the weak group (98.0%, 82.5% formed); held-out shapes reach 99.4%.

### Extended test set (2026-12-12)

580 scenes, N = 16, seed 4000, all random placements (decided 2026-12-12): the 9 training shape families × 20, the 25 training characters × 4, the held-out shapes × 20, the 8 held-out characters × 5 (random placement, unlike the upright test set), and 10 new families no method was trained or tuned on × 20: heptagon, octagon, plus sign, arrow, crescent, figure-eight, sine wave, zigzag, two separate circles, random concave blob. `uv run python scripts/eval_extended.py` → `docs/figures/phase4/extended.json`.

All 580 scenes:

| Method | Coverage | Formed | Time to form | Collisions | Contact | Closest (median) | Effort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Phase 2 policy | 99.7% | 98% | 4.00 s | 20.0 | 55.9% | 8.9 cm | 0.28 |
| Phase 4 w10 | 98.7% | 93% | 4.25 s | 2.8 | 3.6% | 19.3 cm | 0.24 |
| Phase 4 w30 | 98.4% | 91% | 4.20 s | 1.1 | 1.9% | 20.2 cm | 0.24 |
| Phase 4 w100 | 97.7% | 86% | 4.45 s | 0.5 | 0.7% | 21.0 cm | 0.23 |
| **Phase 4 w10, full** | **99.3%** | **95%** | **4.05 s** | **2.0** | **3.1%** | **19.8 cm** | **0.25** |
| Hungarian + PD | 100.0% | 100% | 4.80 s | 0.2 | 0.0% | 21.7 cm | 0.01 |
| Boids, tuned | 97.1% | 89% | 6.58 s | 1.2 | 3.3% | 17.5 cm | 0.37 |

By group, coverage / contact:

| Method | Train shapes (180) | Train chars (100) | Held-out shapes (60) | Held-out chars (40) | New families (200) |
| --- | --- | --- | --- | --- | --- |
| Phase 2 policy | 99.5% / 54% | 100.0% / 51% | 99.6% / 53% | 99.8% / 78% | 99.8% / 56% |
| Phase 4 w10 | 98.6% / 3% | 97.7% / 4% | 99.0% / 2% | 99.5% / 13% | 99.0% / 3% |
| Phase 4 w30 | 98.8% / 2% | 99.0% / 1% | 98.2% / 0% | 95.2% / 10% | 98.5% / 1% |
| Phase 4 w100 | 98.4% / 1% | 97.8% / 0% | 95.7% / 0% | 95.9% / 0% | 98.1% / 2% |
| **Phase 4 w10, full** | 99.2% / 2% | 99.6% / 4% | 98.9% / 0% | 99.2% / 10% | 99.4% / 3% |
| Hungarian + PD | 100% / 0% | 100% / 0% | 100% / 0% | 100% / 0% | 100% / 0% |
| Boids, tuned | 97.0% / 2% | 97.2% / 2% | 99.7% / 5% | 87.3% / 10% | 98.3% / 3% |

- **Every fine-tuned policy meets the 95% no-contact target on the extended set** (w10 96.4%, w30 98.1%, w100 99.3% of scenes without contact).
- **The policies generalize to shapes they never saw.** On the 10 new families the Phase 2 policy reaches 99.8% and the fine-tuned ones 98.1–99.0%, as well as on training content. No new family is below 94.7% for any policy.
- **The trade-off is monotone in the weight:** more weight, fewer contacts, less coverage and fewer formed scenes. Time to form grows by 0.25–0.45 s over Phase 2; effort drops slightly.
- **Weak spot: held-out characters at random placements** (40 scenes). w10 and w30 still have contact in 10–13% of them; w100 has none but forms only 78%.
- **Against Boids**, w10 and w30 have higher coverage and form 2.3 s faster with a similar contact rate; w100 has a lower contact rate at similar coverage.
