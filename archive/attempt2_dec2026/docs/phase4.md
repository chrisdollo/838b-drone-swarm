# Phase 4: Generalization (swarm size and shape)

**Status (2026-12-03):** the N = 6 policy evaluated at every N and on every shape set. Policies trained at N = 12 and on mixed N, and how they transfer across N, are in [phase2.md](phase2.md) (training sections and the [All training runs](phase2.md#all-training-runs) table).
**Done when (plan.txt):** coverage results are recorded for every shape set and N.

## Motivation

Phase 2 trained the policy only at N = 6, on 8 geometric families, and it reached 99.7% coverage there. A shared, local policy should, in principle, work for any swarm size and any shape: every drone only sees its 6 nearest drones and 6 nearest goals, whatever N is. Phase 4 tests whether it actually learned something that transfers, or only how to solve "6 drones on a convex outline".

## Setup

### Decisions (agreed 2026-12-02)

| Item | Decision |
| --- | --- |
| Policy | the 3 Phase 2 seeds (trained at N = 6 only), **run as-is, no retraining**; mean ± std over seeds |
| Swarm sizes | N = 12, 16, 20, 24, plus N = 6 as the reference |
| Training families | new random draws of the 8 Phase 2 families, 50 scenes per N (the Phase 2 validation generator, seed 1000, so the N = 6 row is the exact Phase 2 validation set) |
| Font glyphs | A–Z, 0–9, every glyph that fits at that N, 5 start layouts each (the Phase 2 test generator, seed 2000; the N = 6 row is the exact Phase 2 test set) |
| Unseen families | **star, heart, spiral, open polyline**, 25 scenes per family per N (seed 4000) |
| Placement | as in training: size 1–2 m, random rotation, centre ± 0.5 m, starts in the 4 × 4 m box, corners-first goal points |
| Baselines | not flown here (policy only) |
| Plan | Phase 4 renamed from "Robustness" to this; drone removal and sensor noise dropped |

The new families ([swarm/shapes.py](../swarm/shapes.py)):

| Family | Definition |
| --- | --- |
| star | 5-pointed star outline, 10 corners (outer radius 1, inner 0.4). Can't be drawn at N = 6 (more corners than drones), so N = 6 has 75 unseen scenes instead of 100. |
| heart | classic parametric heart (x = 16 sin³t, y = 13 cos t − 5 cos 2t − 2 cos 3t − cos 4t), half-width 1; corners at the top cusp and the bottom point |
| spiral | open Archimedean spiral, 1.5 turns, from the centre out to radius 1; corners at the two ends |
| polyline | open zig-zag of 3–5 segments, x evenly spaced from −1 to 1 (never self-crossing), y uniform in ±0.6 |

![The unseen families at every N](figures/phase4/unseen_shapes.png)

Code: [swarm/generalization.py](../swarm/generalization.py) (`uv run python -m swarm.generalization`, about 15 s; sets cached in `data/phase4_*.pt`, results in `runs/phase4/results_<runs>.json`; `--runs phase2_n12` evaluates the N = 12 policies) · Notebook: [notebooks/phase4.ipynb](../notebooks/phase4.ipynb)

## Results

### Coverage by swarm size (mean ± std over 3 seeds)

| N | Training families | Font glyphs | Unseen families |
| --- | --- | --- | --- |
| **6** (trained) | **99.7 ± 0.3%** | **88.7 ± 3.2%** | **87.0 ± 2.0%** |
| 12 | 23.0 ± 1.7% | 35.6 ± 4.8% | 32.7 ± 4.9% |
| 16 | 21.3 ± 2.7% | 32.2 ± 2.8% | 37.2 ± 0.8% |
| 20 | 25.1 ± 1.3% | 32.1 ± 1.5% | 38.3 ± 1.7% |
| 24 | 27.5 ± 3.9% | 34.0 ± 2.1% | 33.4 ± 1.5% |

| N | Final error (families / glyphs / unseen) | Collisions, pair-steps (families / glyphs / unseen) | Formed (families / glyphs / unseen) |
| --- | --- | --- | --- |
| 6 | 0.029 / 0.061 / 0.060 m | 0.3 / 0.8 / 1.7 | 98% / 74% / 65% |
| 12 | 0.218 / 0.168 / 0.177 m | 19 / 16 / 20 | 1% / 2% / 1% |
| 16 | 0.206 / 0.166 / 0.151 m | 32 / 46 / 61 | 0% |
| 20 | 0.179 / 0.151 / 0.139 m | 80 / 110 / 121 | 0% |
| 24 | 0.154 / 0.135 / 0.132 m | 180 / 189 / 251 | 0% |

![Coverage, final error and collisions vs N](figures/phase4/generalization_vs_n.png)

![Coverage by family at N = 6 and N = 24](figures/phase4/coverage_by_family.png)

### What it shows

- **New shapes: yes, at the trained swarm size.** At N = 6 the policy covers 87% of goals on shapes it never saw in any form (heart 95%, spiral 88%, polyline 78%), about the same as on font glyphs (89%). What it learned about shapes transfers.
- **Bigger swarms: no.** From N = 12 up, coverage drops to 21–38% for every shape set, including the training families, and almost no scene forms. Collisions grow with N (180–250 pair-steps at N = 24). It is not getting worse with N beyond 12: it fails at 12 already.
- **Why (checked on the training families, seed 0):**
  - At N = 6 every drone sees all 6 goals and its 5 teammates; the 6th neighbour slot is **always zero-padded**. From N = 8 that slot is a real drone, an input the network has never seen. Goals are also much closer together than in training: median goal spacing 1.32 m at N = 6, 0.71 m at N = 12, 0.36 m at N = 24.
  - Drones don't settle: mean speed at 5 s is 0.01 m/s at N = 6, but 0.27 m/s at N = 12 and 0.17 m/s at N = 24.
  - About 18% (N = 12) to 22% (N = 24) of drones end with the same nearest goal as another drone, against 0% at N = 6.
- So the policy learned a strategy for **sparse scenes** (few, far-apart goals and neighbours). Dense swarms are outside its training data, and it would need to be trained at those sizes (Phase 2's original target of N = 6–24).

### Flights (seed 0, real time, 5 s)

| Unseen at N = 6 | | |
| --- | --- | --- |
| ![](figures/phase4/heart_n6.gif) | ![](figures/phase4/spiral_n6.gif) | ![](figures/phase4/polyline_n6.gif) |

| Bigger swarms | | | |
| --- | --- | --- | --- |
| ![](figures/phase4/star_n12.gif) | ![](figures/phase4/pentagon_n12.gif) | ![](figures/phase4/heart_n24.gif) | ![](figures/phase4/circle_n24.gif) |

