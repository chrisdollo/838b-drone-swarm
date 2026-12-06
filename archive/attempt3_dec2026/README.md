# Attempt 3: N = 16 runs not chosen for Phase 2 (2026-12-03 to 2026-12-06)

The third attempt fixed the swarm at N = 16. Its chosen policy is now Phase 2 (`runs/phase2/seed0`, [docs/phase2.md](../../docs/phase2.md)). This folder keeps the runs that led to it. [docs/process.txt](../../docs/process.txt) has one entry per run (A3-1 to A3-7).

| Path | Contents |
| --- | --- |
| `runs/run1_8nearest_5s/` | Run 1 (A3-1): 8 nearest drones + all 16 goals, 5 s flights, collision weight 10. 69.2% validation at 5 s. |
| `runs/run2_fullview_5s/` | Run 2 (A3-2): all 15 drones + all 16 goals, 5 s, weight 10. 91.7% validation at 5 s, 96.6% flown 10 s. The browser demo (`demo/`) still flies this policy. |
| `runs/10s/full/` | A3-7: run 2's setup trained on 10 s flights. Stopped at 27.2k. |
| `runs/10s/full_barrier/` | A3-5: inverse barrier penalty, weight 0.1. Collapsed at 13.5k after a gradient spike; stopped at 18k. |
| `runs/10s/full_ramp100/` | A3-6: collision weight ramped 0 → 100 over the first 20k iterations. Stopped at 17.7k with no best.pt (best was only tracked from 20k). |
| `runs/10s/radius1m/` | A3-3: sees only drones and goals within 1 m. Stopped at 16.1k. |
| `runs/10s/coll100_stopped18k_gpu/` | The chosen run (A3-4) as it was when stopped on the cluster at 18k, before it resumed with gradient clipping. |
| `runs/10s/slurm_logs/` | Cluster logs of the four GPU runs (array tasks 0 radius, 1 weight 100, 2 barrier, 3 ramp). |
| `docs/phase2.md` | The previous version of the Phase 2 file: runs 1 and 2, and both flown 10 s. |
| `docs/figures/phase2/` | Figures for runs 1 and 2 (`n16`, `n16_full`); 5 s vs 10 s numbers; run 2 in Crazyflow. |
| `docs/figures/10s/` | Validation curves of the 10 s runs up to 15k, and the test evaluation of their best checkpoints. |
| `scripts/`, `slurm/`, `watcher.txt` | The watcher that compared the 10 s runs every 500 iterations, its plotting script, and the cluster job. |

All runs use seed 0 and the code in `swarm/`. Overrides are in each run's `train.out`/`train.log` header and in `log.json`. The archived scripts point at the old paths (`runs/10s/...`), so they don't run as they are.
