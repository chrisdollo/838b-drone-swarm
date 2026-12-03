# Attempt 2 (Dec 1–3, 2026): N = 6 to 24, shapes only

Archived on 2026-12-03, when training was refocused on N = 16 only.

| Path | Contents |
| --- | --- |
| `docs/plan.txt` | The plan this attempt followed (Phases 1–6, N = 6–24) |
| `docs/phase2.md` | Shared policy: recipe search, N = 6 result (99.7%), N = 12 runs, full information (94.5% at N = 12), mixed N, attention setup. The *All training runs* table lists every run (0–22) |
| `docs/phase3.md` | Baselines at N = 6: Hungarian + PD, boids |
| `docs/phase4.md` | Generalization of the N = 6 policy across N and shapes |
| `docs/figures/` | Figures and GIFs of phases 2–4 |
| `notebooks/` | Phase 2–4 notebooks and the Colab attention runner |
| `swarm/`, `configs/`, `tests/` | Snapshot of the code as it was (includes `generalization.py` and the attention policy) |
| `data/` | The fixed validation/test sets used (N = 6, 12, 18, 24 and Phase 4 sets) |
| `runs/` | Checkpoints and logs (not in git) |
| `colab_code.zip` | Code bundle for the Colab notebook |

The notebooks resolve paths from the project root, so they read and write the main `docs/`, `data/` and `runs/`, not these copies. To re-run one, copy this folder's `swarm/`, `configs/`, `data/` and `runs/` back to the root first.
