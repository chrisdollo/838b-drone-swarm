# Decentralized Swarm Shape Formation via Differentiable Simulation

CMSC 838B (Differentiable Programming) final project, UMD.

Every drone in a swarm (2D, and 3D in an extra experiment) runs the same small neural network on what it senses locally and outputs its own acceleration. There is no central controller and no fixed drone-to-goal assignment, so the swarm has to work out who goes where. The policy is trained by backpropagating a formation loss through a differentiable point-mass simulator over the whole flight.

**Framing:** we extend the recipe from *Back to Newton's Laws* (Zhang et al., 2024/2025), which uses point-mass differentiable simulation and temporal gradient decay, from swarm navigation to decentralized swarm **shape formation**.

## Design at a glance

| | |
| --- | --- |
| Swarm size | N = 16 drones, in 2D, and in 3D for the Phase 7 experiment (refocused 2026-12-03; earlier N = 6–24 attempts are archived) |
| Simulator | Point-mass dynamics in PyTorch, any number of axes, plain Newtonian physics (no drag, no lag, no gravity), dt 0.05 s, acceleration capped at 2 m/s² |
| Policy | One shared MLP (2 × 64, SiLU). Inputs: own velocity, relative positions and velocities of all 15 other drones, relative positions of all 16 goal points (sorted nearest first) with a "taken" flag each: 110 inputs in 2D, 157 in 3D. Output: acceleration, tanh-capped per axis |
| Goal assignment | None. Each drone picks again every step from what it sees, so knocked-out drones just leave gaps and the rest keep going. The Hungarian matching exists only inside the loss and the coverage metric |
| Loss | Squared distance to a one-to-one matched goal (Hungarian, recomputed every step) + collision penalty (< 15 cm, weight 100) + acceleration/jerk smoothness + stop term, over the whole 10 s flight. From Phase 4: + closest-approach term, weight 10, on any pair that gets closer than 12 cm during the flight |
| Training | Backpropagation through the 200-step flight with temporal gradient decay α = 0.92 /s (Back to Newton's Laws), gradient-norm clip 1.0, Adam with cosine learning rate. Phase 2: 40k iterations. Phase 4: 10k-iteration fine-tune of the Phase 2 policy with the contact term |
| Train / test | Train on 9 shape families and 25 characters (random size, rotation, offset); test on held-out characters (A G I J L P 1 2) and shapes (heart, star, hexagon), all seeded. Extended test set: 580 scenes, including 10 shape families no method was trained on. 3D: 6 training wireframes (cube, cylinder, helix, …), test on cone, pyramid and prism, plus the 2D content tilted in 3D |
| Metrics | Goal coverage (a matched drone within 10 cm), formed scenes, time to form, collisions (pair-steps < 15 cm), contact (scenes where a pair gets closer than 10 cm), closest pair, effort |
| Results | Phase 2: 99.6% validation / 99.9% test coverage, but drones touch (< 10 cm) in about half of the scenes. Phase 4 (fine-tuned, in the demo): 98.9% test coverage with 0.9% contact; 99.3% coverage with 3.1% contact on the extended set. Phase 7 (3D): fine-tuned 99.2% test coverage with 5.3% contact; trained with the contact term from the start 98.1% with 2.6% contact |
| Baselines | Hungarian assignment + PD (centralized: every drone is told its goal; 100% coverage, the upper bound); Reynolds-style rules + goal attraction (decentralized; 97.1% coverage on the extended set). A PPO policy is implemented (`swarm/ppo.py`), not yet trained |
| Demo | Browser demo ([demo/](demo/)): simulator and network in JavaScript, weights from JSON. The best policy, E2b (Phase 9, depth camera + GRU), flies 16 drones with lag, drag and gravity on (Phase 8 values). Knock out 1 or 3 drones (or click one): the survivors redraw the same shape and the HUD times the re-formation. Shapes are 3D wireframes or upright or randomly rotated letters and shapes. The earlier version (policy dropdown, obstacles, 2D mode) is at commit `f1b623e` |

The full plan is in [docs/plan.txt](docs/plan.txt).

## Phases

| Phase | Focus | Done when | Status |
| --- | --- | --- | --- |
| 1 | Differentiable simulator | Hand-set accelerations move drones correctly; gradients flow through a full rollout | ✅ Done, see [docs/phase1.md](docs/phase1.md) |
| 2 | Shared decentralized policy at N = 16 | ≥ 95% validation coverage at N = 16; test results recorded | ✅ Done, see [docs/phase2.md](docs/phase2.md) |
| 3 | Baselines | One metrics table compares all methods | 🟡 Classical baselines done (Hungarian + PD, Reynolds rules), see [docs/phase3.md](docs/phase3.md); PPO written and tested, not trained yet |
| 4 | Collision reduction | ≥ 95% of validation scenes with no pair closer than 10 cm, at validation coverage ≥ 98.6%; test results recorded; chosen policy checked in Crazyflow | ✅ Done, see [docs/phase4.md](docs/phase4.md): 99.8% validation coverage, 97% of scenes contact-free; 99.1% test coverage in Crazyflow |
| 5 | Web demo | Runs live in the browser | ✅ Done, see [demo/](demo/): E2b (Phase 9) with knock-outs, lag, drag and gravity |
| 6 | Report + presentation | Write-up, figures, GIFs | |
| 7 | Extra experiment: 3D | The same recipe forms 3D shapes; test results recorded | ✅ Done, see [docs/phase7.md](docs/phase7.md): 99.2% test coverage with 5.3% contact (fine-tuned), 98.1% with 2.6% (contact term from the start) |
| 8 | Realistic dynamics | The demo policies tested with lag, drag and gravity (values from Back to Newton's Laws and the Crazyflie) and in Crazyflow | ✅ Done, see [docs/phase8.md](docs/phase8.md): coverage within 2 points everywhere; lag alone raises contact to 26–35%, drag cancels most of it; Crazyflow 99.1% (2D) / 97.9% (3D) |

## Setup

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync          # create .venv and install dependencies
uv run pytest    # run the tests
```

Each phase has a notebook in `notebooks/` that runs end to end (open it in VS Code with the project's `.venv` kernel), and a tracking file `docs/phase<N>.md` with its motivation, setup and results.

## Repo layout

| Path | Contents |
| --- | --- |
| `swarm/` | Core package: simulator (`sim`), shapes and datasets, observations, policy, losses, training (`train`, with `--resume`), metrics, baselines, per-run figures (`run_report`) |
| `configs/` | Experiment settings (`default.yaml`) |
| `notebooks/` | One runnable notebook per phase |
| `tests/` | pytest checks |
| `data/` | Fixed validation and test sets, built once so every run is scored on the same scenes |
| `runs/` | Checkpoints and logs (not in git); the Phase 2 policy is `runs/phase2/seed0/best.pt` |
| `docs/` | Plan, one `phase<N>.md` per phase, figures in `docs/figures/` |
| `archive/` | Earlier attempts, kept for reference: the first (8–96 drones, loss/stabilizer grid) at the top level, the second (N = 6–24, Dec 1–3) in `archive/attempt2_dec2026/`, and the N = 16 runs not chosen for Phase 2 (Dec 3–6) in `archive/attempt3_dec2026/`, each with its own README. Archived code imports `swarm`, so it does not run as-is from inside `archive/`. |

## References

- Zhang et al., *Back to Newton's Laws: Learning Vision-based Agile Flight via Differentiable Physics*, Nature Machine Intelligence 2025. [arXiv:2407.10648](https://arxiv.org/abs/2407.10648)
- Mednikov & Gal, *Calibrate Once, Fly Any Team*, 2026. [arXiv:2609.17265](https://arxiv.org/abs/2609.17265)
- Batra et al., *Decentralized Control of Quadrotor Swarms with End-to-end Deep RL*, CoRL 2021. [arXiv:2109.07735](https://arxiv.org/abs/2109.07735)
- Reynolds, *Flocks, Herds, and Schools*, 1987. [link](https://www.red3d.com/cwr/papers/1987/boids.html)
- Crazyflow, differentiable drone simulator in JAX, 2026. [arXiv:2606.01478](https://arxiv.org/abs/2606.01478)
