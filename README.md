# Decentralized Swarm Shape Formation via Differentiable Simulation

CMSC 838B (Differentiable Programming) final project, UMD.

Every drone in a 2D swarm runs the same small neural network on what it senses locally and outputs its own acceleration. There is no central controller and no fixed drone-to-goal assignment, so the swarm has to work out who goes where. The policy is trained by backpropagating a formation loss through a differentiable point-mass simulator over the whole flight.

**Framing:** we extend the recipe from *Back to Newton's Laws* (Zhang et al., 2024/2025), which uses point-mass differentiable simulation and temporal gradient decay, from swarm navigation to decentralized swarm **shape formation**.

## Design at a glance

| | |
| --- | --- |
| Swarm size | N = 16 drones, 2D (refocused 2026-12-03; earlier N = 6–24 attempts are archived) |
| Simulator | Point-mass dynamics in PyTorch, plain Newtonian physics (no drag, no lag), acceleration capped at 2 m/s² |
| Policy | One shared MLP (2 × 64, SiLU). Inputs: own velocity, relative positions and velocities of all 15 other drones, relative positions of all 16 goal points with a "taken" flag each. Output: acceleration, tanh-capped per axis |
| Loss | Squared distance to a one-to-one matched goal (Hungarian, recomputed every step, used only in the loss) + collision penalty (weight 100) + acceleration/jerk smoothness + stop term, over the whole 10 s flight |
| Stability | Backpropagation through the 200-step flight with temporal gradient decay α = 0.92 /s (Back to Newton's Laws), gradient-norm clip 1.0 |
| Train / test | Train on 9 shape families and 25 characters (random size, rotation, offset); test on held-out characters (A G I J L P 1 2) and shapes (heart, star, hexagon), all seeded |
| Target | ≥ 95% goal coverage on the N = 16 validation set after 10 s. Phase 2 policy: 99.6% validation, 99.9% test |
| Metrics | Goal coverage, mean final error, collision count, time to form |
| Baselines | Hungarian assignment + PD; Reynolds-style rules + goal attraction |
| Demo | Browser demo: simulator and MLP in JavaScript, weights from JSON, preset or hand-drawn shapes |

The full plan is in [docs/plan.txt](docs/plan.txt).

## Phases

| Phase | Focus | Done when | Status |
| --- | --- | --- | --- |
| 1 | Differentiable simulator | Hand-set accelerations move drones correctly; gradients flow through a full rollout | ✅ Done, see [docs/phase1.md](docs/phase1.md) |
| 2 | Shared decentralized policy at N = 16 | ≥ 95% validation coverage at N = 16; test results recorded | ✅ Done, see [docs/phase2.md](docs/phase2.md) |
| 3 | Baselines | One metrics table compares all methods | |
| 4 | To be decided | | |
| 5 | Web demo | Runs live in the browser | |
| 6 | Report + presentation | Write-up, figures, GIFs | |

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
