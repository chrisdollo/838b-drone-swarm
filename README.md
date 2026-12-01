# Decentralized Swarm Shape Formation via Differentiable Simulation

CMSC 838B (Differentiable Programming) final project, UMD.

Every drone in a 2D swarm runs the same small neural network on what it senses locally and outputs its own acceleration. There is no central controller and no fixed drone-to-goal assignment, so the swarm has to work out who goes where. The policy is trained by backpropagating a formation loss through a differentiable point-mass simulator over the whole flight.

**Framing:** we extend the recipe from *Back to Newton's Laws* (Zhang et al., 2024/2025), which uses point-mass differentiable simulation and temporal gradient decay, from swarm navigation to decentralized swarm **shape formation**.

## Design at a glance

| | |
| --- | --- |
| Swarm size | N = 6 to 24 drones, 2D |
| Simulator | Point-mass dynamics in PyTorch, with drag and a small control lag |
| Policy | One shared MLP. Inputs: own velocity, relative positions and velocities of up to 6 nearest neighbours within a sensing radius, relative positions of the 6 nearest goal points. Output: capped acceleration |
| Loss | Chamfer or energy distance (drones vs. goal points) + collision penalty + acceleration/jerk smoothness, summed over the whole flight |
| Stability | Temporal gradient decay through the rollout |
| Train / test | Train on geometric shapes; test on unseen font glyphs (letters, digits) |
| Target | ≥ 95% goal coverage on training shapes for every N from 6 to 24 |
| Metrics | Goal coverage, mean final error, collision count, time to form |
| Baselines | Hungarian assignment + PD; Reynolds-style rules + goal attraction; PPO (optional) |
| Demo | Browser demo: simulator and MLP in JavaScript, weights from JSON, preset or hand-drawn shapes |

The full plan is in [docs/plan.txt](docs/plan.txt).

## Phases

| Phase | Focus | Done when | Status |
| --- | --- | --- | --- |
| 1 | Differentiable simulator | Hand-set accelerations move drones correctly; gradients flow through a full rollout | ✅ Done, see [docs/phase1.md](docs/phase1.md) |
| 2 | Shared decentralized policy | Forward pass runs for any N from 6 to 24 | |
| 3 | Loss + stable training | No exploding gradients at N = 6, 12, 24 | |
| 4 | Train + generalize | ≥ 95% coverage on training shapes; unseen-font results recorded | |
| 5 | Baselines | One metrics table compares all methods | |
| 6 | Robustness | Coverage recorded for drone removal, sensor noise, varying N | |
| 7 | Web demo | Runs live in the browser | |
| 8 | Report + presentation | Write-up, figures, GIFs | |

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
| `swarm/` | Core package: simulator, policy, losses, training |
| `configs/` | Experiment settings |
| `notebooks/` | One runnable notebook per phase |
| `tests/` | pytest checks |
| `docs/` | Plan, one `phase<N>.md` per phase, figures in `docs/figures/` |
| `archive/` | The previous attempt (8–96 drones, loss/stabilizer grid study), kept for reference. Its code imports `swarm`, so it does not run as-is from inside `archive/`. |

## References

- Zhang et al., *Back to Newton's Laws: Learning Vision-based Agile Flight via Differentiable Physics*, Nature Machine Intelligence 2025. [arXiv:2407.10648](https://arxiv.org/abs/2407.10648)
- Mednikov & Gal, *Calibrate Once, Fly Any Team*, 2026. [arXiv:2609.17265](https://arxiv.org/abs/2609.17265)
- Batra et al., *Decentralized Control of Quadrotor Swarms with End-to-end Deep RL*, CoRL 2021. [arXiv:2109.07735](https://arxiv.org/abs/2109.07735)
- Reynolds, *Flocks, Herds, and Schools*, 1987. [link](https://www.red3d.com/cwr/papers/1987/boids.html)
- Crazyflow, differentiable drone simulator in JAX, 2026. [arXiv:2606.01478](https://arxiv.org/abs/2606.01478)
