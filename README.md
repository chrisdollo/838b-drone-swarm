# Live demo

The trained policy flies 16 drones live in the browser. The simulator and the network run in JavaScript, and each drone is drawn as a 3D quadrotor (three.js) that tilts toward its acceleration and spins its propellers. You can pick shapes and characters, spell words, draw your own shape, and knock out drones.

```bash
cd demo
python3 -m http.server 8765        # any static file server works
# open http://localhost:8765
```

three.js loads from a CDN, so the first load needs internet access. There's no build step.

## Controls

| | |
| --- | --- |
| Shapes / Characters | Fly a preset. An orange dot marks shapes and characters not seen in training. |
| Spell | Types a word one letter at a time. The next letter starts once the current one is formed, or after 9 s. |
| Draw a shape | Switches to the top view; drag on the floor (several strokes are fine), then **Fly it** (or Enter). The drawing is simplified and scaled to the training size (half-size 1–2 m, centred within ±0.5 m). |
| Collisions | A drone lights up red (pulsing halo, glowing canopy) while it is within 10 cm of another drone, and stays lit for 0.6 s afterwards so brief brushes show; amber means within 15 cm (the training collision distance). The panel counts contacts for the current target: a pair coming closer than 10 cm counts once. |
| Knock out | Click a drone, or press **K** for a random one. It falls, and the rest keep flying. The 16 goals stay, so gaps remain. |
| New swarm | 16 drones at new random starts (**R**). |
| Speed, Tilt | Simulation speed (0.25–2×). Tilt 1× is the physical attitude, atan(\|a\| / g), at most 11.5° at 2 m/s²; the default 2× makes it easier to see. |
| Keys | Space pause, D draw, K knock out, R new swarm, Esc cancel drawing. |
| URL | `?shape=star`, `?char=A`, `?t=8` (start 8 s into the flight), `?policy=phase2` (load `assets/policy_phase2.json`, the Phase 2 policy, to compare collisions). |

## How it works

- [src/core/sim.js](src/core/sim.js): the training simulator (point mass, dt 0.05 s, \|a\| ≤ 2 m/s², semi-implicit Euler). The rendering interpolates between sim steps.
- [src/core/policy.js](src/core/policy.js): the observation (as `swarm/observations.py`, including the optional sensing radius) and the MLP forward pass.
- [src/core/shapes.js](src/core/shapes.js): goal placement ported from `swarm/shapes.py` (corners first, then even, ≥ 0.15 m apart), plus the free-hand drawing pipeline.
- [src/core/hungarian.js](src/core/hungarian.js): one-to-one matching, used only to score coverage (a goal is covered when its matched drone is within 0.1 m). The policy never sees it.
- [src/drone.js](src/drone.js): the procedural quadrotor, drawn about 1.6× real Crazyflie size so it reads on screen.
- [src/main.js](src/main.js): scene, UI, drawing, knock-outs.

The core modules don't depend on three.js, so Node can test them against Python:

```bash
uv run python scripts/export_demo.py    # writes demo/assets/*.json and demo/test/cases.json
node demo/test/check.mjs                # observation, actions, goal points and matching vs Python
```

## Changing the policy

```bash
uv run python scripts/export_demo.py --run runs/phase4/w10_full/seed0          # the default policy
uv run python scripts/export_demo.py --run runs/phase2/seed0 --name phase2     # extra policy for ?policy=phase2
```

This exports that run's `best.pt` (any run folder works, including a sensing-radius policy). The default is the Phase 4 policy (w10 fine-tune, iteration 7100). The panel shows which policy is loaded.

## Known limits

- The policy was trained with exactly 16 drones and 16 goals. After a knock-out it sees fewer drones than it was trained with, and it copes poorly: in a Node test with 3 drones removed, the remaining 13 covered 27% of the circle's goals (at most 81% is possible).
- Drawings with more corners than drones are simplified until they fit 16 points. If that fails, the demo says so.
