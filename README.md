# Live demo

The trained policy flies 16 drones live in the browser. The simulator and the network run in JavaScript, and each drone is drawn as a 3D quadrotor (three.js) that tilts toward its acceleration and spins its propellers. You can pick shapes and characters, spell words, draw your own shape, and knock out drones.

```bash
cd demo
python3 -m http.server 8765        # any static file server works
# open http://localhost:8765
```

three.js loads from a CDN, so the first load needs internet access. There's no build step.

**Modes.** The demo opens in **3D**, where a dropdown picks one of two 3D policies:
- **E2b** (default; Phase 9, `runs/phase9/E2b/seed0/final.pt`, `assets/policy_3d_e2.json`). Each drone has a forward depth camera (ray cast against obstacles and the other drones), and Back to Newton's CNN + GRU. E2b is E2 trained for 15k more iterations, and the project's best policy: 81% test success with obstacles, against E2's 77% ([docs/phase9.md](../docs/phase9.md)).
- **B** (Phase 7, `runs/phase7/B_scratch`, `assets/policy_3d.json`). Relative states only, trained with the contact term from the start. It can't see obstacles.

Switching policy flies again from the same starts, target and obstacles, so the two can be compared on the same scene. Drones start anywhere in a 4 m cube and form 3D wireframes or upright letters and shapes. `?mode=2d` (or the link under the policy name) switches to the 2D Phase 4 policy (`assets/policy.json`), where drones fly at one height and freehand drawing is available.

## Controls

| | |
| --- | --- |
| Shapes / Characters | Fly a preset. An orange dot marks shapes and characters not seen in training. |
| 3D shapes (3D mode) | The 3D wireframes (cone, pyramid and prism are held out). **Orientation: upright** stands letters and 2D shapes facing you and keeps 3D shapes level; **random** uses a uniformly random 3D rotation, as in training and the test set. **Re-place** samples the current target again. |
| Spell | Types a word one letter at a time. The next letter starts once the current one is formed, or after 9 s. |
| Draw a shape (2D mode) | Switches to the top view; drag on the floor (several strokes are fine), then **Fly it** (or Enter). The drawing is simplified and scaled to the training size (half-size 1–2 m, centred within ±0.5 m). |
| Collisions | A drone lights up red (pulsing halo, glowing canopy) while it is within 10 cm of another drone, and stays lit for 0.6 s afterwards so brief brushes show; amber means within 15 cm (the training collision distance). The panel counts contacts for the current target: a pair coming closer than 10 cm counts once. |
| Policy (3D) | The dropdown under the title: E2b or B. `?policy3d=b` starts with B. |
| Obstacles (3D) | On by default (`?obstacles=0` starts with none). 1–12 spheres and vertical pillars, each drawn as sphere or pillar with equal odds and radius 0.1–0.5 m. Each sits on a random start-to-goal line, at least 0.15 m from every drone and 0.3 m from every goal, as in Phase 9 training (data version 2). Training also had 20% of scenes empty; here that is the off switch. **Pillars float** (demo change, 2026-12-17): each is a vertical cylinder with flat ends and a random length of 0.5–2 m, centred where the generator placed it. In training, pillars were infinite. E2's camera, the hit check and the drawing all use the floating pillar. New obstacles come with **New swarm**, **New obstacles**, or turning obstacles on. A new target keeps them, except those closer than 0.3 m to a new goal, which are removed (a notice says how many). Drones fly through obstacles: a drone lights red while its centre is within 5 cm of a surface (the Phase 9 obstacle-contact radius), and the HUD counts these hits. |
| Knock out | Click a drone, or press **K** for a random one. It falls, and the rest keep flying. In 3D, the same placed shape is redrawn with one goal per drone left, as in Phases 9 and 10. A shape the sampler can't draw with that many points (the cube below 16: its edge strokes share corners, in Python too) is sampled with more points and thinned out: the goal closest to another is dropped until the count fits. In 2D the 16 goals stay, so gaps remain. |
| New swarm, Replay | **New swarm** (**R**): 16 drones at new random starts, the full target and new obstacles. **Replay** (3D): fly again from the same starts, target and obstacles. |
| Physics | **Lag**, **Drag** and **Gravity**, each on by default (Phase 8, [docs/phase8.md](../docs/phase8.md)): a 1/15 s delay plus smoothing at 12 /s on the commanded acceleration (Back to Newton's Laws), drag −0.05‖v‖v − 0.46v, and thrust capped at 1.49× weight (Crazyflie). Physics then steps at 1/60 s. With all three off it is the training simulator. `?physics=ideal` starts with all three off. |
| Speed, Tilt | Simulation speed (0.25–2×). Tilt 1× is the physical attitude, atan(\|a\| / g), at most 11.5° at 2 m/s²; the default 2× makes it easier to see. |
| Keys | Space pause, D draw, K knock out, R new swarm, Esc cancel drawing. |
| URL | `?mode=2d`, `?physics=ideal`, `?shape=star`, `?shape3d=helix`, `?char=A`, `?t=8` (start 8 s into the flight), `?policy=phase2` (load `assets/policy_phase2.json`, the Phase 2 policy, to compare collisions). |

## How it works

- [src/core/sim.js](src/core/sim.js): the training simulator (point mass, dt 0.05 s, \|a\| ≤ 2 m/s², semi-implicit Euler). The rendering interpolates between sim steps.
- [src/core/policy.js](src/core/policy.js): the observation (as `swarm/observations.py`, including the optional sensing radius) and the MLP forward pass.
- [src/core/depth.js](src/core/depth.js): the depth-camera policy (E2 architecture, here with the E2b weights). It has the depth camera (48 × 64 rays per drone, z-depth, max-pooled to 12 × 16, noise off as in the Phase 9 evaluation), the heading (it follows the horizontal velocity at 6 /s), the heading-frame observation with present flags (188 numbers), and the CNN + GRU, run for all drones at once. It also has the obstacle generator and the surface distance. One control step takes about 13 ms for 16 drones (Node, M-series Mac).
- **E2b's memory.** E2b (like E2) was trained on 10 s flights whose GRU state starts at zero. Past that, the state drifts. Measured in the demo's simulator, with lag, drag and gravity, the same in the ideal one:
  - a formed shape falls apart between 20 and 30 s (16/16 at 10 s, 0–2 of 16 at 30 s);
  - a new target picked after 10 s fails (0–3 of 16);
  - a knock-out after 10 s recovers only partly.

  So the demo resets the memory to zero with every new target, every knock-out, and every 10 s of flight. With that, the shape holds and every case above reaches full coverage. B has no memory; this doesn't apply to it.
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

The 3D files:

```bash
uv run python scripts/export_demo.py --three-d                                  # B -> assets/policy_3d.json, presets3d.json
uv run python scripts/export_demo.py --e2 runs/phase9/E2b/seed0/final.pt        # E2b -> assets/policy_3d_e2.json
```

E2's weights are stored as base64 float32 (2.9 MB). `--e2` also writes `test/cases_3d_e2.json`, which `check.mjs` uses to check the JavaScript port against PyTorch: the depth images, the observations, the action and GRU state, and a 20-step closed-loop flight with obstacles.

## Known limits

- 2D: the Phase 4 policy was trained with exactly 16 drones and 16 goals. After a knock-out it sees fewer drones than it was trained with, and it copes poorly: in a Node test with 3 drones removed, the remaining 13 covered 27% of the circle's goals (at most 81% is possible).
- 3D: lag, drag and gravity are on by default, but neither 3D policy was trained with them (Phase 8). E2b has not been evaluated under them in Python. In the demo's simulator it formed every test shape with them on.
- Drawings with more corners than drones are simplified until they fit 16 points. If that fails, the demo says so.
