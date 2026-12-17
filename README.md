# Live demo

The project's best policy, **E2b**, flies 16 drones live in the browser. The simulator and the network run in JavaScript, and each drone is drawn as a 3D quadrotor (three.js) that tilts toward its acceleration and spins its propellers. Pick a shape, then knock drones out: the survivors split the same shape between them and re-form.

```bash
cd demo
python3 -m http.server 8765        # any static file server works
# open http://localhost:8765
```

three.js loads from a CDN, so the first load needs internet access. There's no build step.

**The policy.** E2b comes from Phase 9 (`runs/phase9/E2b/seed0/final.pt`, exported to `assets/policy_3d_e2.json`). Every drone runs the same network, decentralized. It sees a forward depth image (Back to Newton's Laws CNN + GRU) and its neighbours' relative states, and no drone is assigned a goal. The 3D knock-out test set averages, from [docs/phase9.md](../docs/phase9.md):

| | Coverage | Formed | Contact | Recovery |
| --- | --- | --- | --- | --- |
| Ideal training simulator | 99.8% | 98% | 0.5% | 2.2–2.3 s |
| Lag + drag + gravity (the demo's physics) | 99.6% | 96% | 6.5% | 2.7 s |

**Physics.** Lag, drag and gravity are always on, with the Phase 8 values ([docs/phase8.md](../docs/phase8.md)):
- lag: a 1/15 s delay, then smoothing at 12 /s on the commanded acceleration;
- drag: −0.05‖v‖v − 0.46v;
- gravity: thrust capped at 1.49× weight (Crazyflie);
- physics steps at 1/60 s, and the policy acts every 0.05 s.

There are no obstacles in this version of the demo.

## Controls

| | |
| --- | --- |
| Knock out 1 / Knock out 3 | Random drones fall, and the rest keep flying. You can also click any drone, or press **K**. The same placed shape is redrawn with one goal per drone left, as in Phases 9 and 10. The cube can't be sampled with fewer than 16 points (its edge strokes share corners, in Python too). For it, the demo samples more points and drops the goal closest to another until the count fits. |
| HUD: Formed in / Re-formed in | Seconds from a new target, or from the last knock-out, until every live drone sits on a goal (within 0.1 m). |
| New swarm | **R**: 16 drones at new random starts (anywhere in a 4 m cube), flying to the full current target. |
| 3D shapes, Shapes, Characters | Fly a preset. An orange dot marks one not seen in training. **Orientation: upright** stands letters and 2D shapes facing you and keeps 3D shapes level. **Random** uses a uniformly random 3D rotation, as in training. **Re-place** samples the current target again. |
| Spell | Types a word one letter at a time. The next letter starts once the current one is formed, or after 9 s. |
| Collisions | A drone lights red while it is within 10 cm of another, and stays lit for 0.6 s afterwards. Amber means within 15 cm, the training collision distance. The HUD counts contacts for the current target: a pair coming closer than 10 cm counts once. |
| Speed, Pause, Top view | Simulation speed 0.25–2×; **Space** pauses. Tilt is drawn at 2× the physical angle, atan(\|a\| / g), so it reads on screen. |
| URL | `?shape3d=helix`, `?shape=star`, `?char=A`, `?t=8` (start 8 s into the flight). |

## How it works

- [src/core/sim.js](src/core/sim.js): the training simulator (point mass, dt 0.05 s, \|a\| ≤ 2 m/s²) with the Phase 8 effects. The rendering interpolates between sim steps.
- [src/core/depth.js](src/core/depth.js): the E2b policy, run for all drones at once. One control step takes about 13 ms for 16 drones (Node, M-series Mac). It has:
  - the depth camera: 48 × 64 rays per drone, max-pooled to 12 × 16, noise off;
  - the heading, which follows the horizontal velocity at 6 /s (green LED);
  - the heading-frame observation with present flags (188 numbers);
  - the CNN + GRU.
- **E2b's memory.** E2b was trained on 10 s flights whose GRU state starts at zero. Past that, the state drifts:
  - a formed shape falls apart between 20 and 30 s;
  - a new target picked after 10 s fails (0–3 of 16);
  - a knock-out after 10 s recovers only partly.

  So the demo resets the memory to zero with every new target, every knock-out, and every 10 s of flight. With that, the shape holds and knock-outs re-form fully.
- [src/core/shapes.js](src/core/shapes.js): goal placement ported from `swarm/shapes.py` (corners first, then even, ≥ 0.15 m apart).
- [src/core/hungarian.js](src/core/hungarian.js): one-to-one matching, used only to score coverage. The policy never sees it.
- [src/drone.js](src/drone.js): the procedural quadrotor, drawn about 1.6× real Crazyflie size.
- [src/main.js](src/main.js): scene, UI, knock-outs and the formation clock.

The core modules don't depend on three.js, so Node can test them against Python:

```bash
uv run python scripts/export_demo.py --e2 runs/phase9/E2b/seed0/final.pt   # assets/policy_3d_e2.json, test/cases_3d_e2.json
node demo/test/check.mjs
```

`check.mjs` covers the following against PyTorch:
- E2b: the depth images, observations, action and GRU state, and a 20-step closed-loop flight;
- the older ports, the Phase 4 2D policy and the Phase 7 3D policy B (`assets/policy.json`, `assets/policy_3d.json`). Those files stay for the tests, but the page no longer loads them.

Obstacle support (the generator, ray casting against spheres and pillars) is still in `depth.js` and tested. The page just doesn't place any.

The earlier, fuller demo had:
- a policy dropdown (E2b / B);
- obstacles;
- physics toggles;
- a 2D mode with freehand drawing.

It is in the git history at commit `f1b623e` ("updated demo"): `git checkout f1b623e -- demo/` brings it back.

## Known limits

- E2b was trained in the ideal simulator. With lag, contacts rise from 0.5% to 6.5% of scenes on the test set: lag alone gives 49%, and drag cancels most of it. You may see the odd red flash after a knock-out.
- Memory resets are a demo-side workaround for the 10 s training horizon, not part of the policy.
