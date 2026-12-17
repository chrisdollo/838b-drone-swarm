"""Fly a trained policy on a whole scene set in Crazyflow and compare with the point-mass simulator.

    uv run python scripts/crazyflow_eval.py                    # Phase 2 policy, validation set, 10 s
    uv run python scripts/crazyflow_eval.py --run phase4/w10_full --split test            # Phase 8: 2D demo policy
    uv run python scripts/crazyflow_eval.py --run phase7/B_scratch --split test --dim 3   # Phase 8: 3D demo policy

2D: the drones take off from the start positions to HEIGHT and the policy steers x, y. 3D: the scene's start box
[-2, 2]^3 is lifted by LIFT (so the lowest start is 0.5 m above the floor), the drones are placed there hovering,
and the policy steers x, y, z.

Same adapter as scripts/crazyflow_policy.py, but all 200 scenes fly at once: Crazyflow runs one
"world" per scene, side by side. No viewer. Metrics are taken every 0.05 s, as in training.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from crazyflow import Control, Sim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so `import swarm` works from scripts/
from swarm.config import ROOT, load_config
from swarm import dataset, dataset3d
from swarm.metrics import batch_metrics, summarize
from swarm.policy import controller, load_policy, policy_observe
from swarm.sim import initial_state, rollout

HEIGHT = 1.0      # flight height (m)
TAKEOFF = 3.0     # seconds to take off and settle before the policy starts
LIFT = 2.5        # 3D: sim origin height (m)
CONTACT = 0.10    # two Crazyflie centres closer than this touch (the drone is ~0.09-0.10 m across)

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="phase2", help="run folder under runs/ (phase2: the Phase 2 policy)")
ap.add_argument("--seconds", type=float, default=10.0, help="how long the policy flies")
ap.add_argument("--split", default="val", choices=["val", "test"])
ap.add_argument("--dim", type=int, default=2, choices=[2, 3])
args = ap.parse_args()
D = args.dim

# ---------------------------------------------------------------- policy and scenes
cfg = load_config(**({"sim.dim": 3, "policy.dim": 3} if D == 3 else {}))
dt = cfg.sim.dt                                         # policy time step: 0.05 s
policy = load_policy(ROOT / "runs" / args.run / "seed0", cfg)
val = (dataset3d if D == 3 else dataset).load_or_build(args.split, cfg)[16]
start = val["start"].numpy()                            # [W, 16, D] start positions, one row per scene
goals = val["goals"]                                    # [W, 16, D] goal positions (tensor)
W, n, _ = start.shape
steps = int(args.seconds / dt)

# ---------------------------------------------------------------- Crazyflow: one world per scene
sim = Sim(n_worlds=W, n_drones=n, control=Control.state)
sim.reset()
pos0 = np.zeros((W, n, 3))
pos0[..., :D] = start
if D == 3:
    pos0[..., 2] += LIFT
sim.data = sim.data.replace(states=sim.data.states.replace(pos=sim.data.states.pos.at[...].set(pos0)))
substeps = round(dt * sim.control_freq)                 # controller updates per policy step (5)
physics = sim.freq // sim.control_freq                  # physics steps per controller update

cmd = np.zeros((W, n, 16))                              # [x y z, vx vy vz, ax ay az, qx qy qz qw, wx wy wz]
cmd[..., 12] = 1.0                                      # level attitude (qw = 1)


def state():
    """Current positions and velocities, [W, n, 3] each."""
    return np.asarray(sim.data.states.pos), np.asarray(sim.data.states.vel)


# take off: climb over 2 s, then hold (3D: hold the start position)
for i in range(int(TAKEOFF * sim.control_freq)):
    cmd[..., :3] = pos0
    if D == 2:
        cmd[..., 2] = HEIGHT * min(i / (2 * sim.control_freq), 1.0)
    sim.state_control(cmd)
    sim.step(physics)


def local(p):
    """Crazyflow positions -> the policy's frame [W, n, D]."""
    q = p[..., :D].copy()
    if D == 3:
        q[..., 2] -= LIFT
    return q

# fly the policy
# The controller tracks a reference point mass driven by the policy's accelerations (p_ref, v_ref), so its
# position and velocity feedback stay on. (Re-anchoring the setpoint at the measured state every step, as the
# Phase 2 version did, switches the feedback off, and Crazyflow's deliberately mis-set controller mass then makes
# drones climb at ~2 m/s^2 in 3D; fixed 2026-12-12.)
p_ref, v_ref = state()[0].copy(), np.zeros((W, n, 3))
if D == 2:
    p_ref[..., 2] = HEIGHT
dt_c = 1 / sim.control_freq
xy = [local(state()[0])]                                # one entry per 0.05 s
for step in range(steps):
    p, v = state()
    with torch.no_grad():
        obs = policy_observe(torch.tensor(local(p), dtype=torch.float32), torch.tensor(v[..., :D], dtype=torch.float32),
                      goals, policy.pcfg)
        a = policy(obs).numpy()                         # [W, n, D] acceleration
    a = a * np.minimum(1.0, cfg.sim.a_max / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9))  # as sim.step
    for _ in range(substeps):                           # advance the reference with a for 0.05 s
        p_ref[..., :D] += v_ref[..., :D] * dt_c + 0.5 * a * dt_c ** 2
        v_ref[..., :D] += a * dt_c
        cmd[..., 0:3], cmd[..., 3:6] = p_ref, v_ref
        cmd[..., 6:6 + D] = a
        sim.state_control(cmd)
        sim.step(physics)
    xy.append(local(state()[0]))
    if (step + 1) % 40 == 0:
        print(f"  {(step + 1) * dt:4.1f} s flown")
z_end = state()[0][..., 2]
sim.close()
cf = torch.tensor(np.stack(xy, axis=1), dtype=torch.float32)           # [W, T+1, n, 2]

# same scenes in the point-mass simulator
with torch.no_grad():
    pm = rollout(initial_state(val["start"]), controller(policy, goals, policy.pcfg), cfg.sim, steps=steps).pos


# ---------------------------------------------------------------- metrics
def report(traj, T):
    """Validation metrics on the first T steps, plus how close drones came."""
    r = summarize(batch_metrics(traj[:, :T + 1], goals, dt, cfg.metrics, cfg.loss.d_min))
    q = traj[:, 1:T + 1].numpy()
    d = np.linalg.norm(q[:, :, :, None] - q[:, :, None], axis=-1) + np.eye(n) * 1e9   # [W, T, n, n]
    closest = d.min(axis=(1, 2, 3))                                                   # per scene
    r["closest_median_m"] = float(np.median(closest))
    r["scenes_with_contact"] = float((closest < CONTACT).mean())
    return r


rows = {}
for T in (100, steps):
    rows[f"Crazyflow {T * dt:g} s"] = report(cf, T)
    rows[f"point mass {T * dt:g} s"] = report(pm, T)
print(f"\npolicy {args.run}, {W} {args.split} scenes; drones still flying after {args.seconds:g} s: "
      f"{(z_end > 0.2).mean() * 100:.1f}%")
print(f"{'':18s} {'coverage':>9s} {'formed':>7s} {'err (m)':>8s} {'pairs<0.15m':>12s} {'closest (med)':>14s} {'scenes w/ contact':>18s}")
for k, r in rows.items():
    print(f"{k:18s} {r['coverage'] * 100:8.1f}% {r['formed'] * 100:6.1f}% {r['final_error']:8.3f} {r['collisions']:12.1f}"
          f" {r['closest_median_m']:13.3f}m {r['scenes_with_contact'] * 100:17.1f}%")
tag = args.run.replace("/", "_")
out = ROOT / "docs" / "figures" / ("phase2" if args.run == "phase2" else "phase8") / f"crazyflow_{args.split}_{tag}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rows, indent=1))
print(f"saved {out}")
