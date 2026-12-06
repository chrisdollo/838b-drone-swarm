"""Fly a trained policy on the whole validation set in Crazyflow and compare with the point-mass simulator.

    uv run python scripts/crazyflow_eval.py                    # full-view policy, 200 scenes, 10 s
    uv run python scripts/crazyflow_eval.py --run phase2       # the 8-nearest-drones policy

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
from swarm.dataset import load_or_build
from swarm.metrics import batch_metrics, summarize
from swarm.policy import controller, load_policy, policy_observe
from swarm.sim import initial_state, rollout

HEIGHT = 1.0      # flight height (m)
TAKEOFF = 3.0     # seconds to take off and settle before the policy starts
CONTACT = 0.10    # two Crazyflie centres closer than this touch (the drone is ~0.09-0.10 m across)

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="phase2_full", help="phase2_full (sees all drones) or phase2 (8 nearest)")
ap.add_argument("--seconds", type=float, default=10.0, help="how long the policy flies")
args = ap.parse_args()

# ---------------------------------------------------------------- policy and scenes
cfg = load_config()
dt = cfg.sim.dt                                         # policy time step: 0.05 s
policy = load_policy(ROOT / "runs" / args.run / "seed0", cfg)
val = load_or_build("val", cfg)[16]
start = val["start"].numpy()                            # [W, 16, 2] start positions, one row per scene
goals = val["goals"]                                    # [W, 16, 2] goal positions (tensor)
W, n, _ = start.shape
steps = int(args.seconds / dt)

# ---------------------------------------------------------------- Crazyflow: one world per scene
sim = Sim(n_worlds=W, n_drones=n, control=Control.state)
sim.reset()
pos0 = np.zeros((W, n, 3))
pos0[..., :2] = start
sim.data = sim.data.replace(states=sim.data.states.replace(pos=sim.data.states.pos.at[...].set(pos0)))
substeps = round(dt * sim.control_freq)                 # controller updates per policy step (5)
physics = sim.freq // sim.control_freq                  # physics steps per controller update

cmd = np.zeros((W, n, 16))                              # [x y z, vx vy vz, ax ay az, qx qy qz qw, wx wy wz]
cmd[..., 12] = 1.0                                      # level attitude (qw = 1)


def state():
    """Current positions and velocities, [W, n, 3] each."""
    return np.asarray(sim.data.states.pos), np.asarray(sim.data.states.vel)


# take off: climb over 2 s, then hold
for i in range(int(TAKEOFF * sim.control_freq)):
    cmd[..., :2] = start
    cmd[..., 2] = HEIGHT * min(i / (2 * sim.control_freq), 1.0)
    sim.state_control(cmd)
    sim.step(physics)

# fly the policy
xy = [state()[0][..., :2].copy()]                       # one entry per 0.05 s
for step in range(steps):
    p, v = state()
    with torch.no_grad():
        obs = policy_observe(torch.tensor(p[..., :2], dtype=torch.float32), torch.tensor(v[..., :2], dtype=torch.float32),
                      goals, policy.pcfg)
        a = policy(obs).numpy()                         # [W, n, 2] horizontal acceleration
    for k in range(1, substeps + 1):                    # follow p + v t + a t^2 / 2 for 0.05 s
        t = k / sim.control_freq
        cmd[..., 0:2] = p[..., :2] + v[..., :2] * t + 0.5 * a * t ** 2
        cmd[..., 2] = HEIGHT
        cmd[..., 3:5] = v[..., :2] + a * t
        cmd[..., 5] = 0.0
        cmd[..., 6:8] = a
        sim.state_control(cmd)
        sim.step(physics)
    xy.append(state()[0][..., :2].copy())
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
print(f"\npolicy {args.run}, {W} validation scenes; drones still at height after {args.seconds:g} s: "
      f"{(z_end > HEIGHT / 2).mean() * 100:.1f}%")
print(f"{'':18s} {'coverage':>9s} {'formed':>7s} {'err (m)':>8s} {'pairs<0.15m':>12s} {'closest (med)':>14s} {'scenes w/ contact':>18s}")
for k, r in rows.items():
    print(f"{k:18s} {r['coverage'] * 100:8.1f}% {r['formed'] * 100:6.1f}% {r['final_error']:8.3f} {r['collisions']:12.1f}"
          f" {r['closest_median_m']:13.3f}m {r['scenes_with_contact'] * 100:17.1f}%")
out = ROOT / "docs" / "figures" / "phase2" / f"crazyflow_val_{args.run}.json"
out.write_text(json.dumps(rows, indent=1))
print(f"saved {out}")
