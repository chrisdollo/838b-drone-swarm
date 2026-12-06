"""Fly a trained policy on 16 simulated Crazyflies (Crazyflow + MuJoCo viewer).

    uv run python scripts/crazyflow_policy.py                  # full-view policy, validation scene 0
    uv run python scripts/crazyflow_policy.py --scene 3        # another validation scene
    uv run python scripts/crazyflow_policy.py --run phase2     # the 8-nearest-drones policy
    uv run python scripts/crazyflow_policy.py --no-view        # no window, just the numbers

How the adapter works:
  1. The drones start on the scene's start positions (on the floor) and take off to HEIGHT.
  2. Every 0.05 s (the policy's time step), we read each drone's real x, y position and velocity
     from Crazyflow, feed them to the policy, and get a horizontal acceleration back.
  3. Crazyflow's position controller is told to follow that acceleration: for the next 0.05 s
     the target is the point-mass path p + v t + a t^2 / 2 (height held constant).
  4. At the end we compare with the point-mass simulator the policy was trained in.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from crazyflow import Control, Sim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so `import swarm` works from scripts/
from swarm.config import ROOT, load_config
from swarm.dataset import load_or_build
from swarm.metrics import batch_metrics
from swarm.policy import controller, load_policy, policy_observe
from swarm.sim import initial_state, rollout

HEIGHT = 1.0      # flight height (m)
TAKEOFF = 3.0     # seconds to take off and settle before the policy starts

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="phase2_full", help="phase2_full (sees all drones) or phase2 (8 nearest)")
ap.add_argument("--scene", type=int, default=0, help="validation scene index (0-199)")
ap.add_argument("--seconds", type=float, default=10.0, help="how long the policy flies")
ap.add_argument("--no-view", action="store_true", help="run without the MuJoCo window")
args = ap.parse_args()

# ---------------------------------------------------------------- policy and scene
cfg = load_config()
dt = cfg.sim.dt                                         # policy time step: 0.05 s
policy = load_policy(ROOT / "runs" / args.run / "seed0", cfg)
val = load_or_build("val", cfg)[16]
start = val["start"][args.scene].numpy()                # [16, 2] start positions
goals = val["goals"][args.scene].numpy()                # [16, 2] goal positions
n = len(start)
print(f"scene {args.scene}: '{val['family'][args.scene]}', policy {args.run}")

# ---------------------------------------------------------------- Crazyflow
sim = Sim(n_drones=n, control=Control.state)            # we send target states; Crazyflow's controller tracks them
sim.reset()
pos0 = np.zeros((1, n, 3))
pos0[0, :, :2] = start                                  # put the drones on the scene's start positions
sim.data = sim.data.replace(states=sim.data.states.replace(pos=sim.data.states.pos.at[...].set(pos0)))
substeps = round(dt * sim.control_freq)                 # controller updates per policy step (5)
physics = sim.freq // sim.control_freq                  # physics steps per controller update

cmd = np.zeros((1, n, 16))                              # [x y z, vx vy vz, ax ay az, qx qy qz qw, wx wy wz]
cmd[..., 12] = 1.0                                      # level attitude (qw = 1)


def show():
    """Draw the current frame with a small grey ball on every goal, at real-time speed."""
    if args.no_view:
        return
    sim.render()
    for g in goals:
        sim.viewer.viewer.add_marker(pos=np.array([g[0], g[1], HEIGHT]), size=np.full(3, 0.03),
                                     rgba=np.array([0.5, 0.5, 0.5, 0.6]))
    time.sleep(1 / sim.control_freq)


def state():
    """Current positions and velocities, [n, 3] each."""
    return np.asarray(sim.data.states.pos)[0], np.asarray(sim.data.states.vel)[0]


# ---------------------------------------------------------------- 1. take off
for i in range(int(TAKEOFF * sim.control_freq)):
    cmd[0, :, :2] = start
    cmd[0, :, 2] = HEIGHT * min(i / (2 * sim.control_freq), 1.0)    # climb over 2 s, then hold
    sim.state_control(cmd)
    sim.step(physics)
    show()

# ---------------------------------------------------------------- 2-3. fly the policy
xy = [state()[0][:, :2].copy()]                         # trajectory for the metrics, one entry per 0.05 s
closest = np.inf                                        # closest distance between two drones (m)
for step in range(int(args.seconds / dt)):
    p, v = state()
    with torch.no_grad():
        obs = policy_observe(torch.tensor(p[None, :, :2], dtype=torch.float32),
                      torch.tensor(v[None, :, :2], dtype=torch.float32),
                      torch.tensor(goals[None], dtype=torch.float32), policy.pcfg)
        a = policy(obs)[0].numpy()                      # [n, 2] horizontal acceleration (m/s^2)

    for k in range(1, substeps + 1):                    # follow p + v t + a t^2 / 2 for 0.05 s
        t = k / sim.control_freq
        cmd[0, :, 0:2] = p[:, :2] + v[:, :2] * t + 0.5 * a * t ** 2
        cmd[0, :, 2] = HEIGHT
        cmd[0, :, 3:5] = v[:, :2] + a * t
        cmd[0, :, 5] = 0.0
        cmd[0, :, 6:8] = a
        sim.state_control(cmd)
        sim.step(physics)
        show()

    p, _ = state()
    xy.append(p[:, :2].copy())
    d = np.linalg.norm(p[:, None] - p[None], axis=-1) + np.eye(n) * 1e9
    closest = min(closest, d.min())

# ---------------------------------------------------------------- 4. compare with the point-mass simulator
traj = torch.tensor(np.stack(xy)[None], dtype=torch.float32)          # [1, T+1, n, 2]
g = torch.tensor(goals[None], dtype=torch.float32)
m_cf = batch_metrics(traj, g, dt, cfg.metrics, cfg.loss.d_min)

with torch.no_grad():
    tr = rollout(initial_state(torch.tensor(start[None])), controller(policy, g, policy.pcfg), cfg.sim,
                 steps=int(args.seconds / dt))
m_pm = batch_metrics(tr.pos, g, dt, cfg.metrics, cfg.loss.d_min)
pm = tr.pos[0].numpy()
pm_close = min((np.linalg.norm(q[:, None] - q[None], axis=-1) + np.eye(n) * 1e9).min() for q in pm[1:])

z = state()[0][:, 2]
print(f"after {args.seconds:g} s           Crazyflow   point mass")
print(f"goals covered (<0.1 m)    {round(m_cf['coverage'][0] * n):>5}/{n}   {round(m_pm['coverage'][0] * n):>6}/{n}")
print(f"mean final error (m)      {m_cf['final_error'][0]:9.3f}   {m_pm['final_error'][0]:10.3f}")
print(f"closest two drones (m)    {closest:9.3f}   {pm_close:10.3f}")
print(f"drones still at height    {int((z > HEIGHT / 2).sum()):>5}/{n}")    # a drone below half height crashed
sim.close()
