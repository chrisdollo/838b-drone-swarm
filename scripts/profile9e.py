"""Where does an E1 training iteration spend its time? Times each piece of one iteration (batch 32, 200 steps)
with CUDA synchronisation.  PYTHONPATH=. python scripts/profile9e.py"""
import math, time
from collections import defaultdict
import numpy as np, torch
from swarm import dataset9
from swarm.config import load_config
from swarm.phase9 import Flight, camera_dirs, initial_yaw, observe9, render_depth, update_yaw, loss9, masked_hungarian, goals_at
from swarm.phase9e import BDepthPolicy, K_NB, K_GOAL
from swarm.sim import State, decay_gradient, step
from swarm.train10 import loss10, contact_live
from swarm.train9e import DEFAULTS

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
T = defaultdict(float)
class tm:
    def __init__(s, k): s.k = k
    def __enter__(s): sync(); s.t = time.time()
    def __exit__(s, *a): sync(); T[s.k] += time.time() - s.t

cfg = load_config(**DEFAULTS)
p9 = cfg.phase9
rng = np.random.default_rng(0)
pol = BDepthPolicy(2.0).to(dev)
opt = torch.optim.Adam(pol.parameters(), 1e-4)
decay = math.exp(-cfg.train.decay_alpha * cfg.sim.dt)
for rep in range(3):
    T.clear()
    t0 = time.time()
    with tm("scene generation (CPU)"):
        sc = dataset9.to_device(dataset9.train_batch(rng, cfg, p9), dev)
    pos, vel = sc["start"], torch.zeros_like(sc["start"])
    B, N, _ = pos.shape
    yaw = initial_yaw(pos, sc["goals"]); zy = torch.zeros(B, N, device=dev)
    dirs = camera_dirs(p9, dev); all_alive = torch.ones(B, N, dtype=torch.bool, device=dev)
    P, V, A, AL, DR, Y = [pos], [vel], [], [all_alive], [torch.zeros(B, dtype=torch.bool, device=dev)], [yaw]
    for t in range(cfg.sim.steps):
        dropped = t >= sc["t_drop"]
        alive = torch.where(dropped[:, None], sc["alive_after"], all_alive)
        goals = torch.where(dropped[:, None, None], sc["goals_after"], sc["goals"])
        gvalid = torch.where(dropped[:, None], sc["goal_valid_after"], all_alive)
        if t > 0:
            pos, vel = decay_gradient(pos, decay), decay_gradient(vel, decay)
        with tm("rollout: depth render"):
            img = render_depth(pos, yaw, alive, sc["obst"], sc["obst_mask"], dirs, p9, True).flatten(0, 1)
        with tm("rollout: observation"):
            obs = observe9(pos, vel, zy, goals, gvalid, alive, K_NB, K_GOAL, True)
            obs = torch.cat([obs, torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]], -1)
        with tm("rollout: network forward"):
            u = pol(img, obs.flatten(0, 1)).reshape(B, N, 3)
        with tm("rollout: dynamics + yaw"):
            new, a = step(State(pos, vel), u, cfg.sim); m = alive[..., None]
            pos = torch.where(m, new.pos, pos); vel = torch.where(m, new.vel, torch.zeros_like(vel))
            yaw = update_yaw(yaw, vel, cfg.sim.dt, p9)
        P.append(pos); V.append(vel); A.append(a * m); AL.append(alive); DR.append(dropped); Y.append(yaw)
    st = lambda xs: torch.stack(xs, 1)
    fl = Flight(st(P), st(V), st(A), st(AL), st(DR), st(Y))
    with tm("loss: Hungarian shape term"):
        g, gv = goals_at(fl, sc); masked_hungarian(fl.pos[:, 1:], g[:, 1:], fl.alive[:, 1:], gv[:, 1:])
    with tm("loss: full loss10 (incl. Hungarian again)"):
        loss, _ = loss10(fl, sc, cfg)
    with tm("backward"):
        opt.zero_grad(); loss.backward()
    with tm("optimizer step"):
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
    tot = time.time() - t0
    print(f"--- iteration {rep}: total {tot:.2f} s  (device {dev})")
    for k, v in sorted(T.items(), key=lambda x: -x[1]):
        print(f"  {k:42s} {v:6.2f} s  {v / tot:5.1%}")
if dev.type == "cuda":
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
