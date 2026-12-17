"""E1 training-iteration speed: eager vs compiled pieces, same scenes, render noise off (so losses are comparable).
    PYTHONPATH=. python scripts/bench_speed9e.py"""
import math, time, numpy as np, torch
from swarm import dataset9
from swarm.config import load_config
from swarm.phase9 import Flight, camera_dirs, initial_yaw, observe9, render_depth
from swarm.phase9e import BDepthPolicy, K_NB, K_GOAL
from swarm.sim import State, decay_gradient, step
from swarm.train10 import loss10
from swarm.train9e import DEFAULTS

dev = torch.device("cuda")
cfg = load_config(**DEFAULTS); p9 = cfg.phase9; sim = cfg.sim
decay = math.exp(-cfg.train.decay_alpha * sim.dt)
k_yaw = 1 - math.exp(-p9.yaw_rate * sim.dt)

def ctrl(pol, pos, vel, yaw, goals, gvalid, alive, img, dec):
    """one control step after rendering: gradient decay, observation, network, dynamics, heading."""
    pos, vel = decay_gradient(pos, dec), decay_gradient(vel, dec)
    B, N, _ = pos.shape
    obs = observe9(pos, vel, torch.zeros_like(yaw), goals, gvalid, alive, K_NB, K_GOAL, True)
    obs = torch.cat([obs, torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]], -1)
    u = pol(img, obs.flatten(0, 1)).reshape(B, N, 3)
    new, a = step(State(pos, vel), u, sim)
    m = alive[..., None]
    pos = torch.where(m, new.pos, pos); vel = torch.where(m, new.vel, torch.zeros_like(vel))
    v = vel.detach()
    err = torch.remainder(torch.atan2(v[..., 1], v[..., 0]) - yaw + math.pi, 2 * math.pi) - math.pi
    yaw = yaw + torch.where(v[..., :2].norm(dim=-1) > p9.yaw_min_speed, k_yaw * err, torch.zeros_like(err))
    return pos, vel, yaw, a * m

def rollout(pol, sc, render, ctrlf):
    pos, vel = sc["start"], torch.zeros_like(sc["start"])
    B, N, _ = pos.shape
    yaw = initial_yaw(pos, sc["goals"]); dirs = camera_dirs(p9, dev)
    all_alive = torch.ones(B, N, dtype=torch.bool, device=dev)
    P, V, A, AL, DR, Y = [pos], [vel], [], [all_alive], [torch.zeros(B, dtype=torch.bool, device=dev)], [yaw]
    for t in range(sim.steps):
        dropped = t >= sc["t_drop"]
        alive = torch.where(dropped[:, None], sc["alive_after"], all_alive)
        goals = torch.where(dropped[:, None, None], sc["goals_after"], sc["goals"])
        gvalid = torch.where(dropped[:, None], sc["goal_valid_after"], all_alive)
        with torch.no_grad():
            img = render(pos, yaw, alive, sc["obst"], sc["obst_mask"], dirs, p9, False).flatten(0, 1)
        pos, vel, yaw, a = ctrlf(pol, pos, vel, yaw, goals, gvalid, alive, img, decay if t else 1.0)
        P.append(pos); V.append(vel); A.append(a); AL.append(alive); DR.append(dropped); Y.append(yaw)
    st = lambda xs: torch.stack(xs, 1)
    return Flight(st(P), st(V), st(A), st(AL), st(DR), st(Y))

rng = np.random.default_rng(0)
t = time.time(); scenes = [dataset9.to_device(dataset9.train_batch(rng, cfg, p9), dev) for _ in range(6)]
print(f"scene generation (CPU): {(time.time() - t) / 6:.2f} s per batch", flush=True)
torch.manual_seed(0); pol0 = BDepthPolicy(2.0).to(dev)
torch.nn.init.normal_(pol0.img_fc.weight, std=1e-3)          # so the image branch matters in the comparison
variants = {
    "eager (current)": (render_depth, ctrl),
    "compiled render": (torch.compile(render_depth, dynamic=False), ctrl),
    "compiled render + compiled step": (torch.compile(render_depth, dynamic=False), torch.compile(ctrl, dynamic=False)),
}
ref = None
for name, (r, c) in variants.items():
    pol = BDepthPolicy(2.0).to(dev); pol.load_state_dict(pol0.state_dict())
    opt = torch.optim.Adam(pol.parameters(), 1e-4)
    times, losses = [], []
    t0 = time.time()
    for i, sc in enumerate(scenes):
        torch.cuda.synchronize(); t = time.time()
        loss, _ = loss10(rollout(pol, sc, r, c), sc, cfg)
        opt.zero_grad(); loss.backward(); opt.step()
        torch.cuda.synchronize(); times.append(time.time() - t); losses.append(loss.item())
    ref = ref or losses
    print(f"{name:34s} {np.mean(times[2:]):.2f} s/iteration  (first {times[0]:.0f} s incl. compile)  "
          f"loss rel. diff vs eager {max(abs(a - b) / abs(b) for a, b in zip(losses, ref)):.1e}", flush=True)
print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
