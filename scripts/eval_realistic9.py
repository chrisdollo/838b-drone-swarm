"""E2b (and B) under realistic dynamics: lag, drag, gravity (Phase 8 effects), on the Phase 10 knock-out test set.

    PYTHONPATH=. python scripts/eval_realistic9.py

Asked 2026-12-17 to decide the physics of the simplified demo (no obstacles, E2b). Test scenes: the Phase 10 knock-out
test set without obstacles (185 held-out test items; m = 0, 1, 2, 4 drones knocked out at 1-6 s, shape redrawn),
10 s flights, as in docs/figures/phase9/test_results.txt. The flight is rollout9e's (depth camera rendered every
policy step, noise off; heading follows the horizontal velocity; knocked-out drones freeze and vanish), but each
0.05 s policy step is integrated with swarm/realsim.py's effects at 1/60 s:
    lag      1/15 s delay, then an exponential moving average at 12 /s on the desired thrust acceleration (paper)
    drag     -theta1 |v| v - theta2 v, theta2 = 0.46 /s (Crazyflie), theta1 = 0.05 /m (as the demo)
    gravity  thrust acceleration a + g z capped at 1.49 g (Crazyflie)
B is Phase 7 B_scratch, run as E1 at iteration 0 (an exact copy of B; its image branch starts at zero).
Writes docs/figures/phase9/realistic_test.{json,txt}.
"""

import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from swarm.config import ROOT, load_config                     # noqa: E402
from swarm.phase9 import (DepthPolicy, Flight, camera_dirs, initial_yaw, metrics9, observe9,  # noqa: E402
                          render_depth, rotate_to_world, summarize9)
from swarm.phase10 import load_or_build_knockout_test          # noqa: E402
from swarm.realsim import Effects                              # noqa: E402
from swarm.train9e import DEFAULTS, make_policy                # noqa: E402

SETTINGS = {
    "ideal (training sim)": None,
    "ideal, 1/60 s step": Effects(),
    "lag": Effects(lag=True),
    "drag": Effects(theta1=0.05, theta2=0.46),
    "gravity": Effects(gravity=True),
    "lag + drag + gravity": Effects(lag=True, theta1=0.05, theta2=0.46, gravity=True),
}


@torch.no_grad()
def fly(policy, sc, cfg, fx, steps, device="cpu"):
    """rollout9e with the physics step replaced by realsim's effects (fx None: the training simulator's step)."""
    sim, p9 = cfg.sim, cfg.phase9
    pos, vel = sc["start"].clone(), torch.zeros_like(sc["start"])
    B, N, _ = pos.shape
    e2 = isinstance(policy, DepthPolicy)
    yaw = initial_yaw(pos, sc["goals"])
    h = torch.zeros(B * N, policy.hidden, device=device) if e2 else None
    dirs = camera_dirs(p9, device)
    all_alive = torch.ones(B, N, dtype=torch.bool, device=device)
    gz = torch.tensor([0.0, 0.0, fx.g if fx is not None and fx.gravity else 0.0], device=device)
    if fx is not None:
        n_sub = round(sim.dt / fx.sub)
        n_delay = round(fx.delay / fx.sub) if fx.lag else 0
        alpha = 1 - math.exp(-fx.lam * fx.sub) if fx.lag else 1.0
        f_hat = gz.expand(B, N, 3).clone()
        queue = deque(f_hat.clone() for _ in range(n_delay))
    P, V, A, AL, DR, Y = [pos], [vel], [], [all_alive], [torch.zeros(B, dtype=torch.bool, device=device)], [yaw]
    for t in range(steps):
        dropped = t >= sc["t_drop"]
        alive = torch.where(dropped[:, None], sc["alive_after"], all_alive)
        goals = torch.where(dropped[:, None, None], sc["goals_after"], sc["goals"])
        gvalid = torch.where(dropped[:, None], sc["goal_valid_after"], all_alive)
        if e2:
            img = render_depth(pos, yaw, alive, sc["obst"], sc["obst_mask"], dirs, p9, False).flatten(0, 1)
            obs = observe9(pos, vel, yaw, goals, gvalid, alive, 15, 16, True, 0.2)
            a_h, h = policy(img, obs.flatten(0, 1), h)
            u = rotate_to_world(a_h.reshape(B, N, 3), torch.cos(yaw), torch.sin(yaw))
        else:                                               # B: image branch is zero, so no need to render
            obs = observe9(pos, vel, torch.zeros_like(yaw), goals, gvalid, alive, 15, 16, True, 0.2)
            obs = torch.cat([obs, torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]], -1)
            img = torch.zeros(B * N, 1, p9.img_h // p9.pool, p9.img_w // p9.pool, device=device)
            u = policy(img, obs.flatten(0, 1)).reshape(B, N, 3)
        u = u * (sim.a_max / u.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1.0)
        m = alive[..., None]
        if fx is None:                                      # as swarm.sim.step: semi-implicit Euler
            nv = vel + sim.dt * u
            npos = pos + sim.dt * nv
        else:
            nv, npos = vel.clone(), pos.clone()
            f_des = gz + u
            for _ in range(n_sub):
                if n_delay:
                    queue.append(f_des)
                    f_d = queue.popleft()
                else:
                    f_d = f_des
                f_hat = f_hat + alpha * (f_d - f_hat)
                f = f_hat
                if fx.gravity:
                    f = f * (fx.thrust_weight * fx.g / f.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1.0)
                speed = nv.norm(dim=-1, keepdim=True)
                acc = f - gz - fx.theta1 * speed * nv - fx.theta2 * nv
                nv = nv + fx.sub * acc
                npos = npos + fx.sub * nv
        pos = torch.where(m, npos, pos)
        vel = torch.where(m, nv, torch.zeros_like(vel))
        err = torch.remainder(torch.atan2(vel[..., 1], vel[..., 0]) - yaw + math.pi, 2 * math.pi) - math.pi
        turn = (1 - math.exp(-p9.yaw_rate * sim.dt)) * err
        yaw = yaw + torch.where(vel[..., :2].norm(dim=-1) > p9.yaw_min_speed, turn, torch.zeros_like(err))
        P.append(pos); V.append(vel); A.append(u * m); AL.append(alive); DR.append(dropped); Y.append(yaw)
    st = lambda xs: torch.stack(xs, 1)
    return Flight(st(P), st(V), st(A), st(AL), st(DR), st(Y))


def evaluate(policy, sc, cfg, fx, steps, chunk=64, device="cpu"):
    rows = []
    B = sc["start"].shape[0]
    for i in range(0, B, chunk):
        s = {k: (v[i:i + chunk].to(device) if torch.is_tensor(v) else v) for k, v in sc.items()}
        rows.append(metrics9(fly(policy, s, cfg, fx, steps, device), s, cfg.sim.dt, cfg.metrics, cfg.loss.d_min))
    met = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    out = summarize9(met, cfg.metrics)
    idx = np.where(sc["t_drop"].numpy() * cfg.sim.dt >= 4.5)[0]
    out["late_formed"] = summarize9({k: v[idx] for k, v in met.items()}, cfg.metrics)["formed"] if len(idx) else float("nan")
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)
    cfg = load_config(**DEFAULTS)
    sets = load_or_build_knockout_test(cfg)
    b = make_policy("E1", cfg).eval()
    e2b = make_policy("E2b", cfg)       # architecture; load E2b's own weights
    e2b.load_state_dict(torch.load(ROOT / "runs/phase9/E2b/seed0/final.pt", map_location="cpu", weights_only=False)["state_dict"])
    e2b.eval()
    methods = {"B (Phase 7)": b.to(device), "E2b": e2b.to(device)}
    steps = cfg.sim.steps
    res = {}
    for name, pol in methods.items():
        res[name] = {}
        for sname, fx in SETTINGS.items():
            t = time.time()
            res[name][sname] = {m: evaluate(pol, sc, cfg, fx, steps, chunk=200, device=device) for m, sc in sets.items()}
            print(f"done {name:12s} {sname:22s} {time.time() - t:5.0f}s", flush=True)
    lines = ["E2b and B under realistic dynamics (Phase 8 effects), Phase 10 knock-out test set without obstacles",
             "(185 held-out test items, N = 16, m drones knocked out at 1-6 s with the shape redrawn, 10 s flights).", ""]
    head = (f"{'method':12s} {'physics':22s} {'m':>2} {'coverage':>9} {'formed':>7} {'t form':>7} {'contact':>8} "
            f"{'coll':>6} {'closest':>8} {'recovery':>9} {'late formed':>12}")
    lines += [head, "-" * len(head)]
    for name, r in res.items():
        for sname, rm in r.items():
            for m, s in rm.items():
                rec = f"{s['recovery']:.2f}s" if m else "-"
                late = f"{s['late_formed']:.0%}" if m else "-"
                lines.append(f"{name:12s} {sname:22s} {m:>2} {s['coverage']:>9.1%} {s['formed']:>7.0%} "
                             f"{s['time_to_form']:>6.2f}s {s['contact']:>8.1%} {s['collisions']:>6.1f} "
                             f"{s['closest_median'] * 100:>6.1f}cm {rec:>9} {late:>12}")
            lines.append("")
    print("\n".join(lines), flush=True)
    out = ROOT / "docs" / "figures" / "phase9"
    (out / "realistic_test.json").write_text(json.dumps(
        {n: {e: {str(m): s for m, s in rm.items()} for e, rm in r.items()} for n, r in res.items()}, indent=1))
    (out / "realistic_test.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
