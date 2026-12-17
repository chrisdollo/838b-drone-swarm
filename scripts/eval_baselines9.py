"""The Phase 3 baselines on E2b's test set: the Phase 10 knock-out test set without obstacles (185 held-out test items,
N = 16, m = 0, 1, 2, 4 drones knocked out at 1-6 s, shape redrawn for the survivors), 10 s flights, training simulator.
Added 2026-12-17 so the final policy can be compared with the baselines on the same scenes and metrics (metrics9).

    PYTHONPATH=. python scripts/eval_baselines9.py

    Hungarian + PD   centralized reference: drones matched to goals (Hungarian, min total squared distance) at the
                     start, and the survivors re-matched to the redrawn shape at the knock-out; a = kp (g - p) - kd v
                     with the Phase 3 gains (kp 0.5, kd 1.14, tuned in 2D on validation)
    Boids            decentralized rules with the Phase 3 tuned weights (separation 1.5 within 0.3 m, alignment 0,
                     cohesion 0, goal 2, max speed 1 m/s, slowing inside 0.5 m), in 3D: each drone steers away from
                     live neighbours and arrives at the nearest goal not taken by another live drone (within 0.2 m)
Writes docs/figures/phase9/baselines_test.{json,txt}.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from swarm.config import ROOT, load_config                     # noqa: E402
from swarm.phase9 import Flight, metrics9, summarize9          # noqa: E402
from swarm.phase10 import load_or_build_knockout_test          # noqa: E402
from swarm.train9e import DEFAULTS                             # noqa: E402

P3 = json.loads((ROOT / "docs/figures/phase3/results.json").read_text())
KP, KD = P3["hungarian_start_pd"]["params"]["kp"], P3["hungarian_start_pd"]["params"]["kd"]
BO = P3["boids_tuned"]["params"]


def _match(pos, goals, alive, gvalid):
    """Own goal per live drone (Hungarian on live drones x valid goals); zeros elsewhere. Numpy, one scene."""
    own = np.zeros_like(pos)
    li, gi = np.where(alive)[0], np.where(gvalid)[0]
    d2 = ((pos[li, None] - goals[None, gi]) ** 2).sum(-1)
    r, c = linear_sum_assignment(d2)
    own[li[r]] = goals[gi[c]]
    return own


def hungarian_pd(pos, vel, goals, alive, gvalid, state, changed):
    if changed or "own" not in state:
        state["own"] = torch.tensor(np.stack([_match(p, g, a, v) for p, g, a, v in
                                              zip(pos.numpy(), goals.numpy(), alive.numpy(), gvalid.numpy())]),
                                    dtype=pos.dtype)
    return KP * (state["own"] - pos) - KD * vel


def _toward(x, speed):
    n = x.norm(dim=-1, keepdim=True)
    return torch.where(n > 1e-9, x / n.clamp_min(1e-9) * speed, torch.zeros_like(x))


def boids(pos, vel, goals, alive, gvalid, state, changed):
    B, N, _ = pos.shape
    rp = pos[:, None] - pos[:, :, None]                          # [B, me, other, 3]: other - me
    d = rp.norm(dim=-1)
    other = alive[:, None, :] & ~torch.eye(N, dtype=torch.bool)[None]
    close = (other & (d < BO["sep_radius"])).float()
    away = -(rp / d.clamp_min(1e-6)[..., None] ** 2 * close[..., None]).sum(2)
    sep = torch.where(close.sum(-1, keepdim=True) > 0, _toward(away, BO["max_speed"]) - vel, torch.zeros_like(vel))
    # nearest goal not taken by another live drone
    rg = goals[:, None] - pos[:, :, None]                         # [B, me, goal, 3]
    dg = rg.norm(dim=-1)
    near = (goals[:, None] - pos[:, :, None]).norm(dim=-1) < 0.2  # [B, drone, goal]: drone within 0.2 m of goal
    near = near & alive[..., None]
    others_near = near.sum(1, keepdim=True) - near.float()       # [B, me, goal]
    taken = others_near > 0
    cost = dg + (~gvalid[:, None, :]) * 1e6 + taken * 1e3       # free goals first, then taken ones
    j = cost.argmin(-1)                                          # [B, N]
    to_goal = rg.gather(2, j[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
    dist = to_goal.norm(dim=-1, keepdim=True)
    arrive = _toward(to_goal, 1.0) * BO["max_speed"] * (dist / BO["slow_radius"]).clamp(max=1.0) - vel
    return BO["w_sep"] * sep + BO["w_goal"] * arrive


def fly(ctrl, sc, cfg, steps):
    sim = cfg.sim
    pos, vel = sc["start"].clone(), torch.zeros_like(sc["start"])
    B, N, _ = pos.shape
    all_alive = torch.ones(B, N, dtype=torch.bool)
    P, V, A, AL, DR, Y = [pos], [vel], [], [all_alive], [torch.zeros(B, dtype=torch.bool)], [torch.zeros(B, N)]
    state, prev = {}, None
    for t in range(steps):
        dropped = t >= sc["t_drop"]
        alive = torch.where(dropped[:, None], sc["alive_after"], all_alive)
        goals = torch.where(dropped[:, None, None], sc["goals_after"], sc["goals"])
        gvalid = torch.where(dropped[:, None], sc["goal_valid_after"], all_alive)
        changed = prev is None or bool((dropped != prev).any())
        prev = dropped
        u = ctrl(pos, vel, goals, alive, gvalid, state, changed)
        u = u * (sim.a_max / u.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1.0)
        m = alive[..., None]
        nv = vel + sim.dt * u
        pos = torch.where(m, pos + sim.dt * nv, pos)
        vel = torch.where(m, nv, torch.zeros_like(vel))
        P.append(pos); V.append(vel); A.append(u * m); AL.append(alive); DR.append(dropped); Y.append(Y[-1])
    st = lambda xs: torch.stack(xs, 1)
    return Flight(st(P), st(V), st(A), st(AL), st(DR), st(Y))


def main():
    cfg = load_config(**DEFAULTS)
    sets = load_or_build_knockout_test(cfg)
    res = {}
    for name, ctrl in (("Hungarian + PD", hungarian_pd), ("Boids (tuned)", boids)):
        res[name] = {}
        for m, sc in sets.items():
            met = metrics9(fly(ctrl, sc, cfg, cfg.sim.steps), sc, cfg.sim.dt, cfg.metrics, cfg.loss.d_min)
            s = summarize9(met, cfg.metrics)
            idx = np.where(sc["t_drop"].numpy() * cfg.sim.dt >= 4.5)[0]
            s["late_formed"] = summarize9({k: v[idx] for k, v in met.items()}, cfg.metrics)["formed"] if len(idx) else float("nan")
            res[name][m] = s
        print(f"done {name}", flush=True)
    lines = ["Phase 3 baselines on the Phase 10 knock-out test set without obstacles (185 held-out test items, N = 16,",
             "m drones knocked out at 1-6 s with the shape redrawn, 10 s flights, training simulator).", ""]
    head = (f"{'method':16s} {'m':>2} {'coverage':>9} {'formed':>7} {'t form':>7} {'contact':>8} {'coll':>6} "
            f"{'closest':>8} {'recovery':>9} {'late formed':>12}")
    lines += [head, "-" * len(head)]
    for name, rm in res.items():
        for m, s in rm.items():
            rec = f"{s['recovery']:.2f}s" if m else "-"
            late = f"{s['late_formed']:.0%}" if m else "-"
            lines.append(f"{name:16s} {m:>2} {s['coverage']:>9.1%} {s['formed']:>7.0%} {s['time_to_form']:>6.2f}s "
                         f"{s['contact']:>8.1%} {s['collisions']:>6.1f} {s['closest_median'] * 100:>6.1f}cm {rec:>9} {late:>12}")
        lines.append("")
    print("\n".join(lines))
    out = ROOT / "docs/figures/phase9"
    (out / "baselines_test.json").write_text(json.dumps({n: {str(m): s for m, s in rm.items()} for n, rm in res.items()}, indent=1))
    (out / "baselines_test.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
