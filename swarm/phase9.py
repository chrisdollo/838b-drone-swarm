"""Phase 9: depth camera + relative states, obstacles, drones knocked out mid-flight (docs/phase9.md).

Pieces (settings in the `phase9` section of configs/default.yaml):
    camera_dirs / render_depth   forward depth camera per drone, ray cast against obstacles and the other drones
    update_yaw                   heading: follows the horizontal velocity through a first-order lag (no gradient)
    observe9                     own velocity, k nearest drones, k nearest goals, all in the heading frame
    DepthPolicy                  Back to Newton's CNN + GRU, outputs a 3D acceleration in the heading frame
    rollout9                     closed-loop flight with knock-outs and the shape redrawn for the survivors
    loss9, metrics9              Phase 7 loss + drone-obstacle term, masked to live drones; metrics incl. new ones

A scene batch (swarm/dataset9.py) is a dict of tensors:
    start [B, N, 3], goals [B, N, 3]                        before any knock-out (N = drones at the start)
    goals_after [B, N, 3], goal_valid_after [B, N]          shape redrawn for the survivors (first n_after slots)
    alive_after [B, N]                                      which drones survive the knock-out
    t_drop [B]                                              step of the knock-out (a huge number: none)
    obst [B, K, 5], obst_mask [B, K]                        obstacles (swarm/obstacles.py)
"""

import math
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

from swarm.obstacles import FAR, _sphere_t, ray_hits, surface_distance
from swarm.sim import State, decay_gradient, step

NO_DROP = 10 ** 9
BIG = 1e6


# ---------------------------------------------------------------- heading and frames

def rotate_to_heading(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """World vectors x [..., 3] -> heading frame (x forward and level, y left, z up). c, s = cos, sin yaw,
    broadcastable to x[..., 0]."""
    return torch.stack(torch.broadcast_tensors(c * x[..., 0] + s * x[..., 1], -s * x[..., 0] + c * x[..., 1], x[..., 2]), -1)


def rotate_to_world(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return torch.stack(torch.broadcast_tensors(c * x[..., 0] - s * x[..., 1], s * x[..., 0] + c * x[..., 1], x[..., 2]), -1)


@torch.no_grad()
def update_yaw(yaw: torch.Tensor, vel: torch.Tensor, dt: float, p9) -> torch.Tensor:
    """yaw [B, N] turns toward the horizontal velocity direction at rate p9.yaw_rate (first-order lag);
    held while the horizontal speed is below p9.yaw_min_speed."""
    target = torch.atan2(vel[..., 1], vel[..., 0])
    err = torch.remainder(target - yaw + math.pi, 2 * math.pi) - math.pi
    moving = vel[..., :2].norm(dim=-1) > p9.yaw_min_speed
    return yaw + torch.where(moving, (1 - math.exp(-p9.yaw_rate * dt)) * err, torch.zeros_like(err))


def initial_yaw(start: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
    """Each drone starts facing the centroid of the goals (horizontally)."""
    d = goals.mean(1, keepdim=True) - start
    return torch.atan2(d[..., 1], d[..., 0])


# ---------------------------------------------------------------- depth camera

def camera_dirs(p9, device) -> torch.Tensor:
    """Ray directions [H * W, 3] in the heading frame, row-major from the top-left pixel. Forward component of the
    unpitched ray = 1, so the hit parameter t is z-depth (what a depth camera reports). Pitched up by cam_pitch_deg."""
    W, H = p9.img_w, p9.img_h
    tx = p9.fov_x_half_tan
    ty = tx * H / W
    u = (2 * (torch.arange(W, device=device) + 0.5) / W - 1) * tx          # image right = -y
    v = (2 * (torch.arange(H, device=device) + 0.5) / H - 1) * ty          # image down = -z
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    d = torch.stack([torch.ones_like(uu), -uu, -vv], -1).reshape(-1, 3)
    th = math.radians(p9.cam_pitch_deg)
    x, z = d[:, 0], d[:, 2]
    return torch.stack([math.cos(th) * x - math.sin(th) * z, d[:, 1], math.sin(th) * x + math.cos(th) * z], -1)


@torch.no_grad()
def render_depth(pos, yaw, alive, obst, obst_mask, dirs, p9, noise: bool = True) -> torch.Tensor:
    """Depth image per drone -> network input [B, N, 1, H / pool, W / pool]:
    z-depth to the nearest obstacle or live drone (an ellipsoid, horizontal radius drone_r_xy, vertical drone_r_z),
    clamped to [depth_min, depth_max], mapped to 3 / depth - 0.6, Gaussian pixel noise, then max-pooled."""
    B, N, _ = pos.shape
    c, s = torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]
    d = rotate_to_world(dirs[None, None], c, s)                           # [B, N, R, 3]
    t = ray_hits(pos, d, obst, obst_mask)                                 # [B, N, R]
    # other drones: scale z so the ellipsoid becomes a sphere of radius drone_r_xy
    k = p9.drone_r_xy / p9.drone_r_z
    sc = torch.tensor([1.0, 1.0, k], device=pos.device)
    o = (pos * sc)[:, :, None, None, :]                                   # [B, N, 1, 1, 3]
    dd = (d * sc)[:, :, :, None, :]                                       # [B, N, R, 1, 3]
    others = (pos * sc)[:, None, None, :, :]                              # [B, 1, 1, N, 3]
    r = torch.full((B, 1, 1, N), p9.drone_r_xy, device=pos.device)
    td = _sphere_t(o, dd, others, r)                                      # [B, N, R, N]
    visible = alive[:, None, :] & ~torch.eye(N, dtype=torch.bool, device=pos.device)[None]   # [B, N(me), N(other)]
    td = torch.where(visible[:, :, None, :], td, torch.full_like(td, float("inf")))
    t = torch.minimum(t, td.amin(-1))
    depth = t.clamp(p9.depth_min, p9.depth_max)
    x = 3.0 / depth - 0.6
    if noise and p9.depth_noise > 0:
        x = x + p9.depth_noise * torch.randn_like(x)
    x = x.reshape(B * N, 1, p9.img_h, p9.img_w)
    x = F.max_pool2d(x, p9.pool)
    return x.reshape(B, N, 1, *x.shape[-2:])


# ---------------------------------------------------------------- observation

def obs_size9(k_nb: int, k_goal: int, flags: bool) -> int:
    f = 1 if flags else 0
    return 3 + (6 + f) * k_nb + (4 + f) * k_goal


def observe9(pos, vel, yaw, goals, goal_valid, alive, k_nb: int, k_goal: int, flags: bool,
             taken_radius: float = 0.2) -> torch.Tensor:
    """Per drone, in its heading frame:
        own velocity                                           3
        k_nb nearest live drones: (dp, dv), nearest first      6 k_nb   (+ present flag each with flags)
        k_goal nearest valid goals: dp                         3 k_goal
        "taken" (another live drone within taken_radius)       k_goal   (no gradient)
        present flag per goal slot (flags only)                k_goal
    Empty slots (fewer live drones / goals than slots) are zeros."""
    B, N, D = pos.shape
    M = goals.shape[1]
    c, s = torch.cos(yaw), torch.sin(yaw)
    cn, sn = c[..., None], s[..., None]                                   # broadcast over the other axis

    rel_p = pos[:, None, :, :] - pos[:, :, None, :]                       # [B, me, other, 3]
    rel_v = vel[:, None, :, :] - vel[:, :, None, :]
    excl = torch.eye(N, dtype=torch.bool, device=pos.device)[None] | ~alive[:, None, :]
    d2 = (rel_p.detach() ** 2).sum(-1) + excl * BIG
    k = min(k_nb, N - 1)
    knn = d2.topk(k, dim=-1, largest=False)
    idx = knn.indices
    present = (knn.values < BIG / 2).float()                              # [B, N, k]
    g = lambda x: x.gather(2, idx[..., None].expand(-1, -1, -1, D))
    nb = torch.cat([rotate_to_heading(g(rel_p), cn, sn), rotate_to_heading(g(rel_v), cn, sn)], -1) * present[..., None]
    if flags:
        nb = torch.cat([nb, present[..., None]], -1)
    if k < k_nb:
        nb = torch.cat([nb, nb.new_zeros(B, N, k_nb - k, nb.shape[-1])], 2)

    rel_g = goals[:, None, :, :] - pos[:, :, None, :]                     # [B, N, M, 3]
    dg = (rel_g.detach() ** 2).sum(-1).sqrt()
    dgm = dg + (~goal_valid[:, None, :]) * BIG
    kg = min(k_goal, M)
    gk = dgm.topk(kg, dim=-1, largest=False)
    gidx = gk.indices
    gpres = (gk.values < BIG / 2).float()
    goff = rotate_to_heading(rel_g.gather(2, gidx[..., None].expand(-1, -1, -1, D)), cn, sn) * gpres[..., None]
    close = ((dg < taken_radius) & alive[:, :, None]).float()            # [B, drone, goal]
    others = close.sum(1, keepdim=True) - close
    taken = (others > 0).float().gather(2, gidx) * gpres
    parts = [goff.reshape(B, N, -1), taken]
    if flags:
        parts.append(gpres)
    pad = k_goal - kg
    if pad > 0:
        parts = [torch.cat([parts[0], parts[0].new_zeros(B, N, 3 * pad)], -1)] + \
                [torch.cat([p_, p_.new_zeros(B, N, pad)], -1) for p_ in parts[1:]]
    own = rotate_to_heading(vel, c, s)
    return torch.cat([own, nb.reshape(B, N, -1), *parts], -1)


# ---------------------------------------------------------------- policy

class DepthPolicy(nn.Module):
    """Back to Newton's network (Zhang et al., code model.py), with our state vector and a 3D acceleration output.
    image [M, 1, 12, 16] -> Conv(1->32, k2, s2) -> Conv(32->64, k3) -> Conv(64->128, k3) (LeakyReLU 0.05, no bias)
    -> flatten 1024 -> Linear(1024, hidden, no bias); state -> Linear(obs, hidden) (weight x0.5 at init);
    sum -> LeakyReLU -> GRUCell(hidden) -> LeakyReLU -> Linear(hidden, 3, no bias, weight x0.01 at init)
    -> a_max * tanh, per axis (as the Phase 2 MLP)."""

    def __init__(self, obs_dim: int, a_max: float, hidden: int = 192, depth: bool = True, img_hw=(12, 16)):
        super().__init__()
        self.depth, self.a_max, self.hidden = depth, a_max, hidden
        act = nn.LeakyReLU(0.05)
        if depth:
            self.cnn = nn.Sequential(nn.Conv2d(1, 32, 2, 2, bias=False), act, nn.Conv2d(32, 64, 3, bias=False), act,
                                     nn.Conv2d(64, 128, 3, bias=False), act, nn.Flatten())
            with torch.no_grad():
                n_flat = self.cnn(torch.zeros(1, 1, *img_hw)).shape[-1]
            self.img_fc = nn.Linear(n_flat, hidden, bias=False)
        self.v_proj = nn.Linear(obs_dim, hidden)
        self.gru = nn.GRUCell(hidden, hidden)
        self.fc = nn.Linear(hidden, 3, bias=False)
        self.act = act
        with torch.no_grad():
            self.v_proj.weight.mul_(0.5)
            self.fc.weight.mul_(0.01)

    def forward(self, img, obs, h):
        """img [M, 1, h, w] (or None), obs [M, obs_dim], h [M, hidden] -> (acceleration [M, 3], new h)."""
        x = self.v_proj(obs)
        if self.depth:
            x = x + self.img_fc(self.cnn(img))
        h = self.gru(self.act(x), h)
        return self.a_max * torch.tanh(self.fc(self.act(h))), h


def make_policy9(p9, a_max: float) -> DepthPolicy:
    return DepthPolicy(obs_size9(p9.k_neighbors, p9.k_goals, p9.flags), a_max, p9.hidden, p9.depth,
                       (p9.img_h // p9.pool, p9.img_w // p9.pool))


# ---------------------------------------------------------------- rollout

class Flight(NamedTuple):
    pos: torch.Tensor      # [B, T+1, N, 3]
    vel: torch.Tensor      # [B, T+1, N, 3]
    acc: torch.Tensor      # [B, T, N, 3]
    alive: torch.Tensor    # [B, T+1, N]  live during the step that ended at this index (index 0: start)
    dropped: torch.Tensor  # [B, T+1]     knock-out has happened (goals_after apply)
    yaw: torch.Tensor      # [B, T+1, N]


def rollout9(policy: DepthPolicy, sc: dict, sim, p9, grad_decay: float = 1.0, noise: bool = True,
             steps: int | None = None) -> Flight:
    """Fly a batch of scenes. At step t_drop the knocked-out drones freeze (no longer seen, drawn or scored)
    and the goals switch to goals_after. Gradient decay on position and velocity as in sim.rollout."""
    steps = sim.steps if steps is None else steps
    pos, vel = sc["start"], torch.zeros_like(sc["start"])
    B, N, _ = pos.shape
    dev = pos.device
    yaw = initial_yaw(pos, sc["goals"])
    h = torch.zeros(B * N, policy.hidden, device=dev)
    dirs = camera_dirs(p9, dev) if policy.depth else None
    all_alive = torch.ones(B, N, dtype=torch.bool, device=dev)
    P, V, A, AL, DR, Y = [pos], [vel], [], [all_alive], [torch.zeros(B, dtype=torch.bool, device=dev)], [yaw]
    for t in range(steps):
        dropped = t >= sc["t_drop"]                                       # [B]
        alive = torch.where(dropped[:, None], sc["alive_after"], all_alive)
        goals = torch.where(dropped[:, None, None], sc["goals_after"], sc["goals"])
        gvalid = torch.where(dropped[:, None], sc["goal_valid_after"], all_alive)
        if grad_decay < 1.0 and t > 0:
            pos, vel = decay_gradient(pos, grad_decay), decay_gradient(vel, grad_decay)
        img = render_depth(pos, yaw, alive, sc["obst"], sc["obst_mask"], dirs, p9, noise).flatten(0, 1) \
            if policy.depth else None
        obs = observe9(pos, vel, yaw, goals, gvalid, alive, p9.k_neighbors, p9.k_goals, p9.flags)
        a_h, h = policy(img, obs.flatten(0, 1), h)
        c, s = torch.cos(yaw), torch.sin(yaw)
        u = rotate_to_world(a_h.reshape(B, N, 3), c, s)
        new, a = step(State(pos, vel), u, sim)
        m = alive[..., None]
        pos = torch.where(m, new.pos, pos)
        vel = torch.where(m, new.vel, torch.zeros_like(vel))
        a = a * m
        yaw = update_yaw(yaw, vel, sim.dt, p9)
        P.append(pos); V.append(vel); A.append(a); AL.append(alive); DR.append(dropped); Y.append(yaw)
    st = lambda xs: torch.stack(xs, 1)
    return Flight(st(P), st(V), st(A), st(AL), st(DR), st(Y))


def goals_at(fl: Flight, sc: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Goals [B, T+1, N, 3] and their validity [B, T+1, N] in force at each recorded index."""
    d = fl.dropped[..., None]
    g = torch.where(d[..., None], sc["goals_after"][:, None], sc["goals"][:, None])
    v = torch.where(d, sc["goal_valid_after"][:, None], torch.ones_like(sc["goal_valid_after"][:, None]))
    return g, v


# ---------------------------------------------------------------- loss

def masked_hungarian(pos, goals, alive, gvalid) -> torch.Tensor:
    """Mean over live drones of |p - g|^2 to the one-to-one matched valid goal (live count = valid count),
    matching per scene and step (no gradient). pos, goals [B, T, N, 3], alive, gvalid [B, T, N] -> [B, T]."""
    d2 = ((pos[..., :, None, :] - goals[..., None, :, :]) ** 2).sum(-1)    # [B, T, N, M]
    cost = d2.detach()
    a, v = alive[..., :, None], gvalid[..., None, :]
    cost = torch.where(a & v, cost, torch.where(~a & ~v, torch.zeros_like(cost), torch.full_like(cost, BIG)))
    flat = cost.cpu().reshape(-1, *cost.shape[-2:]).numpy()
    cols = np.stack([linear_sum_assignment(m)[1] for m in flat]).reshape(*cost.shape[:-1])
    matched = d2.gather(-1, torch.as_tensor(cols, device=d2.device)[..., None]).squeeze(-1)   # [B, T, N]
    af = alive.float()
    return (matched * af).sum(-1) / af.sum(-1).clamp(min=1)


def loss9(fl: Flight, sc: dict, lcfg, p9, dt: float) -> tuple[torch.Tensor, dict]:
    """Phase 7 loss on live drones + w_obstacle * mean over live drone-steps of max(0, d_min - surface distance)^2."""
    pos, alive = fl.pos[:, 1:], fl.alive[:, 1:]
    goals, gvalid = goals_at(fl, sc)
    goals, gvalid = goals[:, 1:], gvalid[:, 1:]
    af = alive.float()
    shape = masked_hungarian(pos, goals, alive, gvalid).mean(1)                       # [B]

    N = pos.shape[2]
    iu = torch.triu_indices(N, N, 1, device=pos.device)
    dd = torch.sqrt(((pos[..., iu[0], :] - pos[..., iu[1], :]) ** 2).sum(-1) + 1e-6)  # [B, T, pairs]
    pm = (alive[..., iu[0]] & alive[..., iu[1]]).float()
    coll = (torch.relu(lcfg.d_min - dd) ** 2 * pm).sum((1, 2)) / pm.sum((1, 2)).clamp(min=1)

    ds = surface_distance(pos, sc["obst"], sc["obst_mask"])                          # [B, T, N]
    obst = (torch.relu(lcfg.d_min - ds) ** 2 * af).sum((1, 2)) / af.sum((1, 2)).clamp(min=1)

    acc = ((fl.acc ** 2).sum(-1) * af).sum((1, 2)) / af.sum((1, 2)).clamp(min=1)
    a2 = alive[:, 1:] & alive[:, :-1]
    jerk = ((((fl.acc[:, 1:] - fl.acc[:, :-1]) / dt) ** 2).sum(-1) * a2).sum((1, 2)) / a2.sum((1, 2)).clamp(min=1)
    stop = ((fl.vel[:, -1] ** 2).sum(-1) * af[:, -1]).sum(-1) / af[:, -1].sum(-1).clamp(min=1)

    parts = dict(shape=shape.mean(), collision=coll.mean(), obstacle=obst.mean(), acc=acc.mean(),
                 jerk=jerk.mean(), stop=stop.mean())
    total = (parts["shape"] + lcfg.w_collision * parts["collision"] + p9.w_obstacle * parts["obstacle"]
             + lcfg.w_acc * parts["acc"] + lcfg.w_jerk * parts["jerk"] + lcfg.w_stop * parts["stop"])
    if getattr(lcfg, "w_contact", 0.0):
        raise NotImplementedError("Phase 9 has no contact term (loss.w_contact must be 0)")
    return total, {k: v.item() for k, v in parts.items()}


# ---------------------------------------------------------------- metrics

def _cov(p, g, r):
    if len(p) == 0:
        return float("nan")
    d = np.linalg.norm(p[:, None] - g[None], axis=-1)
    i, j = linear_sum_assignment(d)
    return float((d[i, j] < r).mean())


def metrics9(fl: Flight, sc: dict, dt: float, mcfg, d_min: float) -> dict:
    """Per-scene metrics (numpy arrays). Earlier metrics on live drones and the goals in force; new ones:
    obstacle_contact (some live drone's centre within obstacle_contact_radius of a surface), obstacle_collisions
    (live drone-steps closer than d_min to a surface), closest_obstacle, success (formed, no drone contact, no obstacle
    contact), path_eff (path length / straight distance to the finally matched goal, mean over survivors),
    recovery (time from the knock-out until coverage of the redrawn shape stays >= form_threshold; nan if no knock-out
    or never)."""
    ds = surface_distance(fl.pos, sc["obst"].to(fl.pos.device), sc["obst_mask"].to(fl.pos.device)).cpu().numpy()
    goals, gvalid = goals_at(fl, {k: (v.to(fl.pos.device) if torch.is_tensor(v) else v) for k, v in sc.items()})
    pos, alive = fl.pos.cpu().numpy(), fl.alive.cpu().numpy()
    goals, gvalid = goals.cpu().numpy(), gvalid.cpu().numpy()
    dropped = fl.dropped.cpu().numpy()
    t_drop = sc["t_drop"].cpu().numpy()
    rows = []
    for b in range(pos.shape[0]):
        T1 = pos.shape[1]
        cov_t = np.array([_cov(pos[b, t][alive[b, t]], goals[b, t][gvalid[b, t]], mcfg.cover_radius) for t in range(T1)])
        ok = cov_t >= mcfg.form_threshold
        bad = np.where(~ok)[0]
        first = 0 if len(bad) == 0 else bad[-1] + 1
        t_form = first * dt if first < T1 else np.nan
        al = alive[b, -1]
        pe, ge = pos[b, -1][al], goals[b, -1][gvalid[b, -1]]
        d_goal = np.linalg.norm(pe[:, None] - ge[None], axis=-1)
        final_err = d_goal.min(1).mean()
        N = pos.shape[2]
        iu = np.triu_indices(N, 1)
        dd = np.linalg.norm(pos[b, 1:, :, None] - pos[b, 1:, None], axis=-1)[:, iu[0], iu[1]]
        pm = alive[b, 1:][:, iu[0]] & alive[b, 1:][:, iu[1]]
        dd = np.where(pm, dd, np.inf)
        dso = np.where(alive[b, 1:], ds[b, 1:], np.inf)
        closest_obs = float(dso.min()) if np.isfinite(dso.min()) else FAR
        # path efficiency of survivors: path length / straight line from the start to the matched final goal
        i, j = linear_sum_assignment(d_goal)
        idx = np.where(al)[0][i]
        L = np.linalg.norm(np.diff(pos[b][:, idx], axis=0), axis=-1).sum(0)
        straight = np.linalg.norm(ge[j] - pos[b][0, idx], axis=-1)
        keep = straight > 0.2
        path_eff = float((L[keep] / straight[keep]).mean()) if keep.any() else np.nan
        rec = np.nan
        if t_drop[b] < T1 and first < T1:
            rec = max(first, int(t_drop[b]) + 1) * dt - t_drop[b] * dt
        rows.append(dict(coverage=cov_t[-1], final_error=final_err, collisions=int((dd < d_min).sum()),
                         time_to_form=t_form, closest=float(dd.min()),
                         obstacle_collisions=int((dso < d_min).sum()), closest_obstacle=closest_obs,
                         path_eff=path_eff, recovery=rec, dropped=bool(dropped[b, -1])))
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def summarize9(m: dict, mcfg) -> dict:
    tf = m["time_to_form"]
    contact = m["closest"] < mcfg.contact_radius
    ocontact = m["closest_obstacle"] < mcfg.obstacle_contact_radius
    nanmean = lambda x: float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")
    return dict(coverage=float(m["coverage"].mean()), final_error=float(m["final_error"].mean()),
                collisions=float(m["collisions"].mean()), formed=float(np.isfinite(tf).mean()),
                time_to_form=float(np.nanmedian(tf)) if np.isfinite(tf).any() else float("nan"),
                contact=float(contact.mean()), closest_median=float(np.median(m["closest"])),
                obstacle_contact=float(ocontact.mean()), obstacle_collisions=float(m["obstacle_collisions"].mean()),
                closest_obstacle_median=float(np.median(m["closest_obstacle"])),
                success=float((np.isfinite(tf) & ~contact & ~ocontact).mean()),
                path_eff=nanmean(m["path_eff"]), recovery=float(np.nanmedian(m["recovery"])) if np.isfinite(m["recovery"]).any() else float("nan"))
