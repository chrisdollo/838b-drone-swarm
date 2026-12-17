"""Phase 9 obstacles: spheres and vertical (infinite) cylinders.

An obstacle set is a tensor [B, K, 5] = (cx, cy, cz, r, kind) with kind 0 = sphere, 1 = vertical cylinder
(cz unused), plus a mask [B, K] of real slots (scenes have different counts; empty slots are padding).

    sample_obstacles   numpy, one scene: placed between starts and goals, clear of every start and goal
    surface_distance   torch, distance from points to the nearest obstacle surface (differentiable in the points)
    ray_hits           torch, first hit distance along rays (used by the depth camera, no gradient needed)
"""

import numpy as np
import torch

SPHERE, CYLINDER = 0, 1
FAR = 1e3          # m, distance reported when a scene has no obstacle
_EPS = 1e-9


def _surface_np(p: np.ndarray, ob: np.ndarray) -> np.ndarray:
    """Distance from points p [M, 3] to the surface of one obstacle (cx, cy, cz, r, kind)."""
    c, r, kind = ob[:3], ob[3], ob[4]
    d = p[:, :2] - c[:2] if kind == CYLINDER else p - c
    return np.linalg.norm(d, axis=1) - r


def sample_obstacles(starts: np.ndarray, goal_sets: list[np.ndarray], rng: np.random.Generator, p9) -> np.ndarray:
    """Obstacles for one scene [K, 5], K in 0..n_max.

    With probability p9.free_frac the scene has none; otherwise K ~ U{1..n_max}. Each obstacle: sphere or vertical
    cylinder (equal odds), radius U(r_range). Its centre is a random point on the segment from a random start to a
    random goal (fraction U(0.2, 0.8)), jittered by N(0, place_jitter^2) per axis, so it lies where drones fly.
    Rejected if any start is closer than start_clearance to its surface, or any goal (of every goal set, before and
    after a knock-out) closer than goal_clearance; after place_tries rejections that obstacle is skipped.
    With p9.fixed_kind (data_version 2), each obstacle's kind is drawn once, before its tries; otherwise (version 1)
    it is redrawn on every try, which favours spheres (a pillar fails the clearance checks far more often)."""
    fixed = getattr(p9, "fixed_kind", False)
    if rng.random() < p9.free_frac:
        return np.zeros((0, 5))
    k = int(rng.integers(1, p9.n_obstacles_max + 1))
    goals = np.concatenate(goal_sets, 0)
    out = []
    for _ in range(k):
        kind0 = CYLINDER if rng.random() < 0.5 else SPHERE
        for _ in range(p9.place_tries):
            kind = kind0 if fixed else CYLINDER if rng.random() < 0.5 else SPHERE
            r = rng.uniform(*p9.radius_range)
            s, g = starts[rng.integers(len(starts))], goal_sets[0][rng.integers(len(goal_sets[0]))]
            c = s + rng.uniform(0.2, 0.8) * (g - s) + rng.normal(0, p9.place_jitter, 3)
            ob = np.array([*c, r, kind])
            if (_surface_np(starts, ob).min() >= p9.start_clearance
                    and _surface_np(goals, ob).min() >= p9.goal_clearance):
                out.append(ob)
                break
    return np.array(out).reshape(-1, 5)


def pad_obstacles(obs_list: list[np.ndarray], k_max: int) -> tuple[torch.Tensor, torch.Tensor]:
    """List of [K_b, 5] -> padded [B, k_max, 5] and mask [B, k_max]."""
    B = len(obs_list)
    t = torch.zeros(B, k_max, 5)
    m = torch.zeros(B, k_max, dtype=torch.bool)
    for b, o in enumerate(obs_list):
        t[b, :len(o)] = torch.as_tensor(o, dtype=torch.float32)
        m[b, :len(o)] = True
    return t, m


def surface_distance(pos: torch.Tensor, obst: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """pos [B, ..., 3] -> distance to the nearest obstacle surface [B, ...] (FAR without obstacles).
    Negative inside an obstacle. Differentiable in pos."""
    B = pos.shape[0]
    lead = pos.shape[1:-1]
    p = pos.reshape(B, -1, 1, 3)                                         # [B, P, 1, 3]
    c = obst[:, None, :, :3]                                             # [B, 1, K, 3]
    diff = p - c
    cyl = (obst[:, None, :, 4] == CYLINDER)                              # [B, 1, K]
    d_sph = torch.sqrt((diff ** 2).sum(-1) + _EPS)
    d_cyl = torch.sqrt((diff[..., :2] ** 2).sum(-1) + _EPS)
    d = torch.where(cyl, d_cyl, d_sph) - obst[:, None, :, 3]             # [B, P, K]
    d = torch.where(mask[:, None, :], d, torch.full_like(d, FAR))
    if d.shape[-1] == 0:
        return torch.full((B, *lead), FAR, device=pos.device, dtype=pos.dtype)
    return d.amin(-1).reshape(B, *lead)


def _sphere_t(o: torch.Tensor, d: torch.Tensor, c: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """First positive hit parameter t of rays o + t d against spheres; inf where missed.
    o [B, N, 1, 1, D], d [B, N, R, 1, D], c [B, 1|N, 1, K, D], r [B, 1|N, 1, K] -> [B, N, R, K].
    A ray starting inside a sphere hits at t = 0."""
    oc = o - c                                                           # [B, N, 1, K, D]
    a = (d * d).sum(-1)                                                  # [B, N, R, 1]
    b = (d * oc).sum(-1)                                                 # [B, N, R, K]
    cc = (oc * oc).sum(-1) - r ** 2                                      # [B, N, 1, K]
    disc = b * b - a * cc
    t = (-b - torch.sqrt(disc.clamp(min=0))) / a.clamp(min=_EPS)
    hit = (disc > 0) & (t > 0) & (a > _EPS)
    t = torch.where(hit, t, torch.full_like(t, float("inf")))
    return torch.where(cc < 0, torch.zeros_like(t), t)                   # origin inside


def ray_hits(o: torch.Tensor, d: torch.Tensor, obst: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Rays from o [B, N, 3] along d [B, N, R, 3] -> nearest obstacle hit t [B, N, R] (inf if none).
    t is in units of |d| (the camera uses d with forward component 1, so t is z-depth)."""
    if obst.shape[1] == 0:
        return torch.full(d.shape[:-1], float("inf"), device=d.device)
    oo, dd = o[:, :, None, None, :], d[:, :, :, None, :]
    c, r = obst[:, None, None, :, :3], obst[:, None, None, :, 3]
    t_s = _sphere_t(oo, dd, c, r)
    t_c = _sphere_t(oo[..., :2], dd[..., :2], c[..., :2], r)            # vertical cylinder = circle in xy
    cyl = (obst[:, None, None, :, 4] == CYLINDER)
    t = torch.where(cyl, t_c, t_s)
    t = torch.where(mask[:, None, None, :], t, torch.full_like(t, float("inf")))
    return t.amin(-1)
