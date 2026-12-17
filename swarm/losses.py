"""Training loss for Phase 2, accumulated over the whole flight.

L = mean_t shape(p_t, goals)                       shape term, uniform over t = 1..T:
                                                     "assigned": |p_i - g_{sigma(i)}|^2, sigma = Hungarian
                                                       matching on the START positions, fixed for the flight
                                                     "energy": energy distance (no assignment)
  + w_collision * mean_t,pairs max(0, d_min - d)^2 collisions ("squared"; "inverse" barrier: see collision_penalty)
  + w_acc  * mean |a_t|^2                           smoothness: acceleration
  + w_jerk * mean |(a_t - a_{t-1}) / dt|^2          smoothness: jerk
  + w_stop * mean |v_T|^2                           stop at the end
  + w_contact * sum_pairs max(0, d_safe - min_t d)^2   closest approach of each pair (Phase 4; 0 = off)
All terms are averaged over the scenes in the batch.
"""

import torch

_EPS = 1e-6


def pdist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise distances [..., n, m], smooth at zero."""
    return torch.sqrt(((a[..., :, None, :] - b[..., None, :, :]) ** 2).sum(-1) + _EPS)


def energy_distance(p: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """2 E|p - g| - E|p - p'| - E|g - g'| for point sets p [..., N, 2], g [..., M, 2] -> [...]."""
    return 2 * pdist(p, g).mean((-1, -2)) - pdist(p, p).mean((-1, -2)) - pdist(g, g).mean((-1, -2))


BARRIER_FLOOR = 0.02   # m, the inverse barrier uses sqrt(d^2 + floor^2), so it stays finite at d = 0


def collision_penalty(pos: torch.Tensor, d_min: float, kind: str = "squared") -> torch.Tensor:
    """pos [B, T, N, 2] -> mean over steps and drone pairs of the pair penalty, per scene [B].
    squared: max(0, d_min - d)^2               gentle, bounded by d_min^2
    inverse: max(0, 1/d' - 1/d_min)^2, d' = sqrt(d^2 + floor^2)   barrier, ~1/d^2 for near-misses"""
    N = pos.shape[-2]
    d = pdist(pos, pos)
    iu = torch.triu_indices(N, N, 1, device=pos.device)
    d = d[..., iu[0], iu[1]]
    if kind == "inverse":
        pen = torch.relu(1 / torch.sqrt(d ** 2 + BARRIER_FLOOR ** 2) - 1 / d_min) ** 2
    elif kind == "squared":
        pen = torch.relu(d_min - d) ** 2
    else:
        raise ValueError(f"unknown collision penalty: {kind}")
    return pen.mean((-1, -2))


def closest_approach_penalty(pos: torch.Tensor, d_safe: float) -> torch.Tensor:
    """pos [B, T, N, 2] -> sum over drone pairs of max(0, d_safe - min_t d_ij)^2, per scene [B].
    Each pair is penalized once, at its closest moment, so a brief near-crash is not diluted by the
    averaging over steps and pairs of collision_penalty (Phase 4, 2026-12-11)."""
    N = pos.shape[-2]
    iu = torch.triu_indices(N, N, 1, device=pos.device)
    closest = pdist(pos, pos)[..., iu[0], iu[1]].amin(1)            # [B, pairs]
    return (torch.relu(d_safe - closest) ** 2).sum(-1)


def hungarian_distance(p: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Mean squared distance to a one-to-one matched goal (assignment per scene and step, no gradient)."""
    from scipy.optimize import linear_sum_assignment
    d2 = ((p[..., :, None, :] - g[..., None, :, :]) ** 2).sum(-1)     # [B, T, N, M]
    flat = d2.detach().cpu().reshape(-1, *d2.shape[-2:]).numpy()
    cols = torch.stack([torch.as_tensor(linear_sum_assignment(m)[1]) for m in flat]).reshape(*d2.shape[:-1])
    return d2.gather(-1, cols[..., None].to(d2.device)).squeeze(-1).mean(-1)


def start_assignment(start: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
    """Hungarian matching of drones to goals on the start positions (min total squared distance,
    so straight paths never cross). start [B, N, 2], goals [B, N, 2] -> goal index per drone [B, N]."""
    from scipy.optimize import linear_sum_assignment
    d2 = ((start[:, :, None] - goals[:, None]) ** 2).sum(-1).detach().cpu().numpy()
    return torch.stack([torch.as_tensor(linear_sum_assignment(m)[1]) for m in d2]).to(start.device)


def assigned_distance(pos: torch.Tensor, goals: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """pos [B, T, N, 2], each drone's own goal goals[b, sigma[b, i]] -> mean_i |p_i - g|^2, per step [B, T]."""
    own = goals.gather(1, sigma[..., None].expand(-1, -1, goals.shape[-1]))      # [B, N, 2]
    return ((pos - own[:, None]) ** 2).sum(-1).mean(-1)


def flight_loss(traj, goals: torch.Tensor, lcfg, dt: float, w_collision: float | None = None) -> tuple[torch.Tensor, dict]:
    """w_collision: overrides lcfg.w_collision (the training ramp sets it per iteration)."""
    w_coll = lcfg.w_collision if w_collision is None else w_collision
    pos = traj.pos[:, 1:]                                           # [B, T, N, 2], t = 1..T
    kind = getattr(lcfg, "shape", "energy")
    if kind == "assigned":
        per_t = assigned_distance(pos, goals, start_assignment(traj.pos[:, 0], goals))   # [B, T]
    else:
        shape_fn = hungarian_distance if kind == "hungarian" else energy_distance
        per_t = shape_fn(pos, goals[:, None].expand(-1, pos.shape[1], -1, -1))   # [B, T]
    if getattr(lcfg, "time_weighting", "uniform") == "final":
        shape = per_t[:, -1]
    else:
        shape = per_t.mean(1)                                       # uniform weights over t
    coll = collision_penalty(pos, lcfg.d_min, getattr(lcfg, "collision", "squared"))
    acc = (traj.acc ** 2).sum(-1).mean((1, 2))
    jerk = (((traj.acc[:, 1:] - traj.acc[:, :-1]) / dt) ** 2).sum(-1).mean((1, 2))
    stop = (traj.vel[:, -1] ** 2).sum(-1).mean(-1)
    parts = dict(shape=shape.mean(), collision=coll.mean(), acc=acc.mean(), jerk=jerk.mean(), stop=stop.mean())
    total = (parts["shape"] + w_coll * parts["collision"] + lcfg.w_acc * parts["acc"]
             + lcfg.w_jerk * parts["jerk"] + lcfg.w_stop * parts["stop"])
    w_contact = getattr(lcfg, "w_contact", 0.0)
    if w_contact:
        parts["contact"] = closest_approach_penalty(pos, lcfg.d_safe).mean()
        total = total + w_contact * parts["contact"]
    return total, {k: v.item() for k, v in parts.items()}
