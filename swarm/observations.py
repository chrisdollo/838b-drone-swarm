"""What each drone senses. All offsets are in world-aligned axes, relative to the drone.

Per drone, 2 + 4 k_nb + 3 k_goal numbers in 2D (110 with k_nb = 15, k_goal = 16); in D dimensions
D + 2D k_nb + (D + 1) k_goal (157 in 3D, Phase 7):
  own velocity                                                 2
  k_nb nearest other drones: (dx, dy, dvx, dvy), nearest first  4 k_nb   (zero-padded when N - 1 < k_nb)
  k_goal nearest goals: (dx, dy), nearest first                2 k_goal (zero-padded when N < k_goal)
  for those goals, "taken" = another drone within 0.2 m         k_goal   (0/1, no gradient)

With a sensing radius R > 0, a drone sees only drones and goals within R of itself: every slot
outside R is zeroed, and one "visible" flag per drone slot and per goal slot is added
(2 + 5 k_nb + 4 k_goal numbers). "Taken" then counts only drones the observer can see.
"""

import torch


def obs_size(k_nb: int, k_goal: int, sense_radius: float = 0.0, dim: int = 2) -> int:
    """Length of one drone's observation (dim = 2 or 3)."""
    flag = 1 if sense_radius > 0 else 0
    return dim + (2 * dim + flag) * k_nb + (dim + 1 + flag) * k_goal


def observe(pos: torch.Tensor, vel: torch.Tensor, goals: torch.Tensor,
            k_nb: int = 6, k_goal: int = 6, taken_radius: float = 0.2,
            sense_radius: float = 0.0) -> torch.Tensor:
    """pos, vel [B, N, D], goals [B, M, D] -> observations [B, N, obs_size(k_nb, k_goal, sense_radius, D)]."""
    B, N, D = pos.shape
    M = goals.shape[1]
    limited = sense_radius > 0

    # neighbours: offsets other - me, sorted nearest first, self excluded
    rel_p = pos[:, None, :, :] - pos[:, :, None, :]                    # [B, N(me), N(other), 2]
    rel_v = vel[:, None, :, :] - vel[:, :, None, :]
    d2 = (rel_p.detach() ** 2).sum(-1) + torch.eye(N, device=pos.device) * 1e9
    k = min(k_nb, N - 1)
    knn = d2.topk(k, dim=-1, largest=False)
    idx = knn.indices                                                  # [B, N, k]
    gather = lambda x: x.gather(2, idx[..., None].expand(-1, -1, -1, D))
    nb = torch.cat([gather(rel_p), gather(rel_v)], -1)                 # [B, N, k, 4]
    if limited:
        vis = (knn.values < sense_radius ** 2).float()                 # [B, N, k]
        nb = torch.cat([nb * vis[..., None], vis[..., None]], -1)      # [B, N, k, 5]
    if k < k_nb:
        nb = torch.cat([nb, nb.new_zeros(B, N, k_nb - k, nb.shape[-1])], 2)

    # goals: offsets goal - me, nearest first
    rel_g = goals[:, None, :, :] - pos[:, :, None, :]                  # [B, N, M, 2]
    dg = (rel_g.detach() ** 2).sum(-1).sqrt()                          # [B, N, M]
    kg = min(k_goal, M)
    gidx = dg.topk(kg, dim=-1, largest=False).indices                 # [B, N, kg]
    g = rel_g.gather(2, gidx[..., None].expand(-1, -1, -1, D))         # [B, N, kg, D]

    # taken: some OTHER drone within taken_radius of that goal (with a radius: one the observer sees)
    close = (dg < taken_radius).float()                                # [B, N(drone), M]
    if limited:
        sees = (d2 < sense_radius ** 2).float()                        # [B, N(me), N(other)], self excluded
        others = sees @ close                                          # [B, N(me), M]
    else:
        others = close.sum(1, keepdim=True) - close                    # drones other than me near goal j
    taken = (others > 0).float().gather(2, gidx)                       # [B, N, kg]
    parts = [g, taken[..., None]]
    if limited:
        gvis = (dg.gather(2, gidx) < sense_radius).float()             # [B, N, kg]
        parts = [g * gvis[..., None], (taken * gvis)[..., None], gvis[..., None]]
    gl = torch.cat(parts, -1)                                          # [B, N, kg, 3 or 4]
    if kg < k_goal:
        gl = torch.cat([gl, gl.new_zeros(B, N, k_goal - kg, gl.shape[-1])], 2)

    # same layout as before: all goal offsets, then all taken flags, then (radius) all visible flags
    goal_feats = [gl[..., :D].reshape(B, N, -1)] + [gl[..., j] for j in range(D, gl.shape[-1])]
    return torch.cat([vel, nb.reshape(B, N, -1), *goal_feats], -1)
