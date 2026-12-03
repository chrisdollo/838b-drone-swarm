"""What each drone senses. All offsets are in world-aligned axes, relative to the drone.

Per drone, 2 + 4 k_nb + 3 k_goal numbers (82 with the default k_nb = 8, k_goal = 16):
  own velocity                                                 2
  k_nb nearest other drones: (dx, dy, dvx, dvy), nearest first  4 k_nb   (zero-padded when N - 1 < k_nb)
  k_goal nearest goals: (dx, dy), nearest first                2 k_goal (zero-padded when N < k_goal)
  for those goals, "taken" = another drone within 0.2 m         k_goal   (0/1, no gradient)
"""

import torch


def observe(pos: torch.Tensor, vel: torch.Tensor, goals: torch.Tensor,
            k_nb: int = 6, k_goal: int = 6, taken_radius: float = 0.2) -> torch.Tensor:
    """pos, vel [B, N, 2], goals [B, M, 2] -> observations [B, N, 2 + 4 k_nb + 3 k_goal]."""
    B, N, _ = pos.shape
    M = goals.shape[1]

    # neighbours: offsets other - me, sorted nearest first, self excluded
    rel_p = pos[:, None, :, :] - pos[:, :, None, :]                    # [B, N(me), N(other), 2]
    rel_v = vel[:, None, :, :] - vel[:, :, None, :]
    d2 = (rel_p.detach() ** 2).sum(-1) + torch.eye(N, device=pos.device) * 1e9
    k = min(k_nb, N - 1)
    idx = d2.topk(k, dim=-1, largest=False).indices                   # [B, N, k]
    gather = lambda x: x.gather(2, idx[..., None].expand(-1, -1, -1, 2))
    nb = torch.cat([gather(rel_p), gather(rel_v)], -1)                 # [B, N, k, 4]
    if k < k_nb:
        nb = torch.cat([nb, nb.new_zeros(B, N, k_nb - k, 4)], 2)

    # goals: offsets goal - me, nearest first
    rel_g = goals[:, None, :, :] - pos[:, :, None, :]                  # [B, N, M, 2]
    dg = (rel_g.detach() ** 2).sum(-1).sqrt()                          # [B, N, M]
    kg = min(k_goal, M)
    gidx = dg.topk(kg, dim=-1, largest=False).indices                 # [B, N, kg]
    g = rel_g.gather(2, gidx[..., None].expand(-1, -1, -1, 2))         # [B, N, kg, 2]

    # taken: some OTHER drone within taken_radius of that goal
    close = (dg < taken_radius).float()                                # [B, N(drone), M]
    others = close.sum(1, keepdim=True) - close                        # drones other than me near goal j
    taken = (others > 0).float().gather(2, gidx)                       # [B, N, kg]
    if kg < k_goal:
        g = torch.cat([g, g.new_zeros(B, N, k_goal - kg, 2)], 2)
        taken = torch.cat([taken, taken.new_zeros(B, N, k_goal - kg)], 2)

    return torch.cat([vel, nb.reshape(B, N, -1), g.reshape(B, N, -1), taken], -1)
