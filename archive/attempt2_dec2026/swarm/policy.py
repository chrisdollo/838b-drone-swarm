"""Shared decentralized policy (Phase 2): one MLP, copied onto every drone."""

import torch
from torch import nn

from swarm.observations import observe

OBS_DIM = 44


def obs_dim(pcfg) -> int:
    """Observation size for a policy config: own velocity 2 + 4 per neighbour + (2 + taken flag) per goal."""
    return 2 + 4 * pcfg.k_neighbors + 3 * pcfg.k_goals


class Policy(nn.Module):
    """44 -> [64, 64] -> 2, SiLU; each output axis squashed to (-a_max, a_max): a = a_max * tanh(r)."""

    def __init__(self, hidden=(64, 64), a_max: float = 2.0, obs_dim: int = OBS_DIM):
        super().__init__()
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.SiLU()]
            d = h
        layers.append(nn.Linear(d, 2))
        self.net = nn.Sequential(*layers)
        self.a_max = a_max

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.a_max * torch.tanh(self.net(obs))


class AttnPolicy(nn.Module):
    """Attention over the sensed drones and goals, shared by every drone.

    Tokens: each of the k nearest drones (dx, dy, dvx, dvy) and each of the k nearest goals (dx, dy, taken),
    embedded by a per-type 2-layer MLP. Query: own velocity, embedded the same way. One multi-head attention
    layer pools the tokens (order-free); empty slots (fewer drones/goals than k, zero-filled by `observe`)
    are masked out, not read as zeros. Head: [query, pooled] -> hidden -> 2, a = a_max * tanh per axis.
    """

    def __init__(self, k_nb: int = 12, k_goal: int = 12, dim: int = 64, heads: int = 4,
                 hidden=(64, 64), a_max: float = 2.0):
        super().__init__()
        emb = lambda d_in: nn.Sequential(nn.Linear(d_in, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.k_nb, self.k_goal, self.a_max = k_nb, k_goal, a_max
        self.q_emb, self.nb_emb, self.goal_emb = emb(2), emb(4), emb(3)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        layers, d = [], 2 * dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.SiLU()]
            d = h
        layers.append(nn.Linear(d, 2))
        self.head = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        lead = obs.shape[:-1]
        obs = obs.reshape(-1, obs.shape[-1])                                       # [D, obs]
        kn, kg = self.k_nb, self.k_goal
        vel = obs[:, :2]
        nb = obs[:, 2:2 + 4 * kn].unflatten(-1, (kn, 4))
        g = obs[:, 2 + 4 * kn:2 + 4 * kn + 2 * kg].unflatten(-1, (kg, 2))
        taken = obs[:, -kg:, None]
        goal_tok = torch.cat([g, taken], -1)                                       # [D, kg, 3]
        empty = torch.cat([(nb == 0).all(-1), (goal_tok == 0).all(-1)], 1)          # zero-filled slots
        keys = torch.cat([self.nb_emb(nb), self.goal_emb(goal_tok)], 1)            # [D, kn + kg, dim]
        q = self.q_emb(vel)[:, None]                                               # [D, 1, dim]
        pooled, _ = self.attn(q, keys, keys, key_padding_mask=empty, need_weights=False)
        out = self.head(torch.cat([q, pooled], -1).squeeze(1))
        return (self.a_max * torch.tanh(out)).reshape(*lead, 2)


def make_policy(pcfg, a_max: float) -> nn.Module:
    """The policy a config describes: arch "mlp" (default, also for old checkpoints) or "attention"."""
    if getattr(pcfg, "arch", "mlp") == "attention":
        return AttnPolicy(pcfg.k_neighbors, pcfg.k_goals, getattr(pcfg, "attn_dim", 64),
                          getattr(pcfg, "attn_heads", 4), pcfg.hidden, a_max)
    return Policy(pcfg.hidden, a_max, obs_dim(pcfg))


def controller(policy: Policy, goals: torch.Tensor, pcfg):
    """Plug the policy into sim.rollout: every drone observes locally and acts with the same weights."""
    def act(state, t):
        return policy(observe(state.pos, state.vel, goals, pcfg.k_neighbors, pcfg.k_goals, pcfg.taken_radius))
    return act
