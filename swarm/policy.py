"""Shared decentralized policy (Phase 2): one MLP, copied onto every drone."""

import torch
from torch import nn

from swarm.observations import obs_size, observe

OBS_DIM = 44


def obs_dim(pcfg) -> int:
    """Observation size for a policy config: own velocity 2 + 4 per neighbour + (2 + taken flag) per goal,
    plus a visible flag per neighbour and per goal when a sensing radius is set."""
    return obs_size(pcfg.k_neighbors, pcfg.k_goals, getattr(pcfg, "sense_radius", 0.0), getattr(pcfg, "dim", 2))


def policy_observe(pos, vel, goals, pcfg):
    """observe() with the settings of a policy config (older checkpoints have no sense_radius)."""
    return observe(pos, vel, goals, pcfg.k_neighbors, pcfg.k_goals, pcfg.taken_radius,
                   getattr(pcfg, "sense_radius", 0.0))


class Policy(nn.Module):
    """obs -> [64, 64] -> dim (2, or 3 in Phase 7), SiLU; each output axis squashed to (-a_max, a_max): a = a_max * tanh(r)."""

    def __init__(self, hidden=(64, 64), a_max: float = 2.0, obs_dim: int = OBS_DIM, dim: int = 2):
        super().__init__()
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.SiLU()]
            d = h
        layers.append(nn.Linear(d, dim))
        self.net = nn.Sequential(*layers)
        self.a_max = a_max

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.a_max * torch.tanh(self.net(obs))


def make_policy(pcfg, a_max: float) -> Policy:
    """The MLP a policy config describes (its input size follows from k_neighbors and k_goals)."""
    return Policy(pcfg.hidden, a_max, obs_dim(pcfg), getattr(pcfg, "dim", 2))


def load_policy(run_dir, cfg, ckpt: str = "best.pt") -> Policy:
    """A checkpoint in run_dir (a seed folder, e.g. runs/phase2/seed0), best.pt by default. The policy carries
    the observation config it was trained with as `.pcfg` (saved in the checkpoint)."""
    from pathlib import Path
    from types import SimpleNamespace
    ck = torch.load(Path(run_dir) / ckpt, map_location="cpu", weights_only=False)
    pcfg = SimpleNamespace(**ck["policy"]) if "policy" in ck else cfg.policy
    p = make_policy(pcfg, cfg.sim.a_max)
    p.load_state_dict(ck["state_dict"]); p.eval()
    p.pcfg = pcfg
    return p


def controller(policy: Policy, goals: torch.Tensor, pcfg):
    """Plug the policy into sim.rollout: every drone observes locally and acts with the same weights."""
    def act(state, t):
        return policy(policy_observe(state.pos, state.vel, goals, pcfg))
    return act
