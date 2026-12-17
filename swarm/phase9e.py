"""Phase 9 runs E1 and E2 (docs/phase9.md, decided 2026-12-16).

    BDepthPolicy   E1: B's MLP (world frame) whose first hidden layer also receives Back to Newton's CNN on the depth
                   image, through a projection that starts at zero: E1 starts as an exact copy of B.
    init_from_b    B_scratch weights -> BDepthPolicy (present flags and heading inputs get zero weights)
    make_e2        E2: Back to Newton's CNN + GRU (swarm.phase9.DepthPolicy), heading frame, all 15 + 16 with flags
    rollout9e      closed-loop flight of either policy with the depth camera, obstacles and knock-outs;
                   compiled=True runs the renderer and the control step through torch.compile (same computation,
                   about 7x faster on a GPU; benchmark in docs/phase9.md)

E1 inputs per drone: observe9 in the world frame (yaw 0) with present flags (all 15 others + all 16 goals, 188
numbers, the Phase 10 C layout), then cos and sin of the camera heading (2), and the 12 x 16 depth image; output a
world-frame acceleration. E2 inputs: observe9 in the heading frame with flags (188) and the image; output in the
heading frame. The camera heading follows the horizontal velocity (swarm.phase9.update_yaw) in both.
"""

import math

import torch
from torch import nn

from swarm.phase9 import (DepthPolicy, Flight, camera_dirs, initial_yaw, observe9, obs_size9, render_depth,
                          rotate_to_world)
from swarm.policy import Policy
from swarm.sim import State, decay_gradient, step

K_NB, K_GOAL = 15, 16
OBS_E1 = 3 + 7 * K_NB + 5 * K_GOAL + 2          # 190


class BDepthPolicy(nn.Module):
    def __init__(self, a_max: float, hidden=(64, 64), obs_dim: int = OBS_E1, img_hw=(12, 16)):
        super().__init__()
        self.mlp = Policy(tuple(hidden), a_max, obs_dim, 3)
        act = nn.LeakyReLU(0.05)
        self.cnn = nn.Sequential(nn.Conv2d(1, 32, 2, 2, bias=False), act, nn.Conv2d(32, 64, 3, bias=False), act,
                                 nn.Conv2d(64, 128, 3, bias=False), act, nn.Flatten())
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, 1, *img_hw)).shape[-1]
        self.img_fc = nn.Linear(n_flat, hidden[0], bias=False)
        nn.init.zeros_(self.img_fc.weight)
        self.a_max = a_max

    def forward(self, img: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """img [M, 1, 12, 16], obs [M, 190] -> world acceleration [M, 3]."""
        net = self.mlp.net
        x = net[0](obs) + self.img_fc(self.cnn(img))
        for layer in net[1:]:
            x = layer(x)
        return self.a_max * torch.tanh(x)


def init_from_b(policy: BDepthPolicy, b_state: dict) -> BDepthPolicy:
    """Copy B_scratch's MLP: flag columns (as in Phase 10 C) and the 2 heading columns get zero weights."""
    from swarm.train10 import expand_first_layer
    sd = expand_first_layer(b_state, K_NB, K_GOAL)
    w = sd["net.0.weight"]
    sd["net.0.weight"] = torch.cat([w, w.new_zeros(w.shape[0], 2)], 1)
    policy.mlp.load_state_dict(sd)
    return policy


def make_e2(p9, a_max: float) -> DepthPolicy:
    return DepthPolicy(obs_size9(K_NB, K_GOAL, True), a_max, p9.hidden, True, (p9.img_h // p9.pool, p9.img_w // p9.pool))


# ---------------------------------------------------------------- one control step (after rendering)

def _advance(pos, vel, yaw, u, alive, sim, p9):
    """Dynamics for live drones (knocked-out ones freeze), then the heading update (no gradient), as rollout9."""
    new, a = step(State(pos, vel), u, sim)
    m = alive[..., None]
    pos = torch.where(m, new.pos, pos)
    vel = torch.where(m, new.vel, torch.zeros_like(vel))
    v = vel.detach()
    err = torch.remainder(torch.atan2(v[..., 1], v[..., 0]) - yaw + math.pi, 2 * math.pi) - math.pi
    turn = (1 - math.exp(-p9.yaw_rate * sim.dt)) * err
    yaw = yaw + torch.where(v[..., :2].norm(dim=-1) > p9.yaw_min_speed, turn, torch.zeros_like(err))
    return pos, vel, yaw, a * m


def ctrl_e1(pol, pos, vel, yaw, h, goals, gvalid, alive, img, dec: float, sim, p9, taken_radius: float):
    pos, vel = decay_gradient(pos, dec), decay_gradient(vel, dec)
    B, N, _ = pos.shape
    obs = observe9(pos, vel, torch.zeros_like(yaw), goals, gvalid, alive, K_NB, K_GOAL, True, taken_radius)
    obs = torch.cat([obs, torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]], -1)
    u = pol(img, obs.flatten(0, 1)).reshape(B, N, 3)
    return (*_advance(pos, vel, yaw, u, alive, sim, p9), h)


def ctrl_e2(pol, pos, vel, yaw, h, goals, gvalid, alive, img, dec: float, sim, p9, taken_radius: float):
    pos, vel = decay_gradient(pos, dec), decay_gradient(vel, dec)
    B, N, _ = pos.shape
    obs = observe9(pos, vel, yaw, goals, gvalid, alive, K_NB, K_GOAL, True, taken_radius)
    a_h, h = pol(img, obs.flatten(0, 1), h)
    u = rotate_to_world(a_h.reshape(B, N, 3), torch.cos(yaw), torch.sin(yaw))
    return (*_advance(pos, vel, yaw, u, alive, sim, p9), h)


_COMPILED = {}


def _fns(policy, compiled: bool):
    ctrl = ctrl_e2 if isinstance(policy, DepthPolicy) else ctrl_e1
    if not compiled:
        return render_depth, ctrl
    if ctrl not in _COMPILED:
        import torch._dynamo
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        _COMPILED[ctrl] = (torch.compile(render_depth, dynamic=False), torch.compile(ctrl, dynamic=False))
    return _COMPILED[ctrl]


def rollout9e(policy, sc: dict, sim, p9, grad_decay: float = 1.0, noise: bool = True, steps: int | None = None,
              taken_radius: float = 0.2, compiled: bool = False) -> Flight:
    """At step t_drop the knocked-out drones freeze (no longer seen, drawn or scored) and the goals switch to
    goals_after. Gradient decay on position and velocity before every step but the first, as in rollout9."""
    steps = sim.steps if steps is None else steps
    render, ctrl = _fns(policy, compiled)
    pos, vel = sc["start"], torch.zeros_like(sc["start"])
    B, N, _ = pos.shape
    dev = pos.device
    yaw = initial_yaw(pos, sc["goals"])
    h = torch.zeros(B * N, policy.hidden, device=dev) if isinstance(policy, DepthPolicy) else None
    dirs = camera_dirs(p9, dev)
    all_alive = torch.ones(B, N, dtype=torch.bool, device=dev)
    P, V, A, AL, DR, Y = [pos], [vel], [], [all_alive], [torch.zeros(B, dtype=torch.bool, device=dev)], [yaw]
    for t in range(steps):
        dropped = t >= sc["t_drop"]
        alive = torch.where(dropped[:, None], sc["alive_after"], all_alive)
        goals = torch.where(dropped[:, None, None], sc["goals_after"], sc["goals"])
        gvalid = torch.where(dropped[:, None], sc["goal_valid_after"], all_alive)
        with torch.no_grad():
            img = render(pos, yaw, alive, sc["obst"], sc["obst_mask"], dirs, p9, noise).flatten(0, 1)
        dec = grad_decay if t > 0 else 1.0
        pos, vel, yaw, a, h = ctrl(policy, pos, vel, yaw, h, goals, gvalid, alive, img, dec, sim, p9, taken_radius)
        P.append(pos); V.append(vel); A.append(a); AL.append(alive); DR.append(dropped); Y.append(yaw)
    st = lambda xs: torch.stack(xs, 1)
    return Flight(st(P), st(V), st(A), st(AL), st(DR), st(Y))
