"""Differentiable 2D point-mass simulator (Phase 1).

State tensors have shape [B, N, dim] (batch of scenes, drones, space).
Only PyTorch ops are used, so autograd can backpropagate a loss on the
trajectory through every step to the commands and the initial state.

Plain Newtonian physics, no drag and no actuator lag. Per step (dt):

    a       = u * min(1, a_max / |u|)     command, capped at length a_max
    v_{t+1} = v_t + dt * a
    p_{t+1} = p_t + dt * v_{t+1}          semi-implicit Euler (uses the new velocity)
"""

from typing import Callable, NamedTuple

import torch

_EPS = 1e-12   # keeps sqrt differentiable at zero


class State(NamedTuple):
    pos: torch.Tensor   # [B, N, dim]
    vel: torch.Tensor   # [B, N, dim]


class Trajectory(NamedTuple):
    pos: torch.Tensor   # [B, T+1, N, dim], includes the start
    vel: torch.Tensor   # [B, T+1, N, dim]
    acc: torch.Tensor   # [B, T, N, dim]   capped accelerations that were applied


Controller = Callable[[State, int], torch.Tensor]   # (state, t) -> command [B, N, dim]


def initial_state(pos: torch.Tensor, vel: torch.Tensor | None = None) -> State:
    """Start state: given positions, zero (or given) velocity."""
    return State(pos, torch.zeros_like(pos) if vel is None else vel)


def norm(x: torch.Tensor, dim: int = -1, keepdim: bool = True) -> torch.Tensor:
    """Euclidean norm with a finite gradient at x = 0."""
    return torch.sqrt((x * x).sum(dim=dim, keepdim=keepdim) + _EPS)


def cap_magnitude(u: torch.Tensor, a_max: float) -> torch.Tensor:
    """Scale each command down to length a_max if it is longer; shorter ones pass unchanged."""
    return u * torch.clamp(a_max / norm(u), max=1.0)


def step(state: State, u: torch.Tensor, sim) -> tuple[State, torch.Tensor]:
    """Advance one dt. Returns the new state and the applied (capped) acceleration."""
    acc = cap_magnitude(u, sim.a_max)
    vel = state.vel + sim.dt * acc
    pos = state.pos + sim.dt * vel
    return State(pos, vel), acc


def decay_gradient(x: torch.Tensor, factor: float) -> torch.Tensor:
    """Same value as x, but the gradient flowing back through it is multiplied by `factor`."""
    return factor * x + (1 - factor) * x.detach()


def rollout(state0: State, controller: Controller, sim, steps: int | None = None,
            grad_decay: float = 1.0, tbptt: int = 0) -> Trajectory:
    """Run `steps` (default sim.steps) steps, asking the controller for a command each step.

    grad_decay < 1: temporal gradient decay (Back to Newton's Laws). Before every step the
    gradient of s_{t+1} w.r.t. s_t is scaled by grad_decay (= exp(-alpha * dt)), so a loss
    k steps later reaches an earlier action with weight grad_decay^k. Forward values are unchanged.
    tbptt = K > 0: truncated backprop, the state is detached every K steps (no gradient flows
    further back than K steps). Forward values are unchanged.
    """
    steps = sim.steps if steps is None else steps
    state = state0
    pos, vel, acc = [state.pos], [state.vel], []
    for t in range(steps):
        if tbptt and t > 0 and t % tbptt == 0:
            state = State(state.pos.detach(), state.vel.detach())
        if grad_decay < 1.0 and t > 0:
            state = State(decay_gradient(state.pos, grad_decay), decay_gradient(state.vel, grad_decay))
        state, a = step(state, controller(state, t), sim)
        pos.append(state.pos)
        vel.append(state.vel)
        acc.append(a)
    stack = lambda xs: torch.stack(xs, dim=1)
    return Trajectory(stack(pos), stack(vel), stack(acc))


def open_loop(commands: torch.Tensor) -> Controller:
    """Controller that replays a fixed command sequence [B, T, N, dim] (ignores the state)."""
    return lambda state, t: commands[:, t]
