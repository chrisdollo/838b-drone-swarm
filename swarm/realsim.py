"""A less ideal point-mass simulator for testing trained policies (Phase 8, decided 2026-12-12). Evaluation only.

Training used plain Newtonian point masses: the commanded acceleration (|a| <= a_max) is applied at once, with no
gravity and no drag. Here three effects can be switched on, with values from Back to Newton's Laws (Zhang et al.,
Methods II-B and Appendix S1) and, where the paper gives none, from the Crazyflie as calibrated in Crazyflow
(dynamics/so_rpy_rotor_drag/params.toml, cf2x_L250):

  lag      the desired thrust acceleration goes through a fixed delay (1/15 s) and then an exponential moving
           average with rate lambda = 12 /s, as calibrated in the paper (impulse response
           lambda * exp(-lambda (t - tau)) for t >= tau)
  drag     a_drag = -theta1 |v| v - theta2 v (the paper's form). theta2 = 0.46 /s is the Crazyflie's linear drag
           (0.01495 N/(m/s) / 0.0328 kg); the paper gives no values, so theta1 is swept
  gravity  g = 9.81 m/s^2 along -z. The drone's controller asks for thrust acceleration f = a_cmd + g z (gravity
           compensated, drag not, as in the paper), and the thrust is capped at thrust_weight * g
           (Crazyflie: 4 x 0.12 N / (0.0328 kg x 9.81) = 1.49)

The world is always 3D. A 2D policy flies in the plane z = 0 (it sees and commands x, y only, and asks for no
vertical acceleration), so it only leaves the plane when the thrust cap bites. Physics steps at `sub` (1/60 s);
the policy acts every dt (0.05 s) and its command is held in between.
"""

import math
from collections import deque
from dataclasses import dataclass

import torch

from swarm.policy import policy_observe


@dataclass
class Effects:
    lag: bool = False
    delay: float = 1 / 15          # s (paper)
    lam: float = 12.0              # 1/s (paper)
    theta1: float = 0.0            # 1/m, quadratic drag
    theta2: float = 0.0            # 1/s, linear drag
    gravity: bool = False
    g: float = 9.81
    thrust_weight: float = 1.49    # Crazyflie
    sub: float = 1 / 60            # physics step (s)


@torch.no_grad()
def fly(policy, start: torch.Tensor, goals: torch.Tensor, fx: Effects, a_max: float = 2.0, dt: float = 0.05,
        steps: int = 200) -> dict:
    """start [B, N, D], goals [B, M, D], D = 2 or 3 (the policy's). Returns positions [B, steps+1, N, D] sampled
    every dt (the policy's axes), commands [B, steps, N, D] and the largest |z| reached (2D policies)."""
    B, N, D = start.shape
    pos = start.new_zeros(B, N, 3)
    pos[..., :D] = start
    vel = torch.zeros_like(pos)
    gz = start.new_tensor([0.0, 0.0, fx.g if fx.gravity else 0.0])
    n_sub = round(dt / fx.sub)
    n_delay = round(fx.delay / fx.sub) if fx.lag else 0
    alpha = 1 - math.exp(-fx.lam * fx.sub) if fx.lag else 1.0
    hover = gz.expand(B, N, 3).clone()
    queue = deque(hover.clone() for _ in range(n_delay))
    f_hat = hover.clone()                      # filtered thrust acceleration, starts at hover
    traj, cmds, z_max = [pos[..., :D].clone()], [], 0.0
    for _ in range(steps):
        u = policy(policy_observe(pos[..., :D], vel[..., :D], goals, policy.pcfg))
        u = u * (a_max / u.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1.0)   # as sim.step
        cmds.append(u)
        f_des = gz.expand(B, N, 3).clone()
        f_des[..., :D] += u
        for _ in range(n_sub):
            if n_delay:
                queue.append(f_des)
                f_d = queue.popleft()
            else:
                f_d = f_des
            f_hat = f_hat + alpha * (f_d - f_hat)
            f = f_hat
            if fx.gravity:
                f = f * (fx.thrust_weight * fx.g / f.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1.0)
            speed = vel.norm(dim=-1, keepdim=True)
            acc = f - gz - fx.theta1 * speed * vel - fx.theta2 * vel
            vel = vel + fx.sub * acc
            pos = pos + fx.sub * vel
        traj.append(pos[..., :D].clone())
        if D == 2:
            z_max = max(z_max, float(pos[..., 2].abs().max()))
    return dict(pos=torch.stack(traj, 1), cmd=torch.stack(cmds, 1), z_max=z_max)
