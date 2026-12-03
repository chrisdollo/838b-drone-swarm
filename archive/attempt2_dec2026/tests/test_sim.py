"""Phase 1 checks: gradients flow correctly through a rollout."""

import pytest
import torch

from swarm.config import load_config
from swarm.sim import initial_state, open_loop, rollout

SIM = load_config().sim


@pytest.fixture(autouse=True)
def float64():
    """Exact gradient checks need float64; restore the default afterwards for other test files."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def test_gradient_matches_closed_form():
    # d p_T / d u_t = dt^2 (T - t) and d v_T / d u_t = dt, for all 100 steps
    T, dt = SIM.steps, SIM.dt
    cmds = torch.zeros(1, T, 1, 2, requires_grad=True)
    traj = rollout(initial_state(torch.zeros(1, 1, 2)), open_loop(cmds), SIM)
    (g_pos,) = torch.autograd.grad(traj.pos[0, -1, 0, 0], cmds, retain_graph=True)
    (g_vel,) = torch.autograd.grad(traj.vel[0, -1, 0, 0], cmds)
    torch.testing.assert_close(g_pos[0, :, 0, 0], dt**2 * (T - torch.arange(T, dtype=torch.float64)))
    torch.testing.assert_close(g_vel[0, :, 0, 0], torch.full((T,), dt))
    assert torch.all(g_pos[0, :, 0, 1] == 0)   # x-target does not depend on y-commands


def test_gradcheck_with_cap():
    # autograd vs finite differences, some commands above the cap (short rollout to keep it fast)
    torch.manual_seed(0)
    pos0 = torch.randn(1, 3, 2, requires_grad=True)
    cmds = (torch.randn(1, 15, 3, 2) * 1.5).requires_grad_()
    assert (cmds.norm(dim=-1) > SIM.a_max).any()

    def loss(pos0, cmds):
        traj = rollout(initial_state(pos0), open_loop(cmds), SIM, steps=15)
        return (traj.pos[:, -1] ** 2).sum() + (traj.vel ** 2).sum()

    assert torch.autograd.gradcheck(loss, (pos0, cmds))


def test_gradient_reaches_first_step_of_full_rollout():
    cmds = torch.zeros(2, SIM.steps, 6, 2, requires_grad=True)
    traj = rollout(initial_state(torch.randn(2, 6, 2)), open_loop(cmds), SIM)
    (traj.pos[:, -1] ** 2).sum().backward()
    g = cmds.grad.norm(dim=-1)                 # [B, T, N]
    assert torch.isfinite(cmds.grad).all()
    assert (g[:, 0] > 0).all() and (g[:, -1] > 0).all()


def test_tbptt_cuts_gradient_but_not_values():
    from swarm.sim import State, rollout, open_loop
    from swarm.config import load_config
    sim = load_config().sim
    u = torch.randn(1, 10, 3, 2, requires_grad=True)
    s0 = State(torch.zeros(1, 3, 2), torch.zeros(1, 3, 2))
    full = rollout(s0, open_loop(u), sim, steps=10)
    cut = rollout(s0, open_loop(u), sim, steps=10, tbptt=4)
    torch.testing.assert_close(full.pos, cut.pos)
    (g,) = torch.autograd.grad(cut.pos[:, -1].sum(), u)
    assert g[:, :8].abs().sum() == 0 and g[:, 8:].abs().sum() > 0   # only steps after the last cut (t=8) get gradient
