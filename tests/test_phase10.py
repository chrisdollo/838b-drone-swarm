"""Phase 10 checks: the knock-out rollout reproduces the Phase 7 policy exactly when nobody is knocked out."""

import numpy as np
import torch

from swarm.config import load_config
from swarm.observations import observe
from swarm.phase9 import NO_DROP, observe9
from swarm.phase10 import rollout10
from swarm.policy import Policy, controller
from swarm.sim import initial_state, rollout


def test_observe9_world_frame_equals_phase7_observation():
    torch.manual_seed(0)
    B, N = 3, 16
    pos, vel, goals = torch.randn(B, N, 3), torch.randn(B, N, 3), torch.randn(B, N, 3)
    ones = torch.ones(B, N, dtype=torch.bool)
    a = observe(pos, vel, goals, 15, 16, 0.2)
    b = observe9(pos, vel, torch.zeros(B, N), goals, ones, ones, 15, 16, False, 0.2)
    assert torch.allclose(a, b, atol=1e-6)


def test_rollout10_without_knockout_equals_phase7_rollout():
    cfg = load_config(**{"sim.dim": 3, "policy.dim": 3, "sim.steps": 30})
    torch.manual_seed(1)
    pol = Policy(obs_dim=157, dim=3)
    B, N = 2, 16
    start, goals = torch.randn(B, N, 3), torch.randn(B, N, 3)
    ones = torch.ones(B, N, dtype=torch.bool)
    sc = dict(start=start, goals=goals, goals_after=goals, goal_valid_after=ones, alive_after=ones,
              t_drop=torch.full((B,), NO_DROP))
    with torch.no_grad():
        ref = rollout(initial_state(start), controller(pol, goals, cfg.policy.__class__(**{**vars(cfg.policy),
                      "k_neighbors": 15, "k_goals": 16})), cfg.sim)
        fl = rollout10(pol, sc, cfg.sim, 15, 16, False)
    assert torch.allclose(ref.pos, fl.pos, atol=1e-5)


def test_knockout_freezes_and_switches_goals():
    cfg = load_config(**{"sim.dim": 3, "policy.dim": 3, "sim.steps": 30})
    torch.manual_seed(2)
    pol = Policy(obs_dim=157, dim=3)
    B, N = 1, 16
    start, goals = torch.randn(B, N, 3), torch.randn(B, N, 3)
    alive = torch.ones(B, N, dtype=torch.bool); alive[0, :3] = False
    valid = torch.ones(B, N, dtype=torch.bool); valid[0, 13:] = False
    sc = dict(start=start, goals=goals, goals_after=goals * 0.5, goal_valid_after=valid, alive_after=alive,
              t_drop=torch.tensor([10]))
    with torch.no_grad():
        fl = rollout10(pol, sc, cfg.sim, 15, 16, False)
    assert torch.equal(fl.pos[0, 12:, :3], fl.pos[0, 11:-1, :3])
    assert fl.alive[0, -1].sum() == 13 and not fl.dropped[0, 10] and fl.dropped[0, 11]


def test_flag_expansion_preserves_policy():
    from swarm.train10 import expand_first_layer, obs_dim
    torch.manual_seed(3)
    old = Policy(obs_dim=157, dim=3)
    new = Policy(obs_dim=obs_dim(15, 16, 1), dim=3)
    new.load_state_dict(expand_first_layer(old.state_dict(), 15, 16))
    B, N = 2, 16
    pos, vel, goals = torch.randn(B, N, 3), torch.randn(B, N, 3), torch.randn(B, N, 3)
    alive = torch.ones(B, N, dtype=torch.bool); alive[:, :3] = False
    valid = torch.ones(B, N, dtype=torch.bool); valid[:, 13:] = False
    yaw = torch.zeros(B, N)
    a = old(observe9(pos, vel, yaw, goals, valid, alive, 15, 16, False))
    b = new(observe9(pos, vel, yaw, goals, valid, alive, 15, 16, True))
    assert torch.allclose(a, b, atol=1e-6)


def test_contact_live_equals_phase4_term_when_all_alive():
    from swarm.losses import closest_approach_penalty
    from swarm.phase9 import Flight
    from swarm.train10 import contact_live
    torch.manual_seed(4)
    pos = torch.randn(2, 11, 6, 3) * 0.3
    alive = torch.ones(2, 11, 6, dtype=torch.bool)
    fl = Flight(pos, pos, pos[:, 1:], alive, torch.zeros(2, 11, dtype=torch.bool), torch.zeros(2, 11, 6))
    assert torch.allclose(contact_live(fl, 0.12), closest_approach_penalty(pos[:, 1:], 0.12), atol=1e-5)
