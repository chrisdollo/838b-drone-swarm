"""Phase 2 checks: shapes, observations, policy, loss, metrics."""

import numpy as np
import pytest
import torch

from swarm.config import load_config
from swarm.dataset import build_test, make_batch
from swarm.losses import energy_distance, flight_loss
from swarm.metrics import scene_metrics
from swarm.observations import observe
from swarm.policy import Policy, controller
from swarm.shapes import Stroke, glyph_strokes, sample_goals, unit_shape
from swarm.sim import initial_state, rollout

CFG = load_config()


def scene(n, seed=0, family="circle"):
    return make_batch(family, n, 2, np.random.default_rng(seed), CFG)


# ---------------------------------------------------------------- shapes

def test_corners_get_points_first():
    sq = [Stroke(np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], float), True)]
    g = sample_goals(sq, 8, np.random.default_rng(0))
    for c in sq[0].pts:
        assert np.linalg.norm(g - c, axis=1).min() < 1e-9          # every corner is a goal
    assert len(g) == 8


def test_every_family_works_at_n6_to_24():
    rng = np.random.default_rng(0)
    for fam in CFG.data.train_families:
        for n in (6, 13, 24):
            g = sample_goals(unit_shape(fam, rng), n, rng, CFG.data.corner_angle_deg)
            assert g.shape == (n, 2)


def test_glyph_too_detailed_is_skipped():
    e = glyph_strokes("E")                                          # 4 strokes -> needs >= 8 points
    assert sample_goals(e, 6, np.random.default_rng(0), min_per_stroke=2) is None
    assert sample_goals(e, 24, np.random.default_rng(0), min_per_stroke=2).shape == (24, 2)


# ---------------------------------------------------------------- observations + policy

@pytest.mark.parametrize("n", range(6, 25))
def test_forward_pass_any_n(n):
    b = scene(n)
    obs = observe(b["start"], torch.zeros_like(b["start"]), b["goals"])
    assert obs.shape == (2, n, 44)
    a = Policy()(obs)
    assert a.shape == (2, n, 2) and torch.isfinite(a).all()


def test_zero_padding_at_n6():
    b = scene(6)
    obs = observe(b["start"], torch.randn_like(b["start"]), b["goals"])
    assert torch.all(obs[..., 2 + 5 * 4: 2 + 6 * 4] == 0)          # 6th neighbour slot empty


def test_output_capped():
    obs = torch.randn(4, 10, 44) * 100
    assert (Policy()(obs).abs() <= 2.0 + 1e-5).all()                # each axis within a_max


def test_permutation_equivariance():
    torch.manual_seed(0)
    b = scene(12)
    pol = Policy()
    pos, vel, goals = b["start"], torch.randn_like(b["start"]), b["goals"]
    perm = torch.randperm(12)
    a = pol(observe(pos, vel, goals))
    a_perm = pol(observe(pos[:, perm], vel[:, perm], goals))
    torch.testing.assert_close(a[:, perm], a_perm)


def test_decentralized_far_drone_does_not_matter():
    torch.manual_seed(0)
    pos = torch.rand(1, 12, 2)                                       # all drones in a 1 m box
    pos[0, -1] = torch.tensor([10.0, 10.0])                          # drone 11 far away
    goals = torch.rand(1, 12, 2)
    pol = Policy()
    a = pol(observe(pos, torch.zeros_like(pos), goals))
    pos2 = pos.clone()
    pos2[0, -1] = torch.tensor([-12.0, 9.0])                         # move it, still far from everyone
    a2 = pol(observe(pos2, torch.zeros_like(pos2), goals))
    torch.testing.assert_close(a[0, :-1], a2[0, :-1])


def test_taken_flag():
    pos = torch.tensor([[[0.0, 0.0], [1.0, 0.05]]])
    goals = torch.tensor([[[1.0, 0.0], [5.0, 5.0]]])
    obs = observe(pos, torch.zeros_like(pos), goals, k_nb=6, k_goal=6)
    taken = obs[..., -6:]
    assert taken[0, 0, 0] == 1                                       # drone 0: its nearest goal has drone 1 on it
    assert taken[0, 1, 0] == 0                                       # drone 1 is on it itself: not "another"


# ---------------------------------------------------------------- loss + gradients

def test_energy_distance_zero_when_on_goals():
    g = torch.rand(3, 10, 2)
    assert energy_distance(g, g).abs().max() < 1e-3
    assert (energy_distance(g + 0.5, g) > 0.1).all()


def test_gradients_reach_every_weight():
    torch.manual_seed(0)
    b = scene(12)
    pol = Policy()
    tr = rollout(initial_state(b["start"]), controller(pol, b["goals"], CFG.policy), CFG.sim, grad_decay=0.9)
    loss, _ = flight_loss(tr, b["goals"], CFG.loss, CFG.sim.dt)
    loss.backward()
    for p in pol.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_grad_decay_keeps_forward_values():
    b = scene(8)
    pol = Policy()
    a = rollout(initial_state(b["start"]), controller(pol, b["goals"], CFG.policy), CFG.sim).pos
    c = rollout(initial_state(b["start"]), controller(pol, b["goals"], CFG.policy), CFG.sim, grad_decay=0.5).pos
    torch.testing.assert_close(a, c)


# ---------------------------------------------------------------- metrics

def test_metrics_perfect_and_doubled():
    goals = np.array([[0, 0], [1, 0], [2, 0]], float)
    still = np.repeat(goals[None], 5, 0)
    m = scene_metrics(still, goals, 0.05, CFG.metrics, 0.15)
    assert m["coverage"] == 1 and m["time_to_form"] == 0 and m["collisions"] == 0
    doubled = np.repeat(np.array([[0, 0], [0.01, 0], [2, 0]], float)[None], 5, 0)
    m = scene_metrics(doubled, goals, 0.05, CFG.metrics, 0.15)
    assert m["coverage"] == pytest.approx(2 / 3)                     # two drones on one goal count once
    assert m["collisions"] == 4                                      # one pair, 4 steps after the start
    assert np.isnan(m["time_to_form"])


def test_test_set_has_glyphs_at_every_n_and_no_stacked_goals():
    cfg = load_config(**{"data.test_ns": [6, 12, 18, 24]})         # the full test set, whatever N training focuses on
    sets = build_test(cfg)
    assert set(sets) == set(cfg.data.test_ns)
    assert len(sets[24]["family"]) > 30 and len(sets[6]["family"]) < len(sets[24]["family"])
    for n, s in sets.items():
        g = s["goals"]
        d = torch.cdist(g, g) + torch.eye(n) * 1e3
        assert d.min() >= CFG.loss.d_min - 1e-5                      # no two goals closer than d_min


def test_assigned_loss_zero_at_own_goals_and_assignment_fixed():
    from swarm.losses import start_assignment, assigned_distance
    goals = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
    start = torch.tensor([[[0.1, 1.1], [0.1, 0.1], [1.1, 0.1]]])
    sigma = start_assignment(start, goals)
    assert sigma.tolist() == [[2, 0, 1]]                                   # each drone to its nearest-in-total goal
    at_goal = goals[:, sigma[0]][:, None]                                  # [1, 1, 3, 2]
    assert assigned_distance(at_goal, goals, sigma).abs().max() < 1e-12
    swapped = goals[:, [0, 1, 2]][:, None]                                 # same set, wrong owners
    assert assigned_distance(swapped, goals, sigma).min() > 0.5            # unlike energy distance, the set alone is not enough


def test_hungarian_pd_reaches_goals_and_boids_runs():
    from swarm.baselines import boids, evaluate_controller, hungarian_pd
    sets = {6: scene(6)}
    m = evaluate_controller(lambda g: hungarian_pd(g, 5.9, 3.5), sets, CFG)[6]
    assert m["coverage"] == 1.0 and m["collisions"] == 0
    mb = evaluate_controller(lambda g: boids(g, CFG.policy), sets, CFG)[6]
    assert np.isfinite(mb["final_error"])


def test_unseen_families_draw_and_star_needs_10_drones():
    from swarm.dataset import sample_shape_goals
    rng = np.random.default_rng(0)
    for fam in ("star", "heart", "spiral", "polyline"):
        g = sample_shape_goals(fam, 12, rng, CFG.data, CFG.loss.d_min)
        assert g.shape == (12, 2)
    with pytest.raises(RuntimeError):
        sample_shape_goals("star", 6, rng, CFG.data, CFG.loss.d_min)


# ---------------------------------------------------------------- attention policy

def test_attention_policy_any_n_masks_empty_slots_and_is_equivariant():
    from swarm.policy import AttnPolicy
    torch.manual_seed(0)
    pol = AttnPolicy(k_nb=12, k_goal=12)
    for n in (6, 13, 24):
        b = scene(n)
        a = pol(observe(b["start"], torch.randn_like(b["start"]), b["goals"], 12, 12))
        assert a.shape == (2, n, 2) and (a.abs() <= 2.0 + 1e-5).all()
    # at N = 6 most slots are empty: more empty slots (k = 20, same weights) must not change the action
    b = scene(6)
    vel = torch.randn_like(b["start"])
    a12 = pol(observe(b["start"], vel, b["goals"], 12, 12))
    pol.k_nb = pol.k_goal = 20
    a20 = pol(observe(b["start"], vel, b["goals"], 20, 20))
    torch.testing.assert_close(a12, a20)
    pol.k_nb = pol.k_goal = 12
    perm = torch.randperm(6)
    a_perm = pol(observe(b["start"][:, perm], vel[:, perm], b["goals"], 12, 12))
    torch.testing.assert_close(a12[:, perm], a_perm)


def test_attention_gradients_reach_every_weight():
    from types import SimpleNamespace
    from swarm.policy import make_policy
    torch.manual_seed(0)
    pcfg = SimpleNamespace(**{**vars(CFG.policy), "arch": "attention", "k_neighbors": 12, "k_goals": 12})
    pol = make_policy(pcfg, 2.0)
    b = scene(9)
    tr = rollout(initial_state(b["start"]), controller(pol, b["goals"], pcfg), CFG.sim, grad_decay=0.9)
    flight_loss(tr, b["goals"], CFG.loss, CFG.sim.dt)[0].backward()
    for name, p in pol.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
