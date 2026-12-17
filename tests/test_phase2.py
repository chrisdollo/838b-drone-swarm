"""Phase 2 checks: shapes, observations, policy, loss, metrics."""

import numpy as np
import pytest
import torch

from swarm.config import load_config
from swarm.dataset import build_test, make_batch
from swarm.losses import energy_distance, flight_loss
from swarm.metrics import scene_metrics
from swarm.observations import observe
from swarm.policy import Policy, controller, make_policy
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
    for fam in CFG.data.shape_train + CFG.data.shape_test:
        for n in (10, 16, 24):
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
    pol = make_policy(CFG.policy, CFG.sim.a_max)
    tr = rollout(initial_state(b["start"]), controller(pol, b["goals"], CFG.policy), CFG.sim, grad_decay=0.9)
    loss, _ = flight_loss(tr, b["goals"], CFG.loss, CFG.sim.dt)
    loss.backward()
    for p in pol.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_grad_decay_keeps_forward_values():
    b = scene(8)
    pol = make_policy(CFG.policy, CFG.sim.a_max)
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


def test_char_split_is_seeded_disjoint_and_about_a_quarter():
    from swarm.dataset import char_split
    train, test = char_split(CFG, 16)
    assert (train, test) == char_split(CFG, 16)                             # same split every time
    assert not set(train) & set(test)
    assert {"B", "R", "9"}.isdisjoint(train + test)                          # too detailed for 16 drones
    letters, digits = [c for c in test if c.isalpha()], [c for c in test if c.isdigit()]
    assert len(letters) == round(0.25 * sum(c.isalpha() for c in train + test))
    assert len(digits) == round(0.25 * sum(c.isdigit() for c in train + test))


def test_train_batches_cover_shapes_and_training_chars_only():
    from swarm.dataset import char_split, train_batch
    rng = np.random.default_rng(0)
    cfg = load_config(**{"train.batch": 4})
    labels = [l for _ in range(30) for l in train_batch(rng, cfg)["family"]]
    chars = {l for l in labels if len(l) == 1}
    assert chars and set(labels) - chars                                     # both kinds appear
    assert chars <= set(char_split(cfg, 16)[0])
    assert not set(labels) & set(cfg.data.shape_test)


def test_test_set_is_held_out_and_has_no_stacked_goals():
    from swarm.dataset import char_split
    cfg = load_config(**{"data.test_per_shape": 2})
    s = build_test(cfg)[16]
    test_chars = char_split(cfg, 16)[1]
    assert set(s["family"]) == set(test_chars) | set(cfg.data.shape_test)
    assert len(s["family"]) == 5 * len(test_chars) + 2 * len(cfg.data.shape_test)
    g = s["goals"]
    d = torch.cdist(g, g) + torch.eye(16) * 1e3
    assert d.min() >= CFG.loss.d_min - 1e-5                                  # no two goals closer than d_min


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


# ---------------------------------------------------------------- sensing radius, barrier, ramp (2026-12-05)

def test_sense_radius_hides_far_drones_and_goals():
    from swarm.observations import obs_size
    pos = torch.tensor([[[0.0, 0.0], [0.5, 0.0], [3.0, 0.0]]])        # drone 2 is 3 m away
    goals = torch.tensor([[[0.6, 0.0], [0.0, 0.8], [3.0, 3.0]]])     # goal 2 is out of range of drone 0
    obs = observe(pos, torch.zeros_like(pos), goals, k_nb=2, k_goal=3, sense_radius=1.0)
    assert obs.shape == (1, 3, obs_size(2, 3, 1.0)) == (1, 3, 2 + 5 * 2 + 4 * 3)
    nb = obs[0, 0, 2:12].reshape(2, 5)
    assert nb[0, 4] == 1 and nb[1, 4] == 0 and nb[1].abs().sum() == 0  # drone 1 visible, drone 2 hidden
    g, taken, vis = obs[0, 0, 12:18].reshape(3, 2), obs[0, 0, 18:21], obs[0, 0, 21:24]
    assert vis.tolist() == [1, 1, 0] and g[2].abs().sum() == 0
    assert taken[0] == 1                                             # drone 1 (visible) sits on goal 0
    # drone 2 sits near nothing it can see; a far drone on a goal must not set "taken" for drone 0
    pos2 = torch.tensor([[[0.0, 0.0], [3.0, 0.0], [0.6, 0.05]]])
    far = observe(pos2[:, :2], torch.zeros(1, 2, 2), torch.tensor([[[3.0, 0.1]]]), k_nb=1, k_goal=1, sense_radius=1.0)
    assert far[0, 0, -2:].tolist() == [0, 0]                         # goal out of range: not taken, not visible


def test_sense_radius_off_matches_old_layout():
    b = scene(16)
    vel = torch.randn_like(b["start"])
    torch.testing.assert_close(observe(b["start"], vel, b["goals"], 8, 16, 0.2),
                               observe(b["start"], vel, b["goals"], 8, 16, 0.2, sense_radius=0.0))


def test_sense_radius_far_drone_does_not_matter():
    torch.manual_seed(0)
    pos = torch.rand(1, 6, 2)
    pos[0, -1] = torch.tensor([1.5, 1.5])                            # > 1 m from every other drone
    goals = torch.rand(1, 6, 2)
    pos2 = pos.clone(); pos2[0, -1] = torch.tensor([1.6, 1.4])
    o1 = observe(pos, torch.zeros_like(pos), goals, 5, 6, 0.2, sense_radius=0.4)
    o2 = observe(pos2, torch.zeros_like(pos2), goals, 5, 6, 0.2, sense_radius=0.4)
    near = ((pos[0, :-1] - pos[0, -1]).norm(dim=-1) > 1.0) & ((pos2[0, :-1] - pos2[0, -1]).norm(dim=-1) > 1.0)
    torch.testing.assert_close(o1[0, :-1][near], o2[0, :-1][near])


def test_inverse_barrier():
    from swarm.losses import collision_penalty
    def pen(d, kind):
        pos = torch.tensor([[[[0.0, 0.0], [d, 0.0]]]])
        return collision_penalty(pos, 0.15, kind).item()
    assert pen(0.2, "inverse") == 0 and pen(0.2, "squared") == 0
    assert pen(0.05, "inverse") / pen(0.10, "inverse") > 10          # steep: grows much faster than squared
    assert pen(0.05, "squared") / pen(0.10, "squared") < 5
    assert np.isfinite(pen(0.0, "inverse"))


def test_collision_ramp():
    from swarm.train import collision_weight
    cfg = load_config(**{"train.collision_ramp": 0.5, "train.iters": 100, "loss.w_collision": 100.0})
    assert [collision_weight(cfg, i) for i in (0, 25, 50, 99)] == [0.0, 50.0, 100.0, 100.0]
    assert collision_weight(load_config(), 0) == load_config().loss.w_collision


# ---------------------------------------------------------------- Phase 3: PPO baseline (2026-12-06)

def test_ppo_rewards_sum_to_minus_T_times_flight_loss():
    from types import SimpleNamespace
    from swarm.losses import flight_loss
    from swarm.ppo import step_rewards
    from swarm.sim import initial_state, rollout
    torch.manual_seed(0)
    sc = scene(6)
    tr = rollout(initial_state(sc["start"]), lambda s, t: torch.randn_like(s.pos), CFG.sim, steps=20)
    loss, _ = flight_loss(tr, sc["goals"], CFG.loss, CFG.sim.dt)
    cfg = SimpleNamespace(loss=CFG.loss, sim=CFG.sim)
    r = step_rewards(tr.pos, tr.vel, tr.acc, sc["goals"], cfg)
    assert r.shape == (sc["start"].shape[0], 20)
    assert torch.allclose(r.sum(1).mean(), -20 * loss, rtol=1e-4)


def test_ppo_trains_two_iterations_and_resumes(tmp_path):
    from swarm.config import load_config
    from swarm.policy import load_policy
    from swarm.ppo import train as ppo_train
    over = {"ppo.device": "cpu", "ppo.max_flights": 64, "ppo.val_every": 1, "ppo.ckpt_every": 1,
            "train.batch": 4, "ppo.scenes_per_iter": 4, "sim.steps": 10, "data.val_per_n": 4}
    cfg = load_config(**over)
    import swarm.ppo as ppo
    small = {16: {k: (v[:4] if hasattr(v, "__len__") else v) for k, v in
                  __import__("swarm.dataset", fromlist=["load_or_build"]).load_or_build("val", load_config())[16].items()}}
    ppo.load_or_build = lambda name, c: small
    cfg.ppo.max_flights = 8                                          # 2 iterations
    log = ppo_train(cfg, 0, tmp_path)
    assert len(log["train"]) == 2 and (tmp_path / "best.pt").exists() and (tmp_path / "last.pt").exists()
    cfg.ppo.max_flights = 12                                         # one more, from last.pt
    log = ppo_train(cfg, 0, tmp_path, resume=True)
    assert len(log["train"]) == 3
    assert load_policy(tmp_path, load_config()) is not None          # best.pt is a plain Policy


# ---------------------------------------------------------------- Phase 4: closest-approach fine-tuning (2026-12-11)

def test_closest_approach_penalty_counts_each_pair_once_at_its_closest():
    from swarm.losses import closest_approach_penalty
    far = torch.tensor([[2.0, 0.0]]).expand(5, 1, 2)
    gap = torch.tensor([0.3, 0.2, 0.05, 0.2, 0.3])                  # pair (0, 1) closest at 0.05 m, once
    pair = torch.stack([torch.zeros(5, 2), torch.stack([gap, torch.zeros(5)], -1)], 1)
    pos = torch.cat([pair, far], 1)[None]                             # [1, T=5, N=3, 2]
    pen = closest_approach_penalty(pos, 0.12)
    assert pen.shape == (1,) and pen.item() == pytest.approx((0.12 - 0.05) ** 2, rel=1e-3)
    assert closest_approach_penalty(pos, 0.04).item() == 0
    longer = torch.cat([pos, pos[:, 2:3].expand(1, 20, 3, 2)], 1)    # same closest distance held for 20 more steps
    assert closest_approach_penalty(longer, 0.12).item() == pytest.approx(pen.item(), rel=1e-3)


def test_contact_term_off_by_default_and_adds_to_loss():
    from types import SimpleNamespace
    sc = scene(6)
    tr = rollout(initial_state(sc["start"]), lambda s, t: torch.zeros_like(s.pos), CFG.sim, steps=5)
    base, parts = flight_loss(tr, sc["goals"], CFG.loss, CFG.sim.dt)
    assert "contact" not in parts
    lcfg = SimpleNamespace(**{**vars(CFG.loss), "w_contact": 10.0, "d_safe": 10.0})   # every pair inside d_safe
    total, parts = flight_loss(tr, sc["goals"], lcfg, CFG.sim.dt)
    assert parts["contact"] > 0 and total.item() == pytest.approx(base.item() + 10 * parts["contact"], rel=1e-4)


def test_metrics_closest_and_contact():
    from swarm.metrics import summarize
    goals = np.array([[0, 0], [1, 0], [2, 0]], float)
    near = np.repeat(np.array([[0, 0], [0.05, 0], [2, 0]], float)[None], 5, 0)
    m = scene_metrics(near, goals, 0.05, CFG.metrics, 0.15)
    assert m["closest"] == pytest.approx(0.05)
    s = summarize({k: np.array([v, w]) for (k, v), w in
                   zip(m.items(), scene_metrics(np.repeat(goals[None], 5, 0), goals, 0.05, CFG.metrics, 0.15).values())})
    assert s["contact"] == 0.5


def test_selection_by_contact_needs_the_coverage_floor():
    from swarm.train import selection_score
    cfg = load_config(**{"train.select": "contact", "train.select_min_coverage": 0.986})
    v = lambda cov, con: {"mean": {"coverage": cov, "contact": con}}
    assert selection_score(cfg, v(0.99, 0.10)) > selection_score(cfg, v(0.996, 0.50))   # fewer contacts wins
    assert selection_score(cfg, v(0.99, 0.30)) > selection_score(cfg, v(0.98, 0.00))    # below the floor loses
    assert selection_score(load_config(), v(0.99, 0.0)) < selection_score(load_config(), v(0.995, 0.9))


def test_new_families_draw_at_n16_with_spacing():
    from swarm.dataset import sample_shape_goals
    from swarm.shapes import NEW_FAMILIES
    rng = np.random.default_rng(0)
    for fam in NEW_FAMILIES:
        g = sample_shape_goals(fam, 16, rng, CFG.data, CFG.loss.d_min)
        d = np.linalg.norm(g[:, None] - g[None], axis=-1)[np.triu_indices(16, 1)]
        assert g.shape == (16, 2) and d.min() >= CFG.loss.d_min - 1e-9, fam


def test_selection_by_coverage_under_contact_limit():
    from swarm.train import selection_score
    cfg = load_config(**{"train.select": "coverage_under_contact", "train.select_max_contact": 0.05})
    v = lambda cov, con: {"mean": {"coverage": cov, "contact": con}}
    assert selection_score(cfg, v(0.997, 0.05)) > selection_score(cfg, v(0.994, 0.01))   # coverage wins under the limit
    assert selection_score(cfg, v(0.990, 0.05)) > selection_score(cfg, v(0.999, 0.055))  # over the limit loses


# ---------------------------------------------------------------- Phase 7: 3D (2026-12-12)

def test_3d_observation_policy_and_gradients():
    from swarm.observations import obs_size
    cfg = load_config(**{"sim.dim": 3, "policy.dim": 3})
    assert obs_size(15, 16, 0.0, 3) == 157 and obs_size(15, 16) == 110
    from swarm import dataset3d
    b = dataset3d.train_batch(np.random.default_rng(0), load_config(**{"sim.dim": 3, "policy.dim": 3, "train.batch": 2}))
    assert b["start"].shape == (2, 16, 3) and b["goals"].shape == (2, 16, 3)
    pol = make_policy(cfg.policy, cfg.sim.a_max)
    obs = observe(b["start"], torch.zeros_like(b["start"]), b["goals"], 15, 16, 0.2)
    assert obs.shape == (2, 16, 157) and pol(obs).shape == (2, 16, 3)
    tr = rollout(initial_state(b["start"]), controller(pol, b["goals"], cfg.policy), cfg.sim, steps=10)
    loss, _ = flight_loss(tr, b["goals"], cfg.loss, cfg.sim.dt)
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in pol.parameters())


def test_3d_families_draw_and_split_is_disjoint():
    from swarm.dataset import char_split
    from swarm.dataset3d import sample_goals3d
    from swarm.shapes3d import TEST_3D, TRAIN_3D
    cfg = load_config(**{"sim.dim": 3, "policy.dim": 3})
    rng = np.random.default_rng(0)
    assert not set(TRAIN_3D) & set(TEST_3D)
    for kind, lab in [("3d", f) for f in TRAIN_3D + TEST_3D] + [("shape", "heart"), ("char", char_split(cfg, 16)[1][0])]:
        g = sample_goals3d(kind, lab, 16, rng, cfg)
        d = np.linalg.norm(g[:, None] - g[None], axis=-1)[np.triu_indices(16, 1)]
        assert g.shape == (16, 3) and d.min() >= cfg.loss.d_min - 1e-9, lab


def test_realsim_matches_training_sim_with_effects_off():
    """swarm.realsim with no lag, drag or gravity and a physics step of dt is the training simulator."""
    import torch
    from swarm.config import load_config
    from swarm.policy import controller, make_policy
    from swarm.realsim import Effects, fly
    from swarm.sim import initial_state, rollout
    cfg = load_config()
    torch.manual_seed(0)
    pol = make_policy(cfg.policy, cfg.sim.a_max)
    pol.pcfg = cfg.policy
    start, goals = torch.rand(2, 16, 2) * 4 - 2, torch.rand(2, 16, 2) * 2 - 1
    ref = rollout(initial_state(start), controller(pol, goals, pol.pcfg), cfg.sim, steps=20).pos
    out = fly(pol, start, goals, Effects(sub=cfg.sim.dt), cfg.sim.a_max, cfg.sim.dt, steps=20)["pos"]
    assert torch.allclose(out, ref, atol=1e-5)


def test_realsim_lag_delays_response():
    """With the paper's lag, nothing moves during the 1/15 s delay."""
    import torch
    from swarm.realsim import Effects, fly

    class Push(torch.nn.Module):
        def forward(self, obs):
            return torch.ones(*obs.shape[:-1], 2)
    pol = Push()
    pol.pcfg = __import__("swarm.config", fromlist=["load_config"]).load_config().policy
    start = torch.zeros(1, 2, 2); start[0, 1, 0] = 1.0
    out = fly(pol, start, torch.zeros(1, 16, 2), Effects(lag=True), steps=1)["pos"]
    moved = (out[0, 1] - start[0]).norm()
    free = fly(pol, start, torch.zeros(1, 16, 2), Effects(), steps=1)["pos"]
    assert moved < (free[0, 1] - start[0]).norm() * 0.2
