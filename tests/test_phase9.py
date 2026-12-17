"""Phase 9 checks: depth camera geometry, obstacle distance, heading-frame invariance, knock-out masking."""

import math
from types import SimpleNamespace

import numpy as np
import torch

from swarm import dataset9
from swarm.losses import hungarian_distance
from swarm.obstacles import CYLINDER, SPHERE, surface_distance
from swarm.phase9 import (camera_dirs, loss9, make_policy9, masked_hungarian, metrics9, observe9, render_depth,
                          rollout9, summarize9)
from swarm.train9 import config_from_args


def cfg9(**sets):
    return config_from_args([f"{k}={v}" for k, v in sets.items()], **{"train.device": "cpu", "train.batch": 4})


def raw_depth(pos, yaw, alive, obst, mask, p9):
    """Unpooled, noiseless z-depth image [B, N, H, W] (inverts the 3/d - 0.6 map)."""
    p = SimpleNamespace(**{**vars(p9), "pool": 1, "depth_noise": 0.0})
    x = render_depth(pos, yaw, alive, obst, mask, camera_dirs(p, pos.device), p, noise=False)
    return 3.0 / (x[:, :, 0] + 0.6)


def test_depth_sphere_and_drone():
    cfg = cfg9(**{"phase9.cam_pitch_deg": 0.0})
    p9 = cfg.phase9
    pos = torch.tensor([[[0.0, 0, 0]]])
    obst = torch.tensor([[[3.0, 0, 0, 0.5, SPHERE]]])
    mask = torch.ones(1, 1, dtype=torch.bool)
    d = raw_depth(pos, torch.zeros(1, 1), torch.ones(1, 1, dtype=torch.bool), obst, mask, p9)
    H, W = d.shape[-2:]
    assert abs(d[0, 0, H // 2, W // 2].item() - 2.5) < 0.01            # front of the sphere
    assert d[0, 0, 0, 0].item() == p9.depth_max                         # corner ray misses
    # facing away (yaw = pi): nothing in view
    d = raw_depth(pos, torch.full((1, 1), math.pi), torch.ones(1, 1, dtype=torch.bool), obst, mask, p9)
    assert d.min().item() == p9.depth_max
    # another drone 2 m ahead, in front of the sphere: seen at 2 - r_xy; not seen once knocked out
    pos2 = torch.tensor([[[0.0, 0, 0], [2.0, 0, 0]]])
    alive = torch.ones(1, 2, dtype=torch.bool)
    d = raw_depth(pos2, torch.zeros(1, 2), alive, obst, mask, p9)
    assert abs(d[0, 0, H // 2, W // 2].item() - (2.0 - p9.drone_r_xy)) < 0.01
    alive[0, 1] = False
    d = raw_depth(pos2, torch.zeros(1, 2), alive, obst, mask, p9)
    assert abs(d[0, 0, H // 2, W // 2].item() - 2.5) < 0.01


def test_depth_cylinder_is_vertical():
    cfg = cfg9(**{"phase9.cam_pitch_deg": 0.0})
    pos = torch.tensor([[[0.0, 0, 0]]])
    obst = torch.tensor([[[2.0, 0, 50.0, 0.3, CYLINDER]]])             # cz is ignored: infinite pillar
    d = raw_depth(pos, torch.zeros(1, 1), torch.ones(1, 1, dtype=torch.bool), obst, torch.ones(1, 1, dtype=torch.bool), cfg.phase9)
    W = d.shape[-1]
    col = d[0, 0, :, W // 2]
    assert torch.allclose(col, torch.full_like(col, 1.7), atol=0.01)    # same z-depth at every row


def test_surface_distance_and_gradient():
    obst = torch.tensor([[[0.0, 0, 0, 1.0, SPHERE], [5.0, 0, 0, 0.5, CYLINDER], [0, 0, 0, 0, 0]]])
    mask = torch.tensor([[True, True, False]])
    p = torch.tensor([[[2.0, 0, 0], [5.0, 1.0, 9.0]]], requires_grad=True)
    d = surface_distance(p, obst, mask)
    assert torch.allclose(d, torch.tensor([[1.0, 0.5]]), atol=1e-4)
    d.sum().backward()
    assert torch.allclose(p.grad, torch.tensor([[[1.0, 0, 0], [0, 1.0, 0]]]), atol=1e-4)


def test_observation_is_rotation_invariant():
    torch.manual_seed(0)
    B, N = 2, 5
    pos, vel, goals = torch.randn(B, N, 3), torch.randn(B, N, 3), torch.randn(B, N, 3)
    yaw = torch.rand(B, N) * 6
    alive = torch.ones(B, N, dtype=torch.bool)
    o1 = observe9(pos, vel, yaw, goals, alive, alive, 3, 3, True)
    a = 0.7
    R = torch.tensor([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    o2 = observe9(pos @ R.T, vel @ R.T, yaw + a, goals @ R.T, alive, alive, 3, 3, True)
    assert torch.allclose(o1, o2, atol=1e-5)


def test_masked_hungarian_matches_plain_when_all_alive():
    torch.manual_seed(1)
    pos, goals = torch.randn(2, 3, 6, 3), torch.randn(2, 3, 6, 3)
    ones = torch.ones(2, 3, 6, dtype=torch.bool)
    assert torch.allclose(masked_hungarian(pos, goals, ones, ones), hungarian_distance(pos, goals), atol=1e-5)
    # 2 dead drones, 2 invalid goals: only live drones to valid goals count
    alive = ones.clone(); alive[..., :2] = False
    valid = ones.clone(); valid[..., 4:] = False
    m = masked_hungarian(pos, goals, alive, valid)
    ref = hungarian_distance(pos[..., 2:, :], goals[..., :4, :])
    assert torch.allclose(m, ref, atol=1e-5)


def test_rollout_with_knockouts_trains():
    cfg = cfg9(**{"phase9.dropout": True, "phase9.flags": True, "phase9.k_neighbors": 8, "phase9.k_goals": 8,
                  "phase9.n_start": [12, 12], "sim.steps": 40, "phase9.free_frac": 0.0})
    p9 = cfg.phase9
    rng = np.random.default_rng(0)
    sc = dataset9.stack([dataset9.make_scene("3d", "cube", 12, rng, cfg, p9, n_drop=3, t_drop=0.5) for _ in range(2)], p9)
    assert sc["obst_mask"].any()
    policy = make_policy9(p9, cfg.sim.a_max)
    fl = rollout9(policy, sc, cfg.sim, p9, grad_decay=0.95)
    t = int(sc["t_drop"][0])
    dead = ~sc["alive_after"][0]
    assert dead.sum() == 3
    assert torch.equal(fl.pos[0, t + 2:, dead], fl.pos[0, t + 1:-1, dead])   # frozen after the knock-out
    assert fl.alive[0, -1].sum() == 9 and fl.dropped[0, -1]
    loss, parts = loss9(fl, sc, cfg.loss, p9, cfg.sim.dt)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in policy.parameters() if p.grad is not None)
    assert policy.cnn[0].weight.grad.abs().sum() > 0
    s = summarize9(metrics9(fl.__class__(*(x.detach() for x in fl)), sc, cfg.sim.dt, cfg.metrics, cfg.loss.d_min), cfg.metrics)
    assert 0 <= s["coverage"] <= 1 and 0 <= s["obstacle_contact"] <= 1


def test_obstacles_keep_clear_of_starts_and_goals():
    cfg = cfg9(**{"phase9.free_frac": 0.0})
    rng = np.random.default_rng(3)
    for _ in range(20):
        s = dataset9.make_scene("3d", "helix", 16, rng, cfg, cfg.phase9, n_drop=2, t_drop=2.0)
        sc = dataset9.stack([s], cfg.phase9)
        ds = surface_distance(sc["start"], sc["obst"], sc["obst_mask"])
        dg = surface_distance(torch.cat([sc["goals"], sc["goals_after"][:, :14]], 1), sc["obst"], sc["obst_mask"])
        assert ds.min() >= cfg.phase9.start_clearance - 1e-4 and dg.min() >= cfg.phase9.goal_clearance - 1e-4


def test_e1_starts_as_b_and_its_image_branch_learns():
    """E1 (B + zero-initialised depth branch) flies exactly like B_scratch in obstacle scenes with knock-outs,
    and the loss reaches the depth branch."""
    from swarm.config import load_config
    from swarm.phase10 import rollout10
    from swarm.phase9e import BDepthPolicy, init_from_b, rollout9e
    from swarm.policy import Policy
    from swarm.train10 import loss10
    from swarm.train9e import DEFAULTS
    cfg = load_config(**{**DEFAULTS, "train.batch": 2, "sim.steps": 30, "phase9.drop_t": [0.5, 1.0],
                         "phase9.free_frac": 0.0})
    torch.manual_seed(0)
    b = Policy((64, 64), 2.0, 3 + 6 * 15 + 4 * 16, 3)
    e1 = init_from_b(BDepthPolicy(2.0), b.state_dict())
    sc = dataset9.train_batch(np.random.default_rng(1), cfg, cfg.phase9)
    assert sc["obst_mask"].any() and (sc["t_drop"] < 30).any()
    with torch.no_grad():
        fb = rollout10(b, sc, cfg.sim, 15, 16, False)
        fe = rollout9e(e1, sc, cfg.sim, cfg.phase9)
    assert torch.allclose(fb.pos, fe.pos, atol=1e-5)
    loss, _ = loss10(rollout9e(e1, sc, cfg.sim, cfg.phase9), sc, cfg)
    loss.backward()
    assert e1.img_fc.weight.grad.abs().sum() > 0


def test_e2_rollout_matches_rollout9():
    """E2 (Back to Newton CNN + GRU, all 15 + 16 with flags) flies the same through rollout9e as through rollout9."""
    from swarm.config import load_config
    from swarm.phase9 import rollout9
    from swarm.phase9e import make_e2, rollout9e
    from swarm.train9e import DEFAULTS
    cfg = load_config(**{**DEFAULTS, "train.batch": 2, "sim.steps": 30, "phase9.drop_t": [0.5, 1.0],
                         "phase9.free_frac": 0.0, "phase9.flags": True})
    torch.manual_seed(0)
    pol = make_e2(cfg.phase9, 2.0)
    sc = dataset9.train_batch(np.random.default_rng(1), cfg, cfg.phase9)
    with torch.no_grad():
        f9 = rollout9(pol, sc, cfg.sim, cfg.phase9, noise=False)
        fe = rollout9e(pol, sc, cfg.sim, cfg.phase9, noise=False)
    assert torch.allclose(f9.pos, fe.pos, atol=1e-5) and torch.allclose(f9.yaw, fe.yaw, atol=1e-5)


def test_e3_obstacle_contact_term():
    """Closest approach per live drone: a drone passing 0.05 m from a sphere adds (0.15 - 0.05)^2; others nothing."""
    from swarm.phase9 import Flight
    from swarm.train9e import obstacle_contact_term
    T, N = 5, 2
    pos = torch.zeros(1, T + 1, N, 3)
    pos[0, :, 0, 0] = torch.tensor([3.0, 2.0, 1.55, 2.0, 3.0, 3.0])      # drone 0 dips to 0.05 m from the surface
    pos[0, :, 1, 0] = -5.0
    pos.requires_grad_(True)
    alive = torch.ones(1, T + 1, N, dtype=torch.bool)
    fl = Flight(pos, pos, pos[:, 1:], alive, torch.zeros(1, T + 1, dtype=torch.bool), torch.zeros(1, T + 1, N))
    sc = {"obst": torch.tensor([[[0.0, 0.0, 0.0, 1.5, SPHERE]]]), "obst_mask": torch.ones(1, 1, dtype=torch.bool)}
    c = obstacle_contact_term(fl, sc, 0.15)
    assert torch.allclose(c, torch.tensor([0.01]), atol=1e-5)
    c.sum().backward()
    assert pos.grad[0, 2, 0, 0] < 0 and pos.grad[0, :, 1].abs().sum() == 0
