"""Phase 10: robustness to drones knocked out mid-flight, for the Phase 7 3D MLP policy (docs/phase10.md).

No camera, no obstacles, world-aligned axes. Reuses Phase 9's knock-out machinery:
    observe9 with yaw = 0 is exactly the Phase 7 observation (tests/test_phase10.py), with knocked-out drones and
    unused goal slots as zeros, or with a present flag per slot (flags = True)
    rollout10    closed-loop flight; at t_drop the knocked-out drones freeze (not seen, not scored) and the goals
                 switch to the shape redrawn for the survivors (as many goals as live drones)
    build_knockout_test   the Phase 7 3D test scenes, each flown with m = 0, 1, 2, 4 drones knocked out
"""

import numpy as np
import torch

from swarm import dataset9
from swarm.dataset import char_split
from swarm.dataset3d import sample_starts3d
from swarm.phase9 import NO_DROP, Flight, observe9
from swarm.sim import State, step
from swarm.shapes import sample_goals
from swarm.shapes3d import TEST_3D, random_rotation, tilted_char, tilted_shape, transform3d, unit_shape3d


def rollout10(policy, sc: dict, sim, k_nb: int, k_goal: int, flags: bool, taken_radius: float = 0.2,
              grad_decay: float = 1.0, steps: int | None = None) -> Flight:
    """policy: obs [B, N, D] -> acceleration [B, N, 3] (the Phase 2/7 MLP)."""
    from swarm.sim import decay_gradient
    steps = sim.steps if steps is None else steps
    pos, vel = sc["start"], torch.zeros_like(sc["start"])
    B, N, _ = pos.shape
    dev = pos.device
    yaw = torch.zeros(B, N, device=dev)
    all_alive = torch.ones(B, N, dtype=torch.bool, device=dev)
    P, V, A, AL, DR = [pos], [vel], [], [all_alive], [torch.zeros(B, dtype=torch.bool, device=dev)]
    for t in range(steps):
        dropped = t >= sc["t_drop"]
        alive = torch.where(dropped[:, None], sc["alive_after"], all_alive)
        goals = torch.where(dropped[:, None, None], sc["goals_after"], sc["goals"])
        gvalid = torch.where(dropped[:, None], sc["goal_valid_after"], all_alive)
        if grad_decay < 1.0 and t > 0:
            pos, vel = decay_gradient(pos, grad_decay), decay_gradient(vel, grad_decay)
        obs = observe9(pos, vel, yaw, goals, gvalid, alive, k_nb, k_goal, flags, taken_radius)
        new, a = step(State(pos, vel), policy(obs), sim)
        m = alive[..., None]
        pos = torch.where(m, new.pos, pos)
        vel = torch.where(m, new.vel, torch.zeros_like(vel))
        P.append(pos); V.append(vel); A.append(a * m); AL.append(alive); DR.append(dropped)
    st = lambda xs: torch.stack(xs, 1)
    Y = torch.zeros(B, steps + 1, N, device=dev)
    return Flight(st(P), st(V), st(A), st(AL), st(DR), Y)


def _placed(kind, label, rng, d):
    strokes = (unit_shape3d(label, rng) if kind == "3d" else tilted_shape(label, rng) if kind == "shape"
               else tilted_char(label, d.font))
    return transform3d(strokes, rng.uniform(*d.size_range), random_rotation(rng),
                       rng.uniform(-d.center_jitter, d.center_jitter, 3))


def build_knockout_test(cfg, ms=(0, 1, 2, 4), n: int = 16, seed_offset: int = 10) -> dict[int, dict]:
    """Phase 7 test items (held-out characters x test_per_char, held-out 2D shapes and TEST_3D families x
    test_per_shape), new random placements. Every scene has one placement, one start layout, one knock-out time
    U(1, 6) s and one random order of drones; with m knocked out, the first m in that order go and the same placed
    shape is redrawn with n - m points. So the m = 0, 1, 2, 4 sets differ only in the knock-out.
    Items that cannot be drawn with every n - m are left out (only the held-out "P" at 12 points: 185 scenes)."""
    d = cfg.data
    rng = np.random.default_rng(d.test_seed + seed_offset)
    items = ([("char", c) for c in char_split(cfg, n)[1] for _ in range(d.test_per_char)]
             + [("shape", f) for f in d.shape_test for _ in range(d.test_per_shape)]
             + [("3d", f) for f in TEST_3D for _ in range(d.test_per_shape)])
    p9 = cfg.phase9
    scenes = {m: [] for m in ms}
    for kind, label in items:
        mps = 2 if kind == "char" else 1
        for _ in range(200):
            placed = _placed(kind, label, rng, d)
            gs = {m: sample_goals(placed, n - m, rng, d.corner_angle_deg, min_per_stroke=mps, min_dist=cfg.loss.d_min)
                  for m in ms}
            if all(g is not None for g in gs.values()):
                break
        else:                                   # held-out "P" cannot be drawn with 12 points: left out (5 scenes)
            print(f"knock-out test: {kind} {label} not drawable with {[n - m for m in ms]} points, left out")
            continue
        start = sample_starts3d(n, rng, d.start_box, cfg.loss.d_min)
        order = rng.permutation(n)
        t_drop = int(round(rng.uniform(*p9.drop_t) / cfg.sim.dt))
        for m in ms:
            alive = np.ones(n, bool); alive[order[:m]] = False
            ga = np.zeros((n, 3)); ga[:n - m] = gs[m]
            gv = np.zeros(n, bool); gv[:n - m] = True
            scenes[m].append(dict(start=start, goals=gs[0],
                                  goals_after=ga, goal_valid_after=gv, alive_after=alive,
                                  t_drop=t_drop if m else NO_DROP, obst=np.zeros((0, 5)), family=label, kind=kind,
                                  n_drop=m))
    return {m: dataset9.stack(s, p9) for m, s in scenes.items()}


def load_or_build_knockout_test(cfg) -> dict[int, dict]:
    path = dataset9.DATA / f"knockout_test3d_n16_{cfg.data.test_per_char}x{cfg.data.test_per_shape}.pt"
    if path.exists():
        return torch.load(path, weights_only=False)
    sets = build_knockout_test(cfg)
    torch.save(sets, path)
    return sets
