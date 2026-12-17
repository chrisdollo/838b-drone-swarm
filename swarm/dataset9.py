"""Scenes for Phase 9 (docs/phase9.md): the Phase 7 3D shapes, plus obstacles and mid-flight knock-outs.

Each scene: N drones at the start (one N per batch, U{n_start_min..n_start_max}), Phase 7 placement of a 3D family,
tilted 2D shape or tilted character. With knock-outs on, m ~ U{0..drop_max} random drones are knocked out at a
random time U(drop_t) s, and the SAME placed shape is redrawn with N - m goal points for the survivors.
Obstacles: swarm/obstacles.sample_obstacles, clear of the starts and of both goal sets.
"""

import numpy as np
import torch

from swarm.dataset import DATA, char_split
from swarm.dataset3d import sample_starts3d
from swarm.obstacles import pad_obstacles, sample_obstacles
from swarm.phase9 import NO_DROP
from swarm.shapes import sample_goals
from swarm.shapes3d import TRAIN_3D, random_rotation, tilted_char, tilted_shape, transform3d, unit_shape3d

_CHARS = {}


def train_chars(cfg) -> list[str]:
    """Phase 7 training characters (split at N = 16, so held-out characters stay held out)."""
    if "train" not in _CHARS:
        _CHARS["train"] = char_split(cfg, 16)[0]
    return _CHARS["train"]


def _goals_pair(kind, label, n, n_after, rng, cfg):
    """One placement of the shape, sampled with n and with n_after points. None if not drawable."""
    d = cfg.data
    for _ in range(30):
        strokes = (unit_shape3d(label, rng) if kind == "3d" else tilted_shape(label, rng) if kind == "shape"
                   else tilted_char(label, d.font))
        placed = transform3d(strokes, rng.uniform(*d.size_range), random_rotation(rng),
                             rng.uniform(-d.center_jitter, d.center_jitter, 3))
        mps = 2 if kind == "char" else 1
        g = sample_goals(placed, n, rng, d.corner_angle_deg, min_per_stroke=mps, min_dist=cfg.loss.d_min)
        if g is None:
            continue
        g2 = g if n_after == n else sample_goals(placed, n_after, rng, d.corner_angle_deg, min_per_stroke=mps,
                                                 min_dist=cfg.loss.d_min)
        if g2 is not None:
            return g, g2
    return None


def make_scene(kind, label, n, rng, cfg, p9, n_drop: int = 0, t_drop: float | None = None) -> dict:
    """One scene. A shape that cannot be drawn with n or n - n_drop points (the cube below 12 points, the cylinder
    below 10, a few characters) is swapped for another random training shape."""
    n_after = n - n_drop
    pair = _goals_pair(kind, label, n, n_after, rng, cfg)
    for _ in range(50):
        if pair is not None:
            break
        kind, label = _item(None, rng, cfg)
        pair = _goals_pair(kind, label, n, n_after, rng, cfg)
    if pair is None:
        raise RuntimeError(f"no training shape drawable with {n} and {n_after} points")
    g, g2 = pair
    start = sample_starts3d(n, rng, cfg.data.start_box, cfg.loss.d_min)
    obst = sample_obstacles(start, [g, g2], rng, p9)
    alive = np.ones(n, bool)
    if n_drop:
        alive[rng.choice(n, n_drop, replace=False)] = False
    ga = np.zeros((n, 3)); ga[:n_after] = g2
    gv = np.zeros(n, bool); gv[:n_after] = True
    if n_drop:
        t = rng.uniform(*p9.drop_t) if t_drop is None else t_drop
        step = int(round(t / cfg.sim.dt))
    else:
        step = NO_DROP
    return dict(start=start, goals=g, goals_after=ga, goal_valid_after=gv, alive_after=alive, t_drop=step,
                obst=obst, family=label, kind=kind, n_drop=n_drop)


def stack(scenes: list[dict], p9) -> dict:
    f = lambda k: torch.tensor(np.stack([s[k] for s in scenes]), dtype=torch.float32)
    b = lambda k: torch.tensor(np.stack([s[k] for s in scenes]), dtype=torch.bool)
    obst, mask = pad_obstacles([s["obst"] for s in scenes], p9.n_obstacles_max)
    return dict(start=f("start"), goals=f("goals"), goals_after=f("goals_after"),
                goal_valid_after=b("goal_valid_after"), alive_after=b("alive_after"),
                t_drop=torch.tensor([s["t_drop"] for s in scenes], dtype=torch.long), obst=obst, obst_mask=mask,
                family=[s["family"] for s in scenes], kind=[s["kind"] for s in scenes],
                n_drop=torch.tensor([s["n_drop"] for s in scenes]), n=len(scenes[0]["start"]))


def _item(i, rng, cfg):
    """Phase 7 mix: a 3D family, a tilted 2D shape family, or a tilted training character (one third each)."""
    u = i % 3 if i is not None else int(rng.integers(3))
    if u == 0:
        return "3d", TRAIN_3D[rng.integers(len(TRAIN_3D))]
    if u == 1:
        return "shape", cfg.data.shape_train[rng.integers(len(cfg.data.shape_train))]
    ch = train_chars(cfg)
    return "char", ch[rng.integers(len(ch))]


def train_batch(rng: np.random.Generator, cfg, p9) -> dict:
    n = int(rng.integers(p9.n_start[0], p9.n_start[1] + 1))
    scenes = []
    for _ in range(cfg.train.batch):
        kind, label = _item(None, rng, cfg)
        n_drop = int(rng.integers(0, p9.drop_max + 1)) if p9.dropout else 0
        scenes.append(make_scene(kind, label, n, rng, cfg, p9, n_drop))
    return stack(scenes, p9)


def to_device(sc: dict, device) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in sc.items()}


def build_val(cfg, p9) -> dict:
    """val_per_n scenes, N = 16, cycling 3D / shape / character, obstacles as in training,
    knock-outs as in training when p9.dropout."""
    rng = np.random.default_rng(cfg.data.val_seed + 9)
    scenes = []
    for i in range(cfg.data.val_per_n):
        kind, label = _item(i, rng, cfg)
        n_drop = int(rng.integers(0, p9.drop_max + 1)) if p9.dropout else 0
        scenes.append(make_scene(kind, label, 16, rng, cfg, p9, n_drop))
    return stack(scenes, p9)


def load_or_build_val(cfg, p9) -> dict:
    tag = f"val9_v{p9.data_version}_{'drop' if p9.dropout else 'nodrop'}_{cfg.data.val_per_n}.pt"
    path = DATA / tag
    if path.exists():
        return torch.load(path, weights_only=False)
    DATA.mkdir(exist_ok=True)
    v = build_val(cfg, p9)
    torch.save(v, path)
    return v
