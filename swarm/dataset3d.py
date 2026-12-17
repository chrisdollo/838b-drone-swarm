"""Scenes for the Phase 7 3D experiment (decided 2026-12-12): N = 16 drones in 3D.

A scene: 16 start positions uniform in [-start_box, start_box]^3 (at least d_min apart, at rest) and 16 goal
points on a 3D wireframe or a tilted 2D shape / character. Every placement: random size (data.size_range),
uniformly random 3D rotation, centre uniform in [-center_jitter, center_jitter]^3.

Split
  training    3D families shapes3d.TRAIN_3D, the 2D training shape families tilted, the 2D training characters tilted
  test only   3D families shapes3d.TEST_3D, the held-out 2D shapes (heart, star, hexagon) and characters, tilted
Training batches: one third each (a 3D family, a tilted 2D shape family, random tilted characters).
Validation: 200 scenes cycling the three kinds. Test: each TEST_3D family and held-out shape x test_per_shape,
each held-out character x test_per_char (random tilted placements, not upright).
"""

import numpy as np
import torch

from swarm.dataset import DATA, char_split
from swarm.shapes import sample_goals
from swarm.shapes3d import TEST_3D, TRAIN_3D, random_rotation, tilted_char, tilted_shape, transform3d, unit_shape3d


def sample_starts3d(n: int, rng: np.random.Generator, half_box: float, d_min: float) -> np.ndarray:
    pts = []
    while len(pts) < n:
        p = rng.uniform(-half_box, half_box, 3)
        if all(np.linalg.norm(p - q) >= d_min for q in pts):
            pts.append(p)
    return np.stack(pts)


def sample_goals3d(kind: str, label: str, n: int, rng: np.random.Generator, cfg) -> np.ndarray:
    """kind: "3d" (a shapes3d family), "shape" (a 2D family, tilted) or "char" (a character, tilted)."""
    d = cfg.data
    for _ in range(100):
        strokes = (unit_shape3d(label, rng) if kind == "3d" else tilted_shape(label, rng) if kind == "shape"
                   else tilted_char(label, d.font))
        placed = transform3d(strokes, rng.uniform(*d.size_range), random_rotation(rng),
                             rng.uniform(-d.center_jitter, d.center_jitter, 3))
        g = sample_goals(placed, n, rng, d.corner_angle_deg, min_per_stroke=2 if kind == "char" else 1,
                         min_dist=cfg.loss.d_min)
        if g is not None:
            return g
    raise RuntimeError(f"could not place {n} goals on {kind} {label}")


def _stack(goals, starts, labels, n):
    return dict(start=torch.tensor(np.stack(starts), dtype=torch.float32),
                goals=torch.tensor(np.stack(goals), dtype=torch.float32), family=labels, n=n)


def _scenes(items, n, rng, cfg):
    goals = [sample_goals3d(k, lab, n, rng, cfg) for k, lab in items]
    starts = [sample_starts3d(n, rng, cfg.data.start_box, cfg.loss.d_min) for _ in items]
    return _stack(goals, starts, [lab for _, lab in items], n)


def train_batch(rng: np.random.Generator, cfg) -> dict:
    n, b = 16, cfg.train.batch
    u = rng.random()
    if u < 1 / 3:
        fam = TRAIN_3D[rng.integers(len(TRAIN_3D))]
        return _scenes([("3d", fam)] * b, n, rng, cfg)
    if u < 2 / 3:
        fam = cfg.data.shape_train[rng.integers(len(cfg.data.shape_train))]
        return _scenes([("shape", fam)] * b, n, rng, cfg)
    chars = char_split(cfg, n)[0]
    return _scenes([("char", chars[i]) for i in rng.integers(len(chars), size=b)], n, rng, cfg)


def build_val(cfg) -> dict[int, dict]:
    rng = np.random.default_rng(cfg.data.val_seed + 3)
    n = 16
    chars = char_split(cfg, n)[0]
    items = []
    for i in range(cfg.data.val_per_n):
        j = i // 3
        items.append([("3d", TRAIN_3D[j % len(TRAIN_3D)]), ("shape", cfg.data.shape_train[j % len(cfg.data.shape_train)]),
                      ("char", chars[j % len(chars)])][i % 3])
    return {n: _scenes(items, n, rng, cfg)}


def build_test(cfg) -> dict[int, dict]:
    rng = np.random.default_rng(cfg.data.test_seed + 3)
    n = 16
    items = ([("char", c) for c in char_split(cfg, n)[1] for _ in range(cfg.data.test_per_char)]
             + [("shape", f) for f in cfg.data.shape_test for _ in range(cfg.data.test_per_shape)]
             + [("3d", f) for f in TEST_3D for _ in range(cfg.data.test_per_shape)])
    out = _scenes(items, n, rng, cfg)
    out["kind"] = [k for k, _ in items]
    return {n: out}


def load_or_build(name: str, cfg) -> dict[int, dict]:
    """data/{name}3d_n16_*.pt (val or test), built once and reused."""
    size = cfg.data.val_per_n if name == "val" else f"{cfg.data.test_per_char}x{cfg.data.test_per_shape}"
    path = DATA / f"{name}3d_n16_{size}.pt"
    if path.exists():
        return torch.load(path)
    DATA.mkdir(exist_ok=True)
    sets = build_val(cfg) if name == "val" else build_test(cfg)
    torch.save(sets, path)
    return sets
