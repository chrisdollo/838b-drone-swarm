"""Scenes for Phase 2: training batches (fresh each iteration), fixed validation and test sets.

A scene = N start positions (drones at rest) + N goal points on a target shape.
Batches hold scenes with the same N: start [B, N, 2], goals [B, N, 2].
"""


import numpy as np
import torch

from swarm.config import ROOT
from swarm.shapes import glyph_strokes, sample_goals, transform, unit_shape

DATA = ROOT / "data"


def sample_starts(n: int, rng: np.random.Generator, half_box: float, d_min: float) -> np.ndarray:
    """n points uniform in [-half_box, half_box]^2, at least d_min apart (rejection sampling)."""
    pts = []
    while len(pts) < n:
        p = rng.uniform(-half_box, half_box, 2)
        if all(np.linalg.norm(p - q) >= d_min for q in pts):
            pts.append(p)
    return np.stack(pts)


def sample_shape_goals(family: str, n: int, rng: np.random.Generator, data, min_dist: float = 0.15) -> np.ndarray:
    """Goals on a random shape of `family`. If a draw can't hold n goals at least min_dist apart
    (e.g. a convex polygon with a very short edge), draw a new shape of the same family."""
    for _ in range(100):
        strokes = unit_shape(family, rng)
        strokes = transform(strokes, scale=rng.uniform(*data.size_range), angle=rng.uniform(0, 2 * np.pi),
                            center=rng.uniform(-data.center_jitter, data.center_jitter, 2))
        goals = sample_goals(strokes, n, rng, data.corner_angle_deg, min_dist=min_dist)
        if goals is not None:
            return goals
    raise RuntimeError(f"could not place {n} goals on a {family}")


def make_batch(family: str, n: int, b: int, rng: np.random.Generator, cfg) -> dict:
    goals = np.stack([sample_shape_goals(family, n, rng, cfg.data, cfg.loss.d_min) for _ in range(b)])
    starts = np.stack([sample_starts(n, rng, cfg.data.start_box, cfg.loss.d_min) for _ in range(b)])
    return dict(start=torch.tensor(starts, dtype=torch.float32), goals=torch.tensor(goals, dtype=torch.float32),
                family=[family] * b, n=n)


def train_batch(rng: np.random.Generator, cfg) -> dict:
    """One training batch: random N and random family, fresh scenes."""
    n = int(rng.integers(cfg.data.n_min, cfg.data.n_max + 1))
    family = cfg.data.train_families[rng.integers(len(cfg.data.train_families))]
    return make_batch(family, n, cfg.train.batch, rng, cfg)


# ---------------------------------------------------------------- fixed sets

def build_val(cfg) -> dict[int, dict]:
    """50 scenes per N in val_ns; families cycle so each appears ~equally."""
    rng = np.random.default_rng(cfg.data.val_seed)
    fams = cfg.data.train_families
    out = {}
    for n in cfg.data.val_ns:
        goals, starts, families = [], [], []
        for i in range(cfg.data.val_per_n):
            f = fams[i % len(fams)]
            goals.append(sample_shape_goals(f, n, rng, cfg.data, cfg.loss.d_min))
            starts.append(sample_starts(n, rng, cfg.data.start_box, cfg.loss.d_min))
            families.append(f)
        out[n] = dict(start=torch.tensor(np.stack(starts), dtype=torch.float32),
                      goals=torch.tensor(np.stack(goals), dtype=torch.float32), family=families, n=n)
    return out


def build_test(cfg) -> dict[int, dict]:
    """Font glyphs (upright, half-height test_size, centred), every char that fits at each N,
    each flown from test_per_char different random start layouts (same goal points)."""
    rng = np.random.default_rng(cfg.data.test_seed)
    out = {}
    for n in cfg.data.test_ns:
        goals, starts, chars = [], [], []
        for ch in cfg.data.test_chars:
            strokes = transform(glyph_strokes(ch, cfg.data.test_font), cfg.data.test_size, 0.0, (0.0, 0.0))
            g = sample_goals(strokes, n, rng, cfg.data.corner_angle_deg, min_per_stroke=2, min_dist=cfg.loss.d_min)
            if g is None:
                continue
            for _ in range(getattr(cfg.data, "test_per_char", 1)):
                goals.append(g)
                starts.append(sample_starts(n, rng, cfg.data.start_box, cfg.loss.d_min))
                chars.append(ch)
        out[n] = dict(start=torch.tensor(np.stack(starts), dtype=torch.float32),
                      goals=torch.tensor(np.stack(goals), dtype=torch.float32), family=chars, n=n)
    return out


def load_or_build(name: str, cfg) -> dict[int, dict]:
    """data/phase2_{name}.pt, built once and reused so every run sees identical scenes.
    Returns only the N listed in data.{name}_ns (the cache may hold more).
    The validation cache is keyed by its size: data/phase2_val_<val_per_n>.pt (50 = the original set)."""
    path = DATA / (f"phase2_val_{cfg.data.val_per_n}.pt" if name == "val" else f"phase2_{name}.pt")
    ns = cfg.data.val_ns if name == "val" else cfg.data.test_ns
    if path.exists():
        sets = torch.load(path)
        if all(n in sets for n in ns):
            return {n: sets[n] for n in ns}
    DATA.mkdir(exist_ok=True)
    sets = build_val(cfg) if name == "val" else build_test(cfg)
    torch.save(sets, path)
    return sets
