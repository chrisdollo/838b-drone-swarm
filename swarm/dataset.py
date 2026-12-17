"""Scenes for Phase 2: training batches (fresh each iteration), fixed validation and test sets.

A scene = N start positions (drones at rest) + N goal points on a target shape or character.
Batches hold scenes with the same N: start [B, N, 2], goals [B, N, 2], family = one label per scene
(a shape family name, or the character itself for characters).

Train / test split (decided 2026-12-03, see configs/default.yaml `data`):
  shapes      data.shape_train for training and validation; data.shape_test only in the test set
  characters  those drawable at N are split once, seeded (char_split): ~25% of the letters and
              ~25% of the digits are test-only, the rest are trained on
  placement   training/validation: random size, rotation and offset (shapes and characters);
              test characters: upright, centred, half-height data.test_size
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


def _random_placement(strokes, rng, data):
    return transform(strokes, scale=rng.uniform(*data.size_range), angle=rng.uniform(0, 2 * np.pi),
                     center=rng.uniform(-data.center_jitter, data.center_jitter, 2))


def sample_shape_goals(family: str, n: int, rng: np.random.Generator, data, min_dist: float = 0.15) -> np.ndarray:
    """Goals on a random shape of `family`. If a draw can't hold n goals at least min_dist apart
    (e.g. a convex polygon with a very short edge), draw a new shape of the same family."""
    for _ in range(100):
        goals = sample_goals(_random_placement(unit_shape(family, rng), rng, data), n, rng,
                             data.corner_angle_deg, min_dist=min_dist)
        if goals is not None:
            return goals
    raise RuntimeError(f"could not place {n} goals on a {family}")


def sample_char_goals(ch: str, n: int, rng: np.random.Generator, data, min_dist: float = 0.15) -> np.ndarray:
    """Goals on a character with random size, rotation and offset (at least 2 points per stroke).
    Redraws the placement if it can't hold n goals at least min_dist apart."""
    for _ in range(100):
        goals = sample_goals(_random_placement(glyph_strokes(ch, data.font), rng, data), n, rng,
                             data.corner_angle_deg, min_per_stroke=2, min_dist=min_dist)
        if goals is not None:
            return goals
    raise RuntimeError(f"could not place {n} goals on '{ch}'")


def _upright_char_goals(ch: str, n: int, rng: np.random.Generator, data, min_dist: float):
    """Test placement: upright, centred, half-height data.test_size. None if it can't be drawn with n points."""
    strokes = transform(glyph_strokes(ch, data.font), data.test_size, 0.0, (0.0, 0.0))
    return sample_goals(strokes, n, rng, data.corner_angle_deg, min_per_stroke=2, min_dist=min_dist)


def char_split(cfg, n: int) -> tuple[list[str], list[str]]:
    """(train, test) characters at N = n. Only characters drawable at n (upright test placement) are used;
    a fixed seed picks round(char_test_frac x count) letters and digits for test."""
    fits = [ch for ch in cfg.data.chars
            if _upright_char_goals(ch, n, np.random.default_rng(0), cfg.data, cfg.loss.d_min) is not None]
    rng = np.random.default_rng(cfg.data.char_split_seed)
    test = []
    for group in ([c for c in fits if c.isalpha()], [c for c in fits if c.isdigit()]):
        k = int(round(cfg.data.char_test_frac * len(group)))
        test += sorted(rng.choice(group, size=k, replace=False).tolist())
    return [c for c in fits if c not in test], test


def _stack(goals, starts, labels, n):
    return dict(start=torch.tensor(np.stack(starts), dtype=torch.float32),
                goals=torch.tensor(np.stack(goals), dtype=torch.float32), family=labels, n=n)


def make_batch(family: str, n: int, b: int, rng: np.random.Generator, cfg) -> dict:
    """b scenes of one shape family."""
    goals = [sample_shape_goals(family, n, rng, cfg.data, cfg.loss.d_min) for _ in range(b)]
    starts = [sample_starts(n, rng, cfg.data.start_box, cfg.loss.d_min) for _ in range(b)]
    return _stack(goals, starts, [family] * b, n)


def make_char_batch(chars: list[str], n: int, b: int, rng: np.random.Generator, cfg) -> dict:
    """b scenes, each a random character from `chars` with a random placement."""
    labels = [chars[i] for i in rng.integers(len(chars), size=b)]
    goals = [sample_char_goals(ch, n, rng, cfg.data, cfg.loss.d_min) for ch in labels]
    starts = [sample_starts(n, rng, cfg.data.start_box, cfg.loss.d_min) for _ in range(b)]
    return _stack(goals, starts, labels, n)


_SPLITS = {}


def train_batch(rng: np.random.Generator, cfg) -> dict:
    """One training batch, fresh scenes: random N; with probability data.char_frac a batch of random
    training characters, otherwise one random training shape family."""
    n = int(rng.integers(cfg.data.n_min, cfg.data.n_max + 1))
    if rng.random() < cfg.data.char_frac:
        key = (n, cfg.data.chars, cfg.data.char_split_seed, cfg.data.char_test_frac)
        if key not in _SPLITS:
            _SPLITS[key] = char_split(cfg, n)
        return make_char_batch(_SPLITS[key][0], n, cfg.train.batch, rng, cfg)
    family = cfg.data.shape_train[rng.integers(len(cfg.data.shape_train))]
    return make_batch(family, n, cfg.train.batch, rng, cfg)


# ---------------------------------------------------------------- fixed sets

def build_val(cfg) -> dict[int, dict]:
    """val_per_n scenes per N: alternately a training shape family and a training character
    (each cycling, so all appear ~equally), random placements, new draws (not training scenes)."""
    rng = np.random.default_rng(cfg.data.val_seed)
    out = {}
    for n in cfg.data.val_ns:
        chars = char_split(cfg, n)[0]
        goals, starts, labels = [], [], []
        for i in range(cfg.data.val_per_n):
            if i % 2 == 0:
                lab = cfg.data.shape_train[(i // 2) % len(cfg.data.shape_train)]
                goals.append(sample_shape_goals(lab, n, rng, cfg.data, cfg.loss.d_min))
            else:
                lab = chars[(i // 2) % len(chars)]
                goals.append(sample_char_goals(lab, n, rng, cfg.data, cfg.loss.d_min))
            starts.append(sample_starts(n, rng, cfg.data.start_box, cfg.loss.d_min))
            labels.append(lab)
        out[n] = _stack(goals, starts, labels, n)
    return out


def build_test(cfg) -> dict[int, dict]:
    """Held-out characters (upright, centred, half-height test_size), each flown from test_per_char start
    layouts, then held-out shape families, test_per_shape scenes each (random placement)."""
    rng = np.random.default_rng(cfg.data.test_seed)
    out = {}
    for n in cfg.data.test_ns:
        goals, starts, labels = [], [], []
        for ch in char_split(cfg, n)[1]:
            g = _upright_char_goals(ch, n, rng, cfg.data, cfg.loss.d_min)
            for _ in range(cfg.data.test_per_char):
                goals.append(g); labels.append(ch)
                starts.append(sample_starts(n, rng, cfg.data.start_box, cfg.loss.d_min))
        for fam in cfg.data.shape_test:
            for _ in range(cfg.data.test_per_shape):
                goals.append(sample_shape_goals(fam, n, rng, cfg.data, cfg.loss.d_min)); labels.append(fam)
                starts.append(sample_starts(n, rng, cfg.data.start_box, cfg.loss.d_min))
        out[n] = _stack(goals, starts, labels, n)
    return out


EXTENDED_GROUPS = ("train_shape", "train_char", "test_shape", "test_char", "new_shape")


def build_extended(cfg) -> dict[int, dict]:
    """Extended test set (decided 2026-12-12), N = 16, seed data.extended_seed, all fresh draws with random size,
    rotation, offset and start layout: every training shape family x extended_per_family, every training character
    x extended_per_train_char, held-out shapes x extended_per_family, held-out characters x extended_per_test_char,
    and the families in shapes.NEW_FAMILIES (never trained or tuned on) x extended_per_family.
    Adds `group`, one of EXTENDED_GROUPS per scene."""
    from swarm.shapes import NEW_FAMILIES
    d = cfg.data
    rng = np.random.default_rng(d.extended_seed)
    n = 16
    train_chars, test_chars = char_split(cfg, n)
    plan = ([("train_shape", f, "shape", d.extended_per_family) for f in d.shape_train]
            + [("train_char", c, "char", d.extended_per_train_char) for c in train_chars]
            + [("test_shape", f, "shape", d.extended_per_family) for f in d.shape_test]
            + [("test_char", c, "char", d.extended_per_test_char) for c in test_chars]
            + [("new_shape", f, "shape", d.extended_per_family) for f in NEW_FAMILIES])
    goals, starts, labels, groups = [], [], [], []
    for group, lab, kind, k in plan:
        for _ in range(k):
            sample = sample_shape_goals if kind == "shape" else sample_char_goals
            goals.append(sample(lab, n, rng, d, cfg.loss.d_min))
            starts.append(sample_starts(n, rng, d.start_box, cfg.loss.d_min))
            labels.append(lab); groups.append(group)
    out = _stack(goals, starts, labels, n)
    out["group"] = groups
    return {n: out}


def load_or_build(name: str, cfg) -> dict[int, dict]:
    """data/{name}_n<N...>.pt, built once and reused so every run sees identical scenes.
    Returns only the N listed in data.{name}_ns (the cache may hold more). name: val | test | extended."""
    if name == "extended":
        ns = [16]
        size = (f"s{cfg.data.extended_seed}_{cfg.data.extended_per_family}x{cfg.data.extended_per_train_char}"
                f"x{cfg.data.extended_per_test_char}")
    else:
        ns = cfg.data.val_ns if name == "val" else cfg.data.test_ns
        size = cfg.data.val_per_n if name == "val" else f"{cfg.data.test_per_char}x{cfg.data.test_per_shape}"
    path = DATA / f"{name}_n{'-'.join(map(str, ns))}_{size}.pt"
    if path.exists():
        sets = torch.load(path)
        if all(n in sets for n in ns):
            return {n: sets[n] for n in ns}
    DATA.mkdir(exist_ok=True)
    sets = {"val": build_val, "test": build_test, "extended": build_extended}[name](cfg)
    torch.save(sets, path)
    return sets
