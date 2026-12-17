"""3D target shapes for the Phase 7 experiment (decided 2026-12-12).

Every shape is a wireframe: a list of Strokes whose points are [K, 3]. Goal points are placed with the same
sampler as in 2D (shapes.sample_goals: corners first, then even by arc length, merged where strokes meet),
which works unchanged on 3D polylines.

  3D families   cube, cylinder, helix, saddle_ring, stacked_rings, zigzag3d   (training)
                cone, pyramid, prism                                          (test only)
  tilted 2D     any 2D shape family or character (shapes.unit_shape / glyph_strokes) with z = 0, then placed
                with a uniformly random 3D rotation like every 3D shape
Unit size: circumradius ~1, like the 2D families.
"""

import numpy as np

from swarm.shapes import Stroke, glyph_strokes, unit_shape

TRAIN_3D = ["cube", "cylinder", "helix", "saddle_ring", "stacked_rings", "zigzag3d"]
TEST_3D = ["cone", "pyramid", "prism"]


def _ring(r: float, z: float, k: int = 120) -> np.ndarray:
    a = 2 * np.pi * np.arange(k) / k
    return np.stack([r * np.cos(a), r * np.sin(a), np.full(k, z)], -1)


def _polygon(k: int, r: float, z: float) -> np.ndarray:
    a = np.pi / 2 + 2 * np.pi * np.arange(k) / k
    return np.stack([r * np.cos(a), r * np.sin(a), np.full(k, z)], -1)


def _segment(a, b) -> Stroke:
    return Stroke(np.array([a, b], float), closed=False)


def _prism_like(base: np.ndarray, top: np.ndarray) -> list[Stroke]:
    """Closed base and top outlines joined by an edge at every base vertex."""
    return [Stroke(base, True), Stroke(top, True)] + [_segment(b, t) for b, t in zip(base, top)]


def unit_shape3d(family: str, rng: np.random.Generator) -> list[Stroke]:
    h = 0.6
    if family == "cube":                       # half-side 0.6 (circumradius ~1.04); 4 strokes would be the minimum
        s = 0.6
        sq = lambda z: np.array([[s, s, z], [-s, s, z], [-s, -s, z], [s, -s, z]], float)
        return _prism_like(sq(-s), sq(s))
    if family == "cylinder":                   # two rings + 4 vertical edges
        r = 0.7
        a = np.pi / 2 * np.arange(4)
        verts = [_segment([r * np.cos(t), r * np.sin(t), -h], [r * np.cos(t), r * np.sin(t), h]) for t in a]
        return [Stroke(_ring(r, -h), True), Stroke(_ring(r, h), True)] + verts
    if family == "helix":                      # 2 turns, radius 0.7, from z = -0.8 to 0.8
        t = np.linspace(0, 4 * np.pi, 300)
        return [Stroke(np.stack([0.7 * np.cos(t), 0.7 * np.sin(t), np.linspace(-0.8, 0.8, len(t))], -1), False)]
    if family == "saddle_ring":                # a circle bent into a saddle: z = 0.4 cos 2t
        t = 2 * np.pi * np.arange(240) / 240
        return [Stroke(np.stack([np.cos(t), np.sin(t), 0.4 * np.cos(2 * t)], -1), True)]
    if family == "stacked_rings":              # two rings, no edges between them
        return [Stroke(_ring(0.8, -0.5), True), Stroke(_ring(0.8, 0.5), True)]
    if family == "zigzag3d":                   # open polyline, 4-6 vertices: x evenly spaced, y and z random
        k = int(rng.integers(4, 7))
        return [Stroke(np.stack([np.linspace(-1, 1, k), rng.uniform(-0.6, 0.6, k), rng.uniform(-0.6, 0.6, k)], -1), False)]
    if family == "cone":                       # base ring + 4 lines to the apex
        r, apex = 0.8, np.array([0, 0, 0.8])
        a = np.pi / 2 * np.arange(4)
        return [Stroke(_ring(r, -h), True)] + [_segment([r * np.cos(t), r * np.sin(t), -h], apex) for t in a]
    if family == "pyramid":                    # square base + 4 edges to the apex
        base, apex = _polygon(4, 0.85, -h), np.array([0, 0, 0.8])
        return [Stroke(base, True)] + [_segment(b, apex) for b in base]
    if family == "prism":                      # triangular prism
        return _prism_like(_polygon(3, 0.8, -h), _polygon(3, 0.8, h))
    raise ValueError(family)


def lift(strokes: list[Stroke]) -> list[Stroke]:
    """2D strokes -> 3D strokes in the z = 0 plane."""
    return [Stroke(np.concatenate([s.pts, np.zeros((len(s.pts), 1))], 1), s.closed) for s in strokes]


def tilted_shape(family: str, rng: np.random.Generator) -> list[Stroke]:
    return lift(unit_shape(family, rng))


def tilted_char(ch: str, font: str) -> list[Stroke]:
    return lift(glyph_strokes(ch, font))


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Uniform random rotation matrix (QR of a Gaussian matrix, signs fixed, det +1)."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def transform3d(strokes: list[Stroke], scale: float, R: np.ndarray, center) -> list[Stroke]:
    return [Stroke(s.pts @ R.T * scale + np.asarray(center), s.closed) for s in strokes]
