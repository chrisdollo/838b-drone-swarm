"""Target shapes and goal-point sampling (Phase 2).

A shape is a list of strokes. A stroke is a polyline [K, 2] (numpy) with a
`closed` flag. Goal points are placed "corners first, then even": every corner
gets a point, and the remaining points are spread evenly by arc length.

Corners: vertices where the outline turns by more than `corner_deg`, plus the two
ends of every open stroke. Smooth curves (circle, ellipse) have no corners.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Stroke:
    pts: np.ndarray   # [K, 2] vertices (for closed strokes the first vertex is not repeated)
    closed: bool


# ---------------------------------------------------------------- shape families (unit size)

def _regular(k: int) -> np.ndarray:
    a = np.pi / 2 + 2 * np.pi * np.arange(k) / k
    return np.stack([np.cos(a), np.sin(a)], -1)


def _ellipse(rx: float, ry: float, k: int = 240) -> np.ndarray:
    a = 2 * np.pi * np.arange(k) / k
    return np.stack([rx * np.cos(a), ry * np.sin(a)], -1)


def _convex_polygon(rng: np.random.Generator, min_gap_deg: float = 20.0) -> np.ndarray:
    """3-6 corners on the unit circle at random angles (always convex), no two closer than min_gap_deg."""
    k = rng.integers(3, 7)
    while True:
        a = np.sort(rng.uniform(0, 2 * np.pi, k))
        gaps = np.diff(np.concatenate([a, a[:1] + 2 * np.pi]))
        if gaps.min() >= np.deg2rad(min_gap_deg):
            return np.stack([np.cos(a), np.sin(a)], -1)


def _star(k: int = 5, inner: float = 0.4) -> np.ndarray:
    """k-pointed star outline: 2k corners alternating radius 1 and `inner`."""
    a = np.pi / 2 + np.pi * np.arange(2 * k) / k
    r = np.where(np.arange(2 * k) % 2 == 0, 1.0, inner)
    return np.stack([r * np.cos(a), r * np.sin(a)], -1)


def _heart(k: int = 400) -> np.ndarray:
    """Classic parametric heart (cusp at the top, point at the bottom), scaled to half-width 1, centred."""
    t = 2 * np.pi * np.arange(k) / k
    pts = np.stack([16 * np.sin(t) ** 3, 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)], -1)
    pts -= (pts.max(0) + pts.min(0)) / 2
    return pts / np.abs(pts[:, 0]).max()


def _spiral(turns: float = 1.5, k: int = 400) -> np.ndarray:
    """Open Archimedean spiral r = theta / theta_max, from the centre out to radius 1."""
    th = np.linspace(0, 2 * np.pi * turns, k)
    r = th / th[-1]
    return np.stack([r * np.cos(th), r * np.sin(th)], -1)


def _polyline(rng: np.random.Generator) -> np.ndarray:
    """Open zig-zag of 3-5 segments: x evenly spaced from -1 to 1 (never self-crossing), y uniform in [-0.6, 0.6]."""
    k = rng.integers(3, 6) + 1
    return np.stack([np.linspace(-1, 1, k), rng.uniform(-0.6, 0.6, k)], -1)


# ---- families only in the extended test set (2026-12-12): no method was trained or tuned on them

def _plus(w: float = 0.33) -> np.ndarray:
    """Plus sign: 12 corners, arms of half-width w reaching out to 1."""
    q = np.array([[w, 1], [-w, 1], [-w, w]], float)                       # one arm + inner corner, rotated 4 times
    R = np.array([[0, -1], [1, 0]], float)
    return np.vstack([q @ np.linalg.matrix_power(R, k).T for k in range(4)])


def _arrow() -> np.ndarray:
    """Arrow pointing along +x: shaft half-width 0.2 from x = -1, head of half-width 0.6 from x = 0.2 to the tip at 1."""
    return np.array([[-1, 0.2], [0.2, 0.2], [0.2, 0.6], [1, 0], [0.2, -0.6], [0.2, -0.2], [-1, -0.2]], float)


def _crescent(r_in: float = 0.8, d: float = 0.45, k: int = 200) -> np.ndarray:
    """Unit circle minus a circle of radius r_in centred at (d, 0): outer arc, then inner arc back (two cusps)."""
    x = (d ** 2 + 1 - r_in ** 2) / (2 * d)
    y = np.sqrt(1 - x ** 2)
    a0 = np.arctan2(y, x)
    outer = np.linspace(a0, 2 * np.pi - a0, k)
    b0 = np.arctan2(y, x - d)
    inner = np.linspace(2 * np.pi - b0, b0, k)[1:-1]
    pts = np.vstack([np.stack([np.cos(outer), np.sin(outer)], -1),
                     np.stack([d + r_in * np.cos(inner), r_in * np.sin(inner)], -1)])
    pts -= (pts.max(0) + pts.min(0)) / 2
    return pts / np.abs(pts).max()


def _figure_eight(k: int = 400) -> np.ndarray:
    """Lemniscate of Gerono (x = sin t, y = sin t cos t): one closed stroke crossing itself at the centre."""
    t = 2 * np.pi * np.arange(k) / k
    return np.stack([np.sin(t), np.sin(t) * np.cos(t)], -1)


def _sine(k: int = 200) -> np.ndarray:
    """Open sine wave, 1.5 periods over x in [-1, 1], amplitude 0.4."""
    x = np.linspace(-1, 1, k)
    return np.stack([x, 0.4 * np.sin(1.5 * np.pi * (x + 1))], -1)


def _zigzag() -> np.ndarray:
    """Open regular zigzag: 8 vertices evenly spaced in x, y alternating +-0.35 (sharp, unlike the random polyline)."""
    x = np.linspace(-1, 1, 8)
    return np.stack([x, np.where(np.arange(8) % 2 == 0, 0.35, -0.35)], -1)


def _blob(rng: np.random.Generator, k: int = 240) -> np.ndarray:
    """Random smooth concave closed curve: r(theta) = 1 + sum of 3 random harmonics (2-5), scaled to max radius 1."""
    th = 2 * np.pi * np.arange(k) / k
    r = np.ones(k)
    for f in rng.choice(np.arange(2, 6), 3, replace=False):
        r += rng.uniform(0.1, 0.25) * np.cos(f * th + rng.uniform(0, 2 * np.pi))
    pts = np.stack([r * np.cos(th), r * np.sin(th)], -1)
    return pts / np.linalg.norm(pts, axis=1).max()


NEW_FAMILIES = ["heptagon", "octagon", "plus", "arrow", "crescent", "figure_eight", "sine", "zigzag",
                "two_circles", "blob"]
OPEN_FAMILIES = {"spiral", "polyline", "sine", "zigzag"}


def unit_shape(family: str, rng: np.random.Generator) -> list[Stroke]:
    """One outline of size ~1 (circumradius / radius / half-width 1). Closed except spiral, polyline, sine, zigzag;
    two_circles is two strokes."""
    if family == "two_circles":
        c = _ellipse(0.4, 0.4)
        return [Stroke(c + [-0.6, 0], closed=True), Stroke(c + [0.6, 0], closed=True)]
    if family in OPEN_FAMILIES - {"spiral", "polyline"}:
        return [Stroke(_sine() if family == "sine" else _zigzag(), closed=False)]
    new_closed = dict(heptagon=lambda: _regular(7), octagon=lambda: _regular(8), plus=_plus, arrow=_arrow,
                      crescent=_crescent, figure_eight=_figure_eight, blob=lambda: _blob(rng))
    if family in new_closed:
        return [Stroke(new_closed[family](), closed=True)]
    if family == "star":
        return [Stroke(_star(), closed=True)]
    if family == "heart":
        return [Stroke(_heart(), closed=True)]
    if family == "spiral":
        return [Stroke(_spiral(), closed=False)]
    if family == "polyline":
        return [Stroke(_polyline(rng), closed=False)]
    if family == "circle":
        pts = _ellipse(1.0, 1.0)
    elif family == "ellipse":
        pts = _ellipse(1.0, rng.uniform(0.5, 0.8))
    elif family == "square":
        pts = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], float)
    elif family == "rectangle":
        h = rng.uniform(0.5, 0.8)
        pts = np.array([[1, h], [-1, h], [-1, -h], [1, -h]], float)
    elif family == "triangle":
        pts = _regular(3)
    elif family == "pentagon":
        pts = _regular(5)
    elif family == "hexagon":
        pts = _regular(6)
    elif family == "convex_polygon":
        pts = _convex_polygon(rng)
    else:
        raise ValueError(family)
    return [Stroke(pts, closed=True)]


def transform(strokes: list[Stroke], scale: float, angle: float, center) -> list[Stroke]:
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s], [s, c]])
    return [Stroke(st.pts @ R.T * scale + np.asarray(center), st.closed) for st in strokes]


# ---------------------------------------------------------------- font glyphs (test set)

_FONTS = {}


def glyph_strokes(char: str, font: str = "futural") -> list[Stroke]:
    """Hershey single-stroke glyph, centred at the origin with half-height 1."""
    from HersheyFonts import HersheyFonts
    if font not in _FONTS:
        f = HersheyFonts()
        f.load_default_font(font)
        f.normalize_rendering(1.0)
        _FONTS[font] = f
    strokes = []
    for s in _FONTS[font].strokes_for_text(char):
        pts = np.asarray(s, float)
        keep = np.concatenate([[True], np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9])
        pts = pts[keep]
        if len(pts) < 2:
            continue
        closed = np.linalg.norm(pts[0] - pts[-1]) < 1e-6
        strokes.append(Stroke(pts[:-1] if closed else pts, closed))
    allp = np.concatenate([s.pts for s in strokes])
    lo, hi = allp.min(0), allp.max(0)
    mid, half_h = (lo + hi) / 2, (hi[1] - lo[1]) / 2
    return [Stroke((s.pts - mid) / half_h, s.closed) for s in strokes]


# ---------------------------------------------------------------- goal-point sampling

def _corner_idx(st: Stroke, corner_deg: float) -> list[int]:
    P, K = st.pts, len(st.pts)
    idx = []
    rng_ = range(K) if st.closed else range(1, K - 1)
    for i in rng_:
        a, b = P[i] - P[i - 1], P[(i + 1) % K] - P[i]
        cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
        if np.degrees(np.arccos(np.clip(cos, -1, 1))) > corner_deg:
            idx.append(i)
    if not st.closed:
        idx = sorted({0, K - 1, *idx})
    return idx


def _split(total: int, weights: np.ndarray) -> np.ndarray:
    """Largest-remainder split of `total` into integers proportional to weights."""
    if total == 0:
        return np.zeros(len(weights), int)
    raw = total * weights / weights.sum()
    n = np.floor(raw).astype(int)
    n[np.argsort(-(raw - n))[: total - n.sum()]] += 1
    return n


def _point_at(P: np.ndarray, cum: np.ndarray, s: float) -> np.ndarray:
    """Point at arc length s along polyline P with cumulative lengths cum."""
    j = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(P) - 2)
    t = (s - cum[j]) / max(cum[j + 1] - cum[j], 1e-12)
    return P[j] + t * (P[j + 1] - P[j])


def _stroke_points(st: Stroke, n: int, corners: list[int], rng: np.random.Generator) -> np.ndarray:
    P = np.vstack([st.pts, st.pts[:1]]) if st.closed else st.pts          # explicit polyline
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    L = cum[-1]
    if not corners:                                                      # smooth closed curve
        s = (rng.uniform() + np.arange(n)) / n * L
        return np.stack([_point_at(P, cum, x) for x in s])
    cs = [cum[i] for i in corners]
    pts = [P[i] for i in corners]
    # segments between consecutive corners (cyclic for closed strokes)
    ends = cs[1:] + ([cs[0] + L] if st.closed else [])
    seg = [(a, b) for a, b in zip(cs, ends)]
    extra = _split(n - len(corners), np.array([b - a for a, b in seg]))
    for (a, b), k in zip(seg, extra):
        for j in range(1, k + 1):
            pts.append(_point_at(P, cum, (a + (b - a) * j / (k + 1)) % L if st.closed else a + (b - a) * j / (k + 1)))
    return np.stack(pts)


def _merge_close(pts: np.ndarray, min_dist: float) -> np.ndarray:
    """Drop points closer than min_dist to an earlier point (corners come first, so they are kept)."""
    keep = []
    for p in pts:
        if all(np.linalg.norm(p - q) >= min_dist for q in keep):
            keep.append(p)
    return np.stack(keep)


def sample_goals(strokes: list[Stroke], n: int, rng: np.random.Generator,
                 corner_deg: float = 45.0, min_per_stroke: int = 1, min_dist: float = 0.0) -> np.ndarray | None:
    """n goal points, corners first then even, no two closer than min_dist.

    Strokes that meet (e.g. the corner of an "E") would put two goals on the same spot; those
    are merged, and the sampler retries with more points until exactly n distinct goals remain.
    None if the shape can't be drawn with n points (more corners than n, a stroke would get fewer
    than min_per_stroke points, or no point count gives exactly n distinct goals)."""
    for n_try in range(n, n + 12):
        state = rng.bit_generator.state
        g = _sample_goals_once(strokes, n_try, rng, corner_deg, min_per_stroke)
        if g is None:
            return None
        if min_dist > 0:
            g = _merge_close(g, min_dist)
        if len(g) == n:
            return g
        if len(g) > n:
            return None
        rng.bit_generator.state = state      # same random offsets on the retry
    return None


def _sample_goals_once(strokes, n, rng, corner_deg, min_per_stroke):
    corners = [_corner_idx(st, corner_deg) for st in strokes]
    lengths = np.array([np.linalg.norm(np.diff(np.vstack([s.pts, s.pts[:1]]) if s.closed else s.pts, axis=0), axis=1).sum()
                        for s in strokes])
    n_corner = np.array([len(c) for c in corners])
    if n_corner.sum() > n:
        return None
    per = n_corner + _split(n - n_corner.sum(), lengths)
    if (per < min_per_stroke).any():
        return None
    return np.concatenate([_stroke_points(st, k, c, rng) for st, k, c in zip(strokes, per, corners)])
