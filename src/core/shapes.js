// Goal-point sampling, ported from swarm/shapes.py ("corners first, then even"), plus helpers that
// turn a free-hand drawing into strokes the policy can fly (simplify, close, fit to the training size).
// A stroke is { pts: [[x, y], ...], closed: bool } (closed: the first point is not repeated); the sampler
// also works on 3D strokes ([x, y, z] points), as in Phase 7.

const norm = (a) => Math.sqrt(a.reduce((s, x) => s + x * x, 0));   // as numpy's norm (ties between equal edges then break alike)
const sub = (a, b) => a.map((x, k) => x - b[k]);
const dot = (a, b) => a.reduce((s, x, k) => s + x * b[k], 0);

function cornerIdx(st, cornerDeg) {
  const P = st.pts, K = P.length;
  const idx = [];
  const lo = st.closed ? 0 : 1, hi = st.closed ? K : K - 1;
  for (let i = lo; i < hi; i++) {
    const a = sub(P[i], P[(i - 1 + K) % K]), b = sub(P[(i + 1) % K], P[i]);
    const cos = dot(a, b) / (norm(a) * norm(b));
    if ((Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI > cornerDeg) idx.push(i);
  }
  if (!st.closed) return [...new Set([0, K - 1, ...idx])].sort((x, y) => x - y);
  return idx;
}

/** Largest-remainder split of `total` into integers proportional to weights. */
function split(total, w) {
  if (total === 0) return w.map(() => 0);
  const sum = w.reduce((a, b) => a + b, 0);
  const raw = w.map((x) => (total * x) / sum);
  const n = raw.map(Math.floor);
  let left = total - n.reduce((a, b) => a + b, 0);
  const order = raw.map((r, i) => [-(r - n[i]), i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  for (let k = 0; k < left; k++) n[order[k][1]] += 1;
  return n;
}

function polyline(st) {
  const P = st.closed ? [...st.pts, st.pts[0]] : st.pts;
  const cum = [0];
  for (let i = 1; i < P.length; i++) cum.push(cum[i - 1] + norm(sub(P[i], P[i - 1])));
  return { P, cum, L: cum[cum.length - 1] };
}

function pointAt(P, cum, s) {
  let j = 0;                                         // searchsorted(cum, s, 'right') - 1, clipped
  while (j + 1 < cum.length && cum[j + 1] <= s) j++;
  j = Math.max(0, Math.min(j, P.length - 2));
  const t = (s - cum[j]) / Math.max(cum[j + 1] - cum[j], 1e-12);
  return P[j].map((x, k) => x + t * (P[j + 1][k] - x));
}

function strokePoints(st, n, corners, u) {
  const { P, cum, L } = polyline(st);
  if (!corners.length) {                             // smooth closed curve: even, random phase u
    return Array.from({ length: n }, (_, k) => pointAt(P, cum, ((u + k) / n) * L));
  }
  const cs = corners.map((i) => cum[i]);
  const pts = corners.map((i) => P[i]);
  const ends = cs.slice(1).concat(st.closed ? [cs[0] + L] : []);
  const seg = ends.map((b, k) => [cs[k], b]);
  const extra = split(n - corners.length, seg.map(([a, b]) => b - a));
  seg.forEach(([a, b], k) => {
    for (let j = 1; j <= extra[k]; j++) {
      const s = a + ((b - a) * j) / (extra[k] + 1);
      pts.push(pointAt(P, cum, st.closed ? s % L : s));
    }
  });
  return pts;
}

function sampleOnce(strokes, n, cornerDeg, minPerStroke, u) {
  const corners = strokes.map((s) => cornerIdx(s, cornerDeg));
  const lengths = strokes.map((s) => polyline(s).L);
  const nc = corners.map((c) => c.length);
  const total = nc.reduce((a, b) => a + b, 0);
  if (total > n) return null;
  const extra = split(n - total, lengths);
  const per = nc.map((c, i) => c + extra[i]);
  if (per.some((k) => k < minPerStroke)) return null;
  return strokes.flatMap((s, i) => strokePoints(s, per[i], corners[i], u));
}

function mergeClose(pts, minDist) {
  const keep = [];
  for (const p of pts) if (keep.every((q) => norm(sub(p, q)) >= minDist)) keep.push(p);
  return keep;
}

/** n goal points, corners first then even, no two closer than minDist; null if impossible. */
export function sampleGoals(strokes, n, { cornerDeg = 45, minPerStroke = 1, minDist = 0.15, u = Math.random() } = {}) {
  for (let nTry = n; nTry < n + 12; nTry++) {
    let g = sampleOnce(strokes, nTry, cornerDeg, minPerStroke, u);
    if (!g) return null;
    if (minDist > 0) g = mergeClose(g, minDist);
    if (g.length === n) return g;
    if (g.length > n) return null;
  }
  return null;
}

/** Demo only (not in swarm/shapes.py): keep n of the goals, evenly spread, by repeatedly dropping the goal closest
 *  to another (the later one of the pair). For shapes the sampler can't draw with exactly n points: the cube's
 *  edge strokes share corners, so after merging only 16 works. */
export function thinGoals(goals, n) {
  const g = goals.map((p) => [...p]);
  while (g.length > n) {
    let worst = -1, best = Infinity;
    for (let i = 0; i < g.length; i++) for (let j = 0; j < i; j++) {
      const d = norm(sub(g[i], g[j]));
      if (d < best) { best = d; worst = i; }
    }
    g.splice(worst, 1);
  }
  return g;
}

/** Scale, rotate (radians) and move strokes (as swarm.shapes.transform). */
export function transform(strokes, scale, angle = 0, center = [0, 0]) {
  const c = Math.cos(angle), s = Math.sin(angle);
  return strokes.map((st) => ({
    closed: st.closed,
    pts: st.pts.map(([x, y]) => [(c * x - s * y) * scale + center[0], (s * x + c * y) * scale + center[1]]),
  }));
}

// ---------------------------------------------------------------- free-hand drawings

/** Ramer-Douglas-Peucker simplification of a polyline. */
export function simplify(pts, eps) {
  if (pts.length < 3) return pts.slice();
  const [a, b] = [pts[0], pts[pts.length - 1]];
  const ab = sub(b, a), L = norm(ab) || 1e-12;
  let iMax = 0, dMax = 0;
  for (let i = 1; i < pts.length - 1; i++) {
    const ap = sub(pts[i], a);
    const d = norm(ab) > 1e-9 ? Math.abs(ab[0] * ap[1] - ab[1] * ap[0]) / L : norm(ap);
    if (d > dMax) { dMax = d; iMax = i; }
  }
  if (dMax <= eps) return [a, b];
  return simplify(pts.slice(0, iMax + 1), eps).slice(0, -1).concat(simplify(pts.slice(iMax), eps));
}

/**
 * Turn raw drawn strokes (arrays of points, metres) into flyable strokes: drop tiny strokes, simplify,
 * close loops whose ends meet, and fit the whole drawing to the training range (half-size 1-2 m, centre
 * within +-0.5 m). Returns { strokes, goals } or null if it can't hold n goals.
 */
export function drawingToGoals(raw, n, opts) {
  const { sizeRange = [1, 2], centerJitter = 0.5, cornerDeg = 45, minDist = 0.15 } = opts || {};
  let strokes = raw.filter((s) => s.length >= 2 && pathLength(s) > 0.15).map((s) => s.map((p) => [...p]));
  if (!strokes.length) return null;
  const all = strokes.flat();
  const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  const lo = [Math.min(...xs), Math.min(...ys)], hi = [Math.max(...xs), Math.max(...ys)];
  const half = Math.max(hi[0] - lo[0], hi[1] - lo[1]) / 2 || 1;
  const mid = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2];
  const scale = Math.min(Math.max(half, sizeRange[0]), sizeRange[1]) / half;
  const clamp = (x) => Math.max(-centerJitter, Math.min(centerJitter, x));
  const c = [clamp(mid[0]), clamp(mid[1])];
  strokes = strokes.map((s) => s.map(([x, y]) => [(x - mid[0]) * scale + c[0], (y - mid[1]) * scale + c[1]]));
  // simplify more and more until the corners fit into n points
  for (const eps of [0.04, 0.07, 0.1, 0.15, 0.22, 0.3]) {
    const st = strokes.map((s) => {
      const closed = s.length > 3 && norm(sub(s[0], s[s.length - 1])) < 0.3 && pathLength(s) > 1.0;
      let p = simplify(s, eps);
      if (closed && p.length > 2) p = p.slice(0, -1);
      return { pts: p, closed: closed && p.length > 2 };
    }).filter((s) => s.pts.length >= 2);
    const goals = sampleGoals(st, n, { cornerDeg, minPerStroke: st.length > 1 ? 2 : 1, minDist });
    if (goals) return { strokes: st, goals };
  }
  return null;
}

function pathLength(s) {
  let L = 0;
  for (let i = 1; i < s.length; i++) L += norm(sub(s[i], s[i - 1]));
  return L;
}
