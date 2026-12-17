// Phase 9 depth-camera policy E2 (docs/phase9.md): forward depth camera, heading-frame observation with present
// flags, Back to Newton's CNN + GRU. Ports swarm/phase9.py (camera_dirs, render_depth, observe9, update_yaw,
// initial_yaw, DepthPolicy) and swarm/obstacles.py (sample_obstacles, surface_distance, ray hits).
// Weights come from demo/assets/policy_3d_e2.json (scripts/export_demo.py --e2), as base64 float32.
//
// Obstacles: { c: [x, y, z], r, kind, hh } with kind 0 = sphere, 1 = vertical cylinder. A cylinder with a half-length
// hh is a floating pillar with flat ends from c[2] - hh to c[2] + hh (demo only); without hh it is infinite, as in
// training (swarm/obstacles.py), and c[2] is unused.

export const SPHERE = 0, CYLINDER = 1;
const EPS = 1e-9;

// configs/default.yaml (phase9, metrics) as used for E2; check.mjs compares them with policy_3d_e2.json
export const HEADING = { yaw_rate: 6.0, yaw_min_speed: 0.1 };
export const OBSTACLES = { n_max: 12, radius_range: [0.1, 0.5], place_jitter: 0.2, place_tries: 30,
  start_clearance: 0.15, goal_clearance: 0.3, contact_radius: 0.05 };
// demo only: pillars float in the air with a random length (decided 2026-12-17); training's pillars were infinite
export const PILLAR_LENGTH = [0.5, 2.0];   // m

// ---------------------------------------------------------------- weights

function decode(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

/** Decode the weights once (cached on the policy object) and precompute the camera rays. */
export function prepareE2(policy) {
  if (policy._w) return policy;
  const w = {};
  for (const [k, v] of Object.entries(policy.weights)) w[k] = decode(v.data);
  policy._w = w;
  policy._dirs = cameraDirs(policy.camera);
  return policy;
}

// ---------------------------------------------------------------- camera

/** Ray directions in the heading frame (x forward, y left, z up), row-major from the top-left pixel, forward
 *  component 1 before the pitch (so the hit parameter is z-depth), pitched up by cam_pitch_deg. */
export function cameraDirs(cam) {
  const { img_w: W, img_h: H, fov_x_half_tan: tx } = cam;
  const ty = (tx * H) / W, th = (cam.cam_pitch_deg * Math.PI) / 180;
  const out = new Float64Array(W * H * 3);
  for (let r = 0; r < H; r++) for (let q = 0; q < W; q++) {
    const u = ((2 * (q + 0.5)) / W - 1) * tx, v = ((2 * (r + 0.5)) / H - 1) * ty;
    const x = 1, y = -u, z = -v, k = 3 * (r * W + q);
    out[k] = Math.cos(th) * x - Math.sin(th) * z;
    out[k + 1] = y;
    out[k + 2] = Math.sin(th) * x + Math.cos(th) * z;
  }
  return out;
}

// first positive hit of o + t d on a sphere (centre c, radius r) in `n` dimensions; 0 if o is inside
function sphereT(ox, oy, oz, dx, dy, dz, cx, cy, cz, r, n) {
  const ocx = ox - cx, ocy = oy - cy, ocz = n === 3 ? oz - cz : 0;
  const a = dx * dx + dy * dy + (n === 3 ? dz * dz : 0);
  const cc = ocx * ocx + ocy * ocy + ocz * ocz - r * r;
  if (cc < 0) return 0;
  if (a <= EPS) return Infinity;
  const b = dx * ocx + dy * ocy + (n === 3 ? dz * ocz : 0);
  const disc = b * b - a * cc;
  if (disc <= 0) return Infinity;
  const t = (-b - Math.sqrt(disc)) / a;
  return t > 0 ? t : Infinity;
}

// first positive hit of o + t d on a finite vertical cylinder with flat ends (side or end discs); 0 if o is inside
export function pillarT(ox, oy, oz, dx, dy, dz, ob) {
  const [cx, cy, cz] = ob.c, r = ob.r, lo = cz - ob.hh, hi = cz + ob.hh;
  const ex = ox - cx, ey = oy - cy;
  if (ex * ex + ey * ey < r * r && oz > lo && oz < hi) return 0;
  let t = Infinity;
  const a = dx * dx + dy * dy;
  if (a > EPS) {                                   // side: the circle in xy, then the hit must lie between the ends
    const b = dx * ex + dy * ey, cc = ex * ex + ey * ey - r * r, disc = b * b - a * cc;
    if (disc > 0) {
      const ts = (-b - Math.sqrt(disc)) / a;
      if (ts > 0) { const z = oz + ts * dz; if (z >= lo && z <= hi) t = ts; }
    }
  }
  if (Math.abs(dz) > EPS) for (const zc of [lo, hi]) {      // end discs
    const tc = (zc - oz) / dz;
    if (tc > 0 && tc < t) {
      const x = ex + tc * dx, y = ey + tc * dy;
      if (x * x + y * y <= r * r) t = tc;
    }
  }
  return t;
}

/** Depth image of drone i: [H / pool * W / pool] values 3 / depth - 0.6 after max-pooling (noise off, as in the
 *  Phase 9 evaluation). Sees the obstacles and the other drones in `pos` (ellipsoids). */
export function renderDepth(policy, pos, yaw, i, obst) {
  const cam = policy.camera, dirs = policy._dirs;
  const { img_w: W, img_h: H, pool: P, depth_min: dMin, depth_max: dMax, drone_r_xy: rxy } = cam;
  const k = rxy / cam.drone_r_z;
  const c = Math.cos(yaw[i]), s = Math.sin(yaw[i]);
  const [ox, oy, oz] = pos[i];
  const h = H / P, w = W / P, img = new Float32Array(h * w).fill(-Infinity);
  for (let r = 0; r < H; r++) for (let q = 0; q < W; q++) {
    const j = 3 * (r * W + q);
    const hx = dirs[j], hy = dirs[j + 1], dz = dirs[j + 2];
    const dx = c * hx - s * hy, dy = s * hx + c * hy;
    let t = Infinity;
    for (const ob of obst) {
      const tt = ob.kind === CYLINDER
        ? (ob.hh === undefined ? sphereT(ox, oy, 0, dx, dy, 0, ob.c[0], ob.c[1], 0, ob.r, 2) : pillarT(ox, oy, oz, dx, dy, dz, ob))
        : sphereT(ox, oy, oz, dx, dy, dz, ob.c[0], ob.c[1], ob.c[2], ob.r, 3);
      if (tt < t) t = tt;
    }
    for (let m = 0; m < pos.length; m++) {
      if (m === i) continue;
      const p = pos[m];
      const tt = sphereT(ox, oy, k * oz, dx, dy, k * dz, p[0], p[1], k * p[2], rxy, 3);
      if (tt < t) t = tt;
    }
    const depth = Math.min(Math.max(t, dMin), dMax);
    const x = 3 / depth - 0.6, cell = Math.floor(r / P) * w + Math.floor(q / P);
    if (x > img[cell]) img[cell] = x;
  }
  return img;
}

// ---------------------------------------------------------------- observation

const toHeading = (v, c, s) => [c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]];

/** observe9 with present flags (188 numbers per drone, heading frame): own velocity; 15 nearest live drones
 *  (offset, velocity difference, present); 16 nearest goals (offset), their taken flags, their present flags. */
export function observe9(policy, pos, vel, yaw, goals) {
  const N = pos.length, M = goals.length, { k_neighbors: kNb, k_goals: kG, taken_radius: tr } = policy;
  const out = [];
  for (let i = 0; i < N; i++) {
    const c = Math.cos(yaw[i]), s = Math.sin(yaw[i]), p = pos[i];
    const o = toHeading(vel[i], c, s);
    const others = [];
    for (let j = 0; j < N; j++) if (j !== i) {
      const dp = [pos[j][0] - p[0], pos[j][1] - p[1], pos[j][2] - p[2]];
      others.push({ j, dp, d2: dp[0] ** 2 + dp[1] ** 2 + dp[2] ** 2 });
    }
    others.sort((a, b) => a.d2 - b.d2);
    for (let q = 0; q < kNb; q++) {
      const nb = others[q];
      if (!nb) { o.push(0, 0, 0, 0, 0, 0, 0); continue; }
      const dv = [vel[nb.j][0] - vel[i][0], vel[nb.j][1] - vel[i][1], vel[nb.j][2] - vel[i][2]];
      o.push(...toHeading(nb.dp, c, s), ...toHeading(dv, c, s), 1);
    }
    const gs = goals.map((g, m) => {
      const dg = [g[0] - p[0], g[1] - p[1], g[2] - p[2]];
      return { m, dg, d: Math.hypot(...dg) };
    }).sort((a, b) => a.d - b.d);
    const offs = [], taken = [], pres = [];
    for (let q = 0; q < kG; q++) {
      const g = gs[q];
      if (!g || q >= M) { offs.push(0, 0, 0); taken.push(0); pres.push(0); continue; }
      let t = 0;
      for (let j = 0; j < N && !t; j++) {
        if (j === i) continue;
        const gp = goals[g.m];
        if (Math.hypot(gp[0] - pos[j][0], gp[1] - pos[j][1], gp[2] - pos[j][2]) < tr) t = 1;
      }
      offs.push(...toHeading(g.dg, c, s)); taken.push(t); pres.push(1);
    }
    o.push(...offs, ...taken, ...pres);
    out.push(o);
  }
  return out;
}

// ---------------------------------------------------------------- network

const leaky = (x, a) => (x > 0 ? x : a * x);
const sigmoid = (x) => 1 / (1 + Math.exp(-x));

// valid convolution, no bias, LeakyReLU; x [Ci][H][W] flat -> [Co][Ho][Wo] flat
function conv(x, Ci, H, W, Wt, Co, K, S, a) {
  const Ho = Math.floor((H - K) / S) + 1, Wo = Math.floor((W - K) / S) + 1;
  const y = new Float32Array(Co * Ho * Wo);
  for (let co = 0; co < Co; co++) for (let r = 0; r < Ho; r++) for (let q = 0; q < Wo; q++) {
    let sum = 0;
    for (let ci = 0; ci < Ci; ci++) {
      const wb = ((co * Ci + ci) * K) * K, xb = ci * H * W;
      for (let kr = 0; kr < K; kr++) {
        const xr = xb + (r * S + kr) * W + q * S, wr = wb + kr * K;
        for (let kq = 0; kq < K; kq++) sum += Wt[wr + kq] * x[xr + kq];
      }
    }
    y[(co * Ho + r) * Wo + q] = leaky(sum, a);
  }
  return { y, H: Ho, W: Wo };
}

// y = W x (+ b), W [rows][cols] flat
function matvec(Wt, x, rows, b, into) {
  const cols = x.length, y = into || new Float64Array(rows);
  for (let r = 0; r < rows; r++) {
    let s = b ? b[r] : 0;
    const o = r * cols;
    for (let c = 0; c < cols; c++) s += Wt[o + c] * x[c];
    y[r] = into ? y[r] + s : s;
  }
  return y;
}

/** One network step for one drone: image, observation, hidden state -> (heading-frame acceleration, new hidden). */
export function forwardE2(policy, img, obs, h) {
  const w = policy._w, a = policy.leaky, Hd = policy.hidden;
  const cam = policy.camera, ih = cam.img_h / cam.pool, iw = cam.img_w / cam.pool;
  let z = conv(img, 1, ih, iw, w["cnn.0.weight"], 32, 2, 2, a);
  z = conv(z.y, 32, z.H, z.W, w["cnn.2.weight"], 64, 3, 1, a);
  z = conv(z.y, 64, z.H, z.W, w["cnn.4.weight"], 128, 3, 1, a);
  const x = matvec(w["v_proj.weight"], obs, Hd, w["v_proj.bias"]);
  matvec(w["img_fc.weight"], z.y, Hd, null, x);
  for (let k = 0; k < Hd; k++) x[k] = leaky(x[k], a);
  const gi = matvec(w["gru.weight_ih"], x, 3 * Hd, w["gru.bias_ih"]);
  const gh = matvec(w["gru.weight_hh"], h, 3 * Hd, w["gru.bias_hh"]);
  const hn = new Float64Array(Hd), ha = new Float64Array(Hd);
  for (let k = 0; k < Hd; k++) {
    const r = sigmoid(gi[k] + gh[k]), u = sigmoid(gi[Hd + k] + gh[Hd + k]);
    const n = Math.tanh(gi[2 * Hd + k] + r * gh[2 * Hd + k]);
    hn[k] = (1 - u) * n + u * h[k];
    ha[k] = leaky(hn[k], a);
  }
  const out = matvec(w["fc.weight"], ha, 3);
  return { acc: Array.from(out, (v) => policy.a_max * Math.tanh(v)), h: hn };
}

// ---------------------------------------------------------------- batched network (all drones at once)
// The same computation as forwardE2, arranged so every weight row is read once per step instead of once per drone
// (the weights are ~2 MB; per drone they don't stay in cache). Convolutions become matrix products (im2col).

// out[b * rows + r] (+)= W[r] . X[b] (+ bias[r]); X [nb][cols], W [rows][cols], all flat
function dense(W, rows, cols, X, nb, bias, out, acc = false) {
  const c4 = cols - (cols % 4), r4 = rows - (rows % 4);
  // four weight rows at a time share each load of X
  for (let r = 0; r < r4; r += 4) {
    const w0 = r * cols, w1 = w0 + cols, w2 = w1 + cols, w3 = w2 + cols;
    for (let b = 0; b < nb; b++) {
      const xo = b * cols;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (let c = 0; c < cols; c++) {
        const xv = X[xo + c];
        s0 += W[w0 + c] * xv; s1 += W[w1 + c] * xv; s2 += W[w2 + c] * xv; s3 += W[w3 + c] * xv;
      }
      const k = b * rows + r;
      if (bias) { s0 += bias[r]; s1 += bias[r + 1]; s2 += bias[r + 2]; s3 += bias[r + 3]; }
      if (acc) { out[k] += s0; out[k + 1] += s1; out[k + 2] += s2; out[k + 3] += s3; }
      else { out[k] = s0; out[k + 1] = s1; out[k + 2] = s2; out[k + 3] = s3; }
    }
  }
  for (let r = r4; r < rows; r++) {
    const wo = r * cols, b0 = bias ? bias[r] : 0;
    for (let b = 0; b < nb; b++) {
      const xo = b * cols;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0, c = 0;
      for (; c < c4; c += 4) {
        s0 += W[wo + c] * X[xo + c]; s1 += W[wo + c + 1] * X[xo + c + 1];
        s2 += W[wo + c + 2] * X[xo + c + 2]; s3 += W[wo + c + 3] * X[xo + c + 3];
      }
      for (; c < cols; c++) s0 += W[wo + c] * X[xo + c];
      const s = s0 + s1 + s2 + s3 + b0, k = b * rows + r;
      out[k] = acc ? out[k] + s : s;
    }
  }
  return out;
}

// x [nb][Ci][H][W] -> patches [nb * Ho * Wo][Ci * K * K] (the weight layout [Co][Ci][K][K])
function im2col(x, nb, Ci, H, W, K, S) {
  const Ho = Math.floor((H - K) / S) + 1, Wo = Math.floor((W - K) / S) + 1, L = Ci * K * K;
  const out = new Float32Array(nb * Ho * Wo * L);
  let o = 0;
  for (let b = 0; b < nb; b++) for (let r = 0; r < Ho; r++) for (let q = 0; q < Wo; q++)
    for (let ci = 0; ci < Ci; ci++) {
      const xb = ((b * Ci + ci) * H + r * S) * W + q * S;
      for (let kr = 0; kr < K; kr++) for (let kq = 0; kq < K; kq++) out[o++] = x[xb + kr * W + kq];
    }
  return { p: out, Ho, Wo, L };
}

// conv layer for nb images: returns [nb][Co][Ho][Wo] after LeakyReLU
function convBatch(x, nb, Ci, H, W, Wt, Co, K, S, a) {
  const { p, Ho, Wo, L } = im2col(x, nb, Ci, H, W, K, S);
  const P = Ho * Wo, y = dense(Wt, Co, L, p, nb * P, null, new Float32Array(nb * P * Co));  // [nb*P][Co]
  const out = new Float32Array(nb * Co * P);
  for (let b = 0; b < nb; b++) for (let q = 0; q < P; q++) for (let co = 0; co < Co; co++)
    out[(b * Co + co) * P + q] = leaky(y[(b * P + q) * Co + co], a);
  return { y: out, H: Ho, W: Wo };
}

// image features (img_fc of the CNN output) for nb images -> [nb][hidden]
function imageFeatures(policy, imgs, nb) {
  const w = policy._w, a = policy.leaky, Hd = policy.hidden, cam = policy.camera;
  const ih = cam.img_h / cam.pool, iw = cam.img_w / cam.pool;
  let z = convBatch(imgs, nb, 1, ih, iw, w["cnn.0.weight"], 32, 2, 2, a);
  z = convBatch(z.y, nb, 32, z.H, z.W, w["cnn.2.weight"], 64, 3, 1, a);
  z = convBatch(z.y, nb, 64, z.H, z.W, w["cnn.4.weight"], 128, 3, 1, a);
  return dense(w["img_fc.weight"], Hd, 128 * z.H * z.W, z.y, nb, null, new Float32Array(nb * Hd));
}

/** forwardE2 for every drone at once: imgs [n][pixels], obs [n][188], hs [n] -> { acc [n][3], h [n] }. Images
 *  with nothing in view (every pixel at the far value) share one cached CNN result. */
export function forwardE2Batch(policy, imgs, obs, hs) {
  const w = policy._w, a = policy.leaky, Hd = policy.hidden, n = imgs.length, px = imgs[0].length;
  const far = 3 / policy.camera.depth_max - 0.6;
  if (!policy._emptyFeat) policy._emptyFeat = imageFeatures(policy, new Float32Array(px).fill(far), 1);
  const busy = [];
  imgs.forEach((im, i) => { if (im.some((v) => v !== far)) busy.push(i); });
  const feat = new Float32Array(n * Hd);
  for (let i = 0; i < n; i++) feat.set(policy._emptyFeat, i * Hd);
  if (busy.length) {
    const X = new Float32Array(busy.length * px);
    busy.forEach((i, k) => X.set(imgs[i], k * px));
    const f = imageFeatures(policy, X, busy.length);
    busy.forEach((i, k) => feat.set(f.subarray(k * Hd, (k + 1) * Hd), i * Hd));
  }
  const O = new Float32Array(n * obs[0].length);
  obs.forEach((o, i) => O.set(o, i * o.length));
  const x = dense(w["v_proj.weight"], Hd, obs[0].length, O, n, w["v_proj.bias"], feat, true);
  for (let k = 0; k < x.length; k++) x[k] = leaky(x[k], a);
  const Hm = new Float32Array(n * Hd);
  hs.forEach((h, i) => Hm.set(h, i * Hd));
  const gi = dense(w["gru.weight_ih"], 3 * Hd, Hd, x, n, w["gru.bias_ih"], new Float32Array(n * 3 * Hd));
  const gh = dense(w["gru.weight_hh"], 3 * Hd, Hd, Hm, n, w["gru.bias_hh"], new Float32Array(n * 3 * Hd));
  const hn = [], ha = new Float32Array(n * Hd);
  for (let i = 0; i < n; i++) {
    const h = new Float64Array(Hd), o = i * 3 * Hd;
    for (let k = 0; k < Hd; k++) {
      const r = sigmoid(gi[o + k] + gh[o + k]), u = sigmoid(gi[o + Hd + k] + gh[o + Hd + k]);
      const nn = Math.tanh(gi[o + 2 * Hd + k] + r * gh[o + 2 * Hd + k]);
      h[k] = (1 - u) * nn + u * hs[i][k];
      ha[i * Hd + k] = leaky(h[k], a);
    }
    hn.push(h);
  }
  const out = dense(w["fc.weight"], 3, Hd, ha, n, null, new Float32Array(n * 3));
  const acc = [];
  for (let i = 0; i < n; i++) acc.push([0, 1, 2].map((k) => policy.a_max * Math.tanh(out[i * 3 + k])));
  return { acc, h: hn };
}

/** Commands for every live drone (world frame) and the new hidden states. */
export function actE2(policy, pos, vel, yaw, hs, goals, obst) {
  prepareE2(policy);
  const obs = observe9(policy, pos, vel, yaw, goals);
  const imgs = pos.map((_, i) => renderDepth(policy, pos, yaw, i, obst));
  const { acc, h } = forwardE2Batch(policy, imgs, obs, hs);
  const cmd = acc.map((a, i) => {
    const c = Math.cos(yaw[i]), s = Math.sin(yaw[i]);
    return [c * a[0] - s * a[1], s * a[0] + c * a[1], a[2]];
  });
  return { cmd, hs: h };
}

export const zeroHidden = (policy) => new Float64Array(policy.hidden);

// ---------------------------------------------------------------- heading

/** Heading turns toward the horizontal velocity (first-order lag), held below yaw_min_speed. */
export function updateYaw(yaw, v, dt, hd) {
  if (Math.hypot(v[0], v[1]) <= hd.yaw_min_speed) return yaw;
  const target = Math.atan2(v[1], v[0]);
  let err = (target - yaw + Math.PI) % (2 * Math.PI);
  if (err < 0) err += 2 * Math.PI;
  err -= Math.PI;
  return yaw + (1 - Math.exp(-hd.yaw_rate * dt)) * err;
}

/** Facing the horizontal direction to the centroid of the goals. */
export function yawToward(p, goals) {
  const n = goals.length;
  const cx = goals.reduce((s, g) => s + g[0], 0) / n, cy = goals.reduce((s, g) => s + g[1], 0) / n;
  return Math.atan2(cy - p[1], cx - p[0]);
}

// ---------------------------------------------------------------- obstacles

/** Distance from p to the nearest obstacle surface (negative inside; Infinity without obstacles). */
export function surfaceDistance(p, obst) {
  let d = Infinity;
  for (const ob of obst) {
    const dx = p[0] - ob.c[0], dy = p[1] - ob.c[1];
    if (ob.kind !== CYLINDER) d = Math.min(d, Math.hypot(dx, dy, p[2] - ob.c[2]) - ob.r);
    else if (ob.hh === undefined) d = Math.min(d, Math.hypot(dx, dy) - ob.r);
    else {                                         // finite pillar: signed distance to a capped cylinder
      const qr = Math.hypot(dx, dy) - ob.r, qz = Math.abs(p[2] - ob.c[2]) - ob.hh;
      d = Math.min(d, Math.hypot(Math.max(qr, 0), Math.max(qz, 0)) + Math.min(Math.max(qr, qz), 0));
    }
  }
  return d;
}

function gauss(rand) {
  const u = 1 - rand(), v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** sample_obstacles (data version 2, kind drawn once per obstacle), always with obstacles (1..n_max): each is
 *  placed on a random start-to-goal segment (fraction 0.2-0.8) plus jitter, clear of every start and goal.
 *  Demo change: a pillar floats, with a random length PILLAR_LENGTH centred on that point (training: infinite). */
export function sampleObstacles(starts, goals, cfg, rand = Math.random) {
  const out = [];
  const k = 1 + Math.floor(rand() * cfg.n_max);
  const [r0, r1] = cfg.radius_range;
  for (let n = 0; n < k; n++) {
    const kind = rand() < 0.5 ? CYLINDER : SPHERE;
    for (let t = 0; t < cfg.place_tries; t++) {
      const r = r0 + rand() * (r1 - r0);
      const s = starts[Math.floor(rand() * starts.length)], g = goals[Math.floor(rand() * goals.length)];
      const f = 0.2 + 0.6 * rand();
      const c = s.map((x, i) => x + f * (g[i] - x) + cfg.place_jitter * gauss(rand));
      const ob = kind === CYLINDER
        ? { c, r, kind, hh: (PILLAR_LENGTH[0] + rand() * (PILLAR_LENGTH[1] - PILLAR_LENGTH[0])) / 2 } : { c, r, kind };
      if (starts.every((p) => surfaceDistance(p, [ob]) >= cfg.start_clearance)
          && goals.every((p) => surfaceDistance(p, [ob]) >= cfg.goal_clearance)) { out.push(ob); break; }
    }
  }
  return out;
}
