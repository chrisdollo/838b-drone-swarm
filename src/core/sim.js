// Point-mass simulator, the same as swarm/sim.py (Phase 1): per step dt,
//   a = u * min(1, a_max / |u|)      command capped at length a_max
//   v += dt * a;  p += dt * v        semi-implicit Euler
// Positions and velocities are arrays of [x, y] or [x, y, z] (metres, m/s), one per live drone.

export function capMagnitude(u, aMax) {
  const n = Math.sqrt(u.reduce((s, x) => s + x * x, 0) + 1e-12);
  const s = Math.min(1, aMax / n);
  return u.map((x) => x * s);
}

/** Advance every drone one step in place; returns the applied (capped) accelerations. */
export function step(pos, vel, commands, dt, aMax) {
  const acc = commands.map((u) => capMagnitude(u, aMax));
  for (let i = 0; i < pos.length; i++) {
    for (let k = 0; k < pos[i].length; k++) {
      vel[i][k] += dt * acc[i][k];
      pos[i][k] += dt * vel[i][k];
    }
  }
  return acc;
}

export const dist = (a, b) => Math.sqrt(a.reduce((s, x, k) => s + (x - b[k]) ** 2, 0));

/** n start points uniform in [-half, half]^dim, at least dMin apart (rejection sampling, as in training). */
export function sampleStarts(n, half = 2.0, dMin = 0.15, rand = Math.random, dim = 2) {
  const pts = [];
  while (pts.length < n) {
    const p = Array.from({ length: dim }, () => (rand() * 2 - 1) * half);
    if (pts.every((q) => dist(p, q) >= dMin)) pts.push(p);
  }
  return pts;
}

// ---------------------------------------------------------------- realistic effects (Phase 8, swarm/realsim.py)
// Lag: 1/15 s delay, then an exponential moving average (lambda 12 /s) on the commanded acceleration (Back to
// Newton's Laws). Drag: a = -theta1 |v| v - theta2 v (paper's form; theta2 = Crazyflie's 0.46 /s). Gravity: the
// thrust acceleration a + g z is capped at 1.49 g (Crazyflie). Physics steps at 1/60 s; the world is 3D (a 2D
// drone keeps its height offset in act.z, act.vz). Lag acts on the command only: filtering the constant g as well
// would change nothing.
export const EFFECTS = { delay: 1 / 15, lam: 12, theta1: 0.05, theta2: 0.46, g: 9.81, thrustWeight: 1.49, sub: 1 / 60 };

/** Per-drone actuator state for stepReal. */
export const newActuator = () => ({ uHat: [0, 0, 0], queue: [], z: 0, vz: 0 });

/** Advance every drone one policy step (dt) with the effects in `on` ({ lag, drag, gravity }); returns the thrust
 *  accelerations (gravity removed), for drawing the tilt. With every effect off it is exactly `step`. */
export function stepReal(pos, vel, acts, commands, dt, aMax, on, fx = EFFECTS) {
  if (!on.lag && !on.drag && !on.gravity) {
    for (const a of acts) a.queue.length = 0;
    return step(pos, vel, commands, dt, aMax);
  }
  const nSub = Math.round(dt / fx.sub), nDelay = Math.round(fx.delay / fx.sub);
  const alpha = 1 - Math.exp(-fx.lam * fx.sub), g = on.gravity ? fx.g : 0, fMax = fx.thrustWeight * fx.g;
  return pos.map((_, i) => {
    const D = pos[i].length, s = acts[i];
    const u = capMagnitude(commands[i], aMax), u3 = [u[0], u[1], D === 3 ? u[2] : 0];
    const p = D === 3 ? pos[i] : [pos[i][0], pos[i][1], s.z], v = D === 3 ? vel[i] : [vel[i][0], vel[i][1], s.vz];
    let thrust = [0, 0, 0];
    for (let k = 0; k < nSub; k++) {
      s.queue.push(u3);
      const ud = s.queue.length > nDelay ? s.queue.shift() : [0, 0, 0];
      for (let c = 0; c < 3; c++) s.uHat[c] += alpha * (ud[c] - s.uHat[c]);
      const uIn = on.lag ? s.uHat : u3;
      let f = [uIn[0], uIn[1], uIn[2] + g];
      if (on.gravity) {
        const nf = Math.hypot(...f);
        if (nf > fMax) f = f.map((x) => (x * fMax) / nf);
      }
      const speed = Math.hypot(...v);
      for (let c = 0; c < 3; c++) {
        const drag = on.drag ? fx.theta1 * speed * v[c] + fx.theta2 * v[c] : 0;
        v[c] += fx.sub * (f[c] - (c === 2 ? g : 0) - drag);
        p[c] += fx.sub * v[c];
      }
      thrust = [f[0], f[1], f[2] - g];
    }
    if (D === 2) { pos[i][0] = p[0]; pos[i][1] = p[1]; vel[i][0] = v[0]; vel[i][1] = v[1]; s.z = p[2]; s.vz = v[2]; }
    return D === 3 ? thrust : thrust.slice(0, 2);
  });
}
