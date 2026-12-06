// Point-mass simulator, the same as swarm/sim.py (Phase 1): per step dt,
//   a = u * min(1, a_max / |u|)      command capped at length a_max
//   v += dt * a;  p += dt * v        semi-implicit Euler
// Positions and velocities are arrays of [x, y] (metres, m/s), one per live drone.

export function capMagnitude(u, aMax) {
  const n = Math.sqrt(u[0] * u[0] + u[1] * u[1] + 1e-12);
  const s = Math.min(1, aMax / n);
  return [u[0] * s, u[1] * s];
}

/** Advance every drone one step in place; returns the applied (capped) accelerations. */
export function step(pos, vel, commands, dt, aMax) {
  const acc = commands.map((u) => capMagnitude(u, aMax));
  for (let i = 0; i < pos.length; i++) {
    vel[i][0] += dt * acc[i][0];
    vel[i][1] += dt * acc[i][1];
    pos[i][0] += dt * vel[i][0];
    pos[i][1] += dt * vel[i][1];
  }
  return acc;
}

/** n start points uniform in [-half, half]^2, at least dMin apart (rejection sampling, as in training). */
export function sampleStarts(n, half = 2.0, dMin = 0.15, rand = Math.random) {
  const pts = [];
  while (pts.length < n) {
    const p = [(rand() * 2 - 1) * half, (rand() * 2 - 1) * half];
    if (pts.every((q) => Math.hypot(p[0] - q[0], p[1] - q[1]) >= dMin)) pts.push(p);
  }
  return pts;
}
