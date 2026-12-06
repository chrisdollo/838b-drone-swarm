// The shared policy: observation (swarm/observations.py) + MLP forward pass (swarm/policy.py).
// Weights come from demo/assets/policy.json (scripts/export_demo.py).
//
// Per drone (k_nb neighbour slots, k_goal goal slots, offsets "other - me" in world axes):
//   own velocity                                          2
//   nearest drones: dx, dy, dvx, dvy (+ visible flag*)    (4 or 5) * k_nb   zero-padded if fewer drones
//   nearest goals: dx, dy                                 2 * k_goal
//   taken flags: another drone within taken_radius        k_goal
//   visible flags*                                        k_goal
//   * only with a sensing radius (sense_radius > 0)

export function observe(pos, vel, goals, cfg) {
  const N = pos.length, M = goals.length;
  const { k_neighbors: kNb, k_goals: kGoal, taken_radius: takenR } = cfg;
  const R = cfg.sense_radius || 0, limited = R > 0;
  const obs = [];
  for (let i = 0; i < N; i++) {
    const o = [vel[i][0], vel[i][1]];
    // neighbours, nearest first
    const others = [];
    for (let j = 0; j < N; j++) {
      if (j === i) continue;
      const dx = pos[j][0] - pos[i][0], dy = pos[j][1] - pos[i][1];
      others.push({ j, dx, dy, d2: dx * dx + dy * dy });
    }
    others.sort((a, b) => a.d2 - b.d2);
    const width = limited ? 5 : 4;
    for (let s = 0; s < kNb; s++) {
      const nb = others[s];
      if (!nb) { for (let w = 0; w < width; w++) o.push(0); continue; }
      const vis = limited ? (nb.d2 < R * R ? 1 : 0) : 1;
      o.push(nb.dx * vis, nb.dy * vis, (vel[nb.j][0] - vel[i][0]) * vis, (vel[nb.j][1] - vel[i][1]) * vis);
      if (limited) o.push(vis);
    }
    // goals, nearest first
    const gs = goals.map((g, m) => {
      const dx = g[0] - pos[i][0], dy = g[1] - pos[i][1];
      return { m, dx, dy, d: Math.sqrt(dx * dx + dy * dy) };
    }).sort((a, b) => a.d - b.d);
    const offs = [], taken = [], visG = [];
    for (let s = 0; s < kGoal; s++) {
      const g = gs[s];
      if (!g || s >= M) { offs.push(0, 0); taken.push(0); visG.push(0); continue; }
      let t = 0;                                   // another drone (one I can see, with a radius) near this goal
      for (let j = 0; j < N && !t; j++) {
        if (j === i) continue;
        if (limited) {
          const ex = pos[j][0] - pos[i][0], ey = pos[j][1] - pos[i][1];
          if (ex * ex + ey * ey >= R * R) continue;
        }
        if (Math.hypot(goals[g.m][0] - pos[j][0], goals[g.m][1] - pos[j][1]) < takenR) t = 1;
      }
      const vis = limited ? (g.d < R ? 1 : 0) : 1;
      offs.push(g.dx * vis, g.dy * vis); taken.push(t * vis); visG.push(vis);
    }
    o.push(...offs, ...taken);
    if (limited) o.push(...visG);
    obs.push(o);
  }
  return obs;
}

const silu = (x) => x / (1 + Math.exp(-x));

/** MLP: hidden layers SiLU, output a = a_max * tanh(.) per axis. */
export function forward(policy, x) {
  let h = x;
  const L = policy.layers;
  for (let l = 0; l < L.length; l++) {
    const { W, b } = L[l];
    const out = new Array(b.length);
    for (let r = 0; r < b.length; r++) {
      let s = b[r];
      const w = W[r];
      for (let c = 0; c < h.length; c++) s += w[c] * h[c];
      out[r] = l < L.length - 1 ? silu(s) : policy.a_max * Math.tanh(s);
    }
    h = out;
  }
  return h;
}

/** One command per drone. */
export function act(policy, pos, vel, goals) {
  return observe(pos, vel, goals, policy).map((o) => forward(policy, o));
}
