// Minimum-cost one-to-one assignment (Hungarian algorithm, O(n^2 m)), n rows <= m columns.
// Used only for scoring (goal coverage), as in swarm/metrics.py; the policy never sees it.

export function assign(cost) {
  const n = cost.length, m = n ? cost[0].length : 0;
  const INF = 1e18;
  const u = new Array(n + 1).fill(0), v = new Array(m + 1).fill(0);
  const p = new Array(m + 1).fill(0), way = new Array(m + 1).fill(0);
  for (let i = 1; i <= n; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Array(m + 1).fill(INF), used = new Array(m + 1).fill(false);
    do {
      used[j0] = true;
      const i0 = p[j0];
      let delta = INF, j1 = 0;
      for (let j = 1; j <= m; j++) {
        if (used[j]) continue;
        const cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
        if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
        if (minv[j] < delta) { delta = minv[j]; j1 = j; }
      }
      for (let j = 0; j <= m; j++) {
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else minv[j] -= delta;
      }
      j0 = j1;
    } while (p[j0] !== 0);
    do { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  const rowToCol = new Array(n).fill(-1);
  for (let j = 1; j <= m; j++) if (p[j]) rowToCol[p[j] - 1] = j - 1;
  return rowToCol;
}

/** Goals covered: one-to-one matched drone within radius. Returns { covered: bool per goal, count }. */
export function coverage(pos, goals, radius = 0.1) {
  const covered = new Array(goals.length).fill(false);
  if (!pos.length) return { covered, count: 0 };
  const d = pos.map((p) => goals.map((g) => Math.sqrt(p.reduce((s, x, k) => s + (x - g[k]) ** 2, 0))));
  const match = assign(d);
  let count = 0;
  match.forEach((j, i) => { if (j >= 0 && d[i][j] < radius) { covered[j] = true; count++; } });
  return { covered, count };
}
