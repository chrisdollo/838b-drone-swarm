// Checks the JavaScript port against Python (reference values from scripts/export_demo.py).
//   node demo/test/check.mjs
import { readFileSync } from "node:fs";
import { observe, forward } from "../src/core/policy.js";
import { sampleGoals, transform, drawingToGoals } from "../src/core/shapes.js";
import { assign, coverage } from "../src/core/hungarian.js";

const here = new URL(".", import.meta.url);
const cases = JSON.parse(readFileSync(new URL("cases.json", here)));
const policy = JSON.parse(readFileSync(new URL("../assets/policy.json", here)));
let fail = 0;
const maxDiff = (a, b) => Math.max(...a.flat().map((x, i) => Math.abs(x - b.flat()[i])));
const check = (name, ok, info) => { console.log(`${ok ? "ok  " : "FAIL"} ${name} ${info}`); if (!ok) fail++; };

for (const c of cases.policy_cases) {
  const obs = observe(c.pos, c.vel, c.goals, policy);
  check(`observation N=${c.pos.length}`, obs[0].length === c.obs[0].length && maxDiff(obs, c.obs) < 1e-5,
        `(len ${obs[0].length}, max diff ${maxDiff(obs, c.obs).toExponential(1)})`);
  const act = obs.map((o) => forward(policy, o));
  check(`action N=${c.pos.length}`, maxDiff(act, c.act) < 1e-4, `(max diff ${maxDiff(act, c.act).toExponential(1)})`);
}
for (const g of cases.goal_cases) {
  const js = sampleGoals(transform(g.strokes, g.size), 16, { minPerStroke: g.min_per_stroke, minDist: 0.15 });
  const ok = js && g.goals && js.length === g.goals.length && maxDiff(js, g.goals) < 1e-4;
  check(`goals ${g.name}`, ok, js && g.goals ? `(max diff ${maxDiff(js, g.goals).toExponential(1)})` : "(null)");
}
// Hungarian: compare with brute force on small random problems
let worst = 0;
for (let t = 0; t < 200; t++) {
  const n = 1 + (t % 5), m = n + (t % 3);
  const C = Array.from({ length: n }, () => Array.from({ length: m }, () => Math.random()));
  const a = assign(C), cost = a.reduce((s, j, i) => s + C[i][j], 0);
  let best = Infinity;
  const rec = (i, used, s) => { if (i === n) { best = Math.min(best, s); return; }
    for (let j = 0; j < m; j++) if (!used.has(j)) { used.add(j); rec(i + 1, used, s + C[i][j]); used.delete(j); } };
  rec(0, new Set(), 0);
  worst = Math.max(worst, cost - best);
}
check("hungarian optimal", worst < 1e-9, `(worst gap ${worst.toExponential(1)})`);
check("coverage", coverage([[0, 0], [1, 0]], [[0.05, 0], [1, 0.5], [3, 3]]).count === 1, "");
// a hand-drawn-like square (noisy, closed) must give 16 goals with the 4 corners
const sq = [];
for (const [a, b] of [[[1, 1], [-1, 1]], [[-1, 1], [-1, -1]], [[-1, -1], [1, -1]], [[1, -1], [1, 1]]])
  for (let k = 0; k < 20; k++) sq.push([a[0] + (b[0] - a[0]) * k / 20 + 0.01 * Math.sin(k), a[1] + (b[1] - a[1]) * k / 20]);
sq.push([1, 1]);
const d = drawingToGoals([sq], 16);
check("drawn square", d && d.goals.length === 16 && d.strokes[0].closed && d.strokes[0].pts.length === 4,
      d ? `(${d.strokes[0].pts.length} vertices, closed ${d.strokes[0].closed})` : "(null)");
process.exit(fail ? 1 : 0);
