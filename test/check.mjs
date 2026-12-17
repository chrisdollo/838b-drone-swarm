// Checks the JavaScript port against Python (reference values from scripts/export_demo.py).
//   node demo/test/check.mjs
import { readFileSync } from "node:fs";
import { observe, forward, act } from "../src/core/policy.js";
import { stepReal, newActuator, step } from "../src/core/sim.js";
import { prepareE2, renderDepth, observe9, actE2, updateYaw, yawToward, zeroHidden, HEADING, OBSTACLES,
  pillarT, surfaceDistance, sampleObstacles, PILLAR_LENGTH } from "../src/core/depth.js";
import { sampleGoals, transform, drawingToGoals } from "../src/core/shapes.js";
import { assign, coverage } from "../src/core/hungarian.js";

const here = new URL(".", import.meta.url);
const cases = JSON.parse(readFileSync(new URL("cases.json", here)));
const policy = JSON.parse(readFileSync(new URL("../assets/policy.json", here)));
let fail = 0;
const maxDiff = (a, b) => { const fb = b.flat(Infinity); return Math.max(...a.flat(Infinity).map((x, i) => Math.abs(x - fb[i]))); };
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
// 3D (Phase 7 policy, scripts/export_demo.py --three-d)
const cases3 = JSON.parse(readFileSync(new URL("cases3d.json", here)));
const policy3 = JSON.parse(readFileSync(new URL("../assets/policy_3d.json", here)));
for (const c of cases3.policy_cases) {
  const obs = observe(c.pos, c.vel, c.goals, policy3);
  check(`3D observation N=${c.pos.length}`, obs[0].length === c.obs[0].length && maxDiff(obs, c.obs) < 1e-5,
        `(len ${obs[0].length}, max diff ${maxDiff(obs, c.obs).toExponential(1)})`);
  const act = obs.map((o) => forward(policy3, o));
  check(`3D action N=${c.pos.length}`, maxDiff(act, c.act) < 1e-4, `(max diff ${maxDiff(act, c.act).toExponential(1)})`);
}
for (const g of cases3.goal_cases) {
  const st = g.strokes.map((s) => ({ closed: s.closed, pts: s.pts.map((p) => p.map((x) => x * g.size)) }));
  const js = sampleGoals(st, 16, { minPerStroke: g.min_per_stroke, minDist: 0.15 });
  const ok = js && g.goals && js.length === g.goals.length && maxDiff(js, g.goals) < 1e-4;
  check(`3D goals ${g.name}`, ok, js && g.goals ? `(max diff ${maxDiff(js, g.goals).toExponential(1)})` : "(null)");
}
// lag + drag + gravity (sim.js stepReal) against swarm/realsim.py, 20 policy steps, 2D and 3D
for (const [name, c, pol] of [["2D", cases.physics_case, policy], ["3D", cases3.physics_case, policy3]]) {
  const pos = c.start.map((p) => [...p]), vel = pos.map((p) => p.map(() => 0)), acts = pos.map(() => newActuator());
  const traj = [pos.map((p) => [...p])];
  for (let t = 0; t < 20; t++) {
    stepReal(pos, vel, acts, act(pol, pos, vel, c.goals), pol.dt, pol.a_max, { lag: true, drag: true, gravity: true });
    traj.push(pos.map((p) => [...p]));
  }
  const diff = maxDiff(traj, c.pos);
  check(`${name} physics (lag, drag, gravity)`, diff < 1e-3, `(max diff ${diff.toExponential(1)} m after 1 s)`);
}
// Phase 9 E2 (depth camera + CNN + GRU), scripts/export_demo.py --e2
{
  const ce = JSON.parse(readFileSync(new URL("cases_3d_e2.json", here)));
  const pe = prepareE2(JSON.parse(readFileSync(new URL("../assets/policy_3d_e2.json", here))));
  const toObst = (o) => o.map((r) => ({ c: r.slice(0, 3), r: r[3], kind: r[4] }));
  for (const c of ce.policy_cases) {
    const n = c.pos.length, obst = toObst(c.obst);
    const imgs = c.pos.map((_, i) => Array.from(renderDepth(pe, c.pos, c.yaw, i, obst)));
    const bad = imgs.flat().filter((x, k) => Math.abs(x - c.img.flat()[k]) > 1e-3).length;
    check(`E2 depth images N=${n}`, bad <= 2, `(max diff ${maxDiff(imgs, c.img).toExponential(1)}, ${bad} of ${n * 192} pixels off)`);
    const obs = observe9(pe, c.pos, c.vel, c.yaw, c.goals);
    check(`E2 observation N=${n}`, obs[0].length === 188 && maxDiff(obs, c.obs) < 1e-5,
          `(len ${obs[0].length}, max diff ${maxDiff(obs, c.obs).toExponential(1)})`);
    const { cmd, hs } = actE2(pe, c.pos, c.vel, c.yaw, c.h.map((h) => Float64Array.from(h)), c.goals, obst);
    check(`E2 action N=${n}`, maxDiff(cmd, c.act) < 1e-4, `(max diff ${maxDiff(cmd, c.act).toExponential(1)})`);
    const hd = maxDiff(hs.map((h) => Array.from(h)), c.h_next);
    check(`E2 hidden state N=${n}`, hd < 1e-4, `(max diff ${hd.toExponential(1)})`);
  }
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  check("E2 heading and obstacle settings", same(HEADING, pe.heading) && same(OBSTACLES, pe.obstacles), "");
  const r = ce.rollout_case, obst = toObst(r.obst);
  const pos = r.start.map((p) => [...p]), vel = pos.map(() => [0, 0, 0]);
  let yaw = pos.map((p) => yawToward(p, r.goals)), hs = pos.map(() => zeroHidden(pe));
  const traj = [pos.map((p) => [...p])], yaws = [[...yaw]];
  for (let t = 0; t < 20; t++) {
    const out = actE2(pe, pos, vel, yaw, hs, r.goals, obst);
    hs = out.hs;
    step(pos, vel, out.cmd, pe.dt, pe.a_max);
    yaw = yaw.map((y, i) => updateYaw(y, vel[i], pe.dt, pe.heading));
    traj.push(pos.map((p) => [...p])); yaws.push([...yaw]);
  }
  const dp = maxDiff(traj, r.pos), dy = maxDiff(yaws, r.yaw);
  check("E2 closed loop, 20 steps", dp < 1e-3 && dy < 1e-3, `(max diff ${dp.toExponential(1)} m, yaw ${dy.toExponential(1)} rad)`);
  const t0 = performance.now();
  for (let k = 0; k < 5; k++) actE2(pe, pos, vel, yaw, hs, r.goals, obst);
  console.log(`     E2 speed: ${((performance.now() - t0) / 5).toFixed(1)} ms per control step (16 drones, ${obst.length} obstacles)`);
}
// Floating pillars (demo only, no Python reference): ray hits vs sphere tracing on the signed distance, and the
// signed distance vs a dense sampling of the pillar's surface
{
  let worstT = 0, worstD = 0, hits = 0;
  const R = Math.random;
  for (let k = 0; k < 400; k++) {
    const ob = { c: [R() * 2 - 1, R() * 2 - 1, R() * 2 - 1], r: 0.1 + 0.4 * R(), kind: 1, hh: 0.25 + 0.75 * R() };
    const o = [R() * 6 - 3, R() * 6 - 3, R() * 6 - 3];
    if (surfaceDistance(o, [ob]) <= 0) continue;
    let d = [R() * 2 - 1, R() * 2 - 1, R() * 2 - 1];
    if (k % 2) d = ob.c.map((x, i) => x - o[i] + 0.3 * (R() - 0.5));    // half the rays aim at the pillar
    const t = pillarT(...o, ...d, ob);
    let s = 0;                                        // sphere tracing in units of |d|
    const n = Math.hypot(...d);
    for (let it = 0; it < 2000; it++) {
      const dist = surfaceDistance(o.map((x, i) => x + s * d[i]), [ob]);
      if (dist < 1e-7) break;
      s += dist / n;
      if (s > 50) { s = Infinity; break; }
    }
    if (Number.isFinite(t)) hits++;
    worstT = Math.max(worstT, Number.isFinite(t) || Number.isFinite(s) ? Math.abs(t - s) : 0);
    // signed distance vs the closest of many surface points (outside points only)
    let best = Infinity;
    for (let a = 0; a < 64; a++) for (let z = 0; z <= 20; z++) for (const rr of [ob.r, ob.r * (z % 4) / 4]) {
      const zz = ob.c[2] - ob.hh + (2 * ob.hh * z) / 20;
      if (rr < ob.r && z !== 0 && z !== 20) continue;
      const q = [ob.c[0] + rr * Math.cos(a * Math.PI / 32), ob.c[1] + rr * Math.sin(a * Math.PI / 32), zz];
      best = Math.min(best, Math.hypot(o[0] - q[0], o[1] - q[1], o[2] - q[2]));
    }
    worstD = Math.max(worstD, Math.abs(best - surfaceDistance(o, [ob])));
  }
  check("floating pillar ray hits", worstT < 1e-4 && hits > 100, `(${hits} hits, worst gap to sphere tracing ${worstT.toExponential(1)})`);
  check("floating pillar distance", worstD < 0.06, `(worst gap to sampled surface ${worstD.toFixed(3)} m, sampling grid ~0.05 m)`);
  const obs = sampleObstacles([[-1.5, -1.5, -1.5], [1.5, 1.5, -1.5]], [[0, 0, 1], [0.5, 0, 1]], OBSTACLES);
  const lens = obs.filter((o) => o.kind === 1).map((o) => 2 * o.hh);
  check("sampled pillars", lens.every((L) => L >= PILLAR_LENGTH[0] && L <= PILLAR_LENGTH[1]), `(${lens.length} pillars, lengths ${lens.map((L) => L.toFixed(2)).join(" ")})`);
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
