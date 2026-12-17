// Live demo: the best policy, E2b (Phase 9: depth camera + GRU, decentralized), flies 16 drones drawn as 3D quadrotors.
// The simulator is the training one (dt 0.05 s) plus the Phase 8 realistic effects, always on: motor lag, Crazyflie
// drag and gravity (thrust capped at 1.49x weight). Knock drones out and watch the rest redraw the shape.
// sim (x, y, z) -> three.js (x, H + z, -y)
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { stepReal, newActuator, sampleStarts, dist } from "./core/sim.js";
import { actE2, prepareE2, updateYaw, yawToward, zeroHidden, HEADING } from "./core/depth.js";
import { sampleGoals, thinGoals } from "./core/shapes.js";
import { coverage } from "./core/hungarian.js";
import { Drone } from "./drone.js";

const H = 2.3;             // height of the sim origin (the 4 m start cube then spans 0.3-4.3 m)
const TILT = 2;            // drawn tilt, x the physical angle atan(|a| / g), so the motion reads at a glance
const PHYSICS = { lag: true, drag: true, gravity: true };   // Phase 8 effects (E2b was evaluated under them)
const params = new URLSearchParams(location.search);
const [policy, presets, presets3] = await Promise.all([
  fetch("assets/policy_3d_e2.json").then((r) => r.json()).then(prepareE2),
  fetch("assets/presets.json").then((r) => r.json()),
  fetch("assets/presets3d.json").then((r) => r.json()),
]);
const N = policy.n_train, DT = policy.dt;
const $ = (id) => document.getElementById(id);
// sim point -> world; y overrides the height (floor markers)
const toWorld = (p, y) => new THREE.Vector3(p[0], y ?? H + p[2], -p[1]);

// ---------------------------------------------------------------- scene
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
$("app").appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b1020);
scene.fog = new THREE.Fog(0x0b1020, 14, 32);

const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.02, 100);
const HOME = { pos: new THREE.Vector3(1.6, 4.6, 8.2), target: new THREE.Vector3(0, H - 0.1, 0) };
const TOP = { pos: new THREE.Vector3(0, 13, 0.001), target: new THREE.Vector3(0, 0, 0) };
camera.position.copy(HOME.pos);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.copy(HOME.target);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI / 2 - 0.05;
controls.minDistance = 1;
controls.maxDistance = 22;

scene.add(new THREE.HemisphereLight(0xb8c7ff, 0x1a1f2e, 0.9));
const sun = new THREE.DirectionalLight(0xffffff, 2.0);
sun.position.set(2.5, 11, 3);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -5, right: 5, top: 5, bottom: -5, near: 1, far: 25 });
sun.shadow.bias = -0.0004;
scene.add(sun);

const ground = new THREE.Mesh(new THREE.PlaneGeometry(40, 40),
  new THREE.MeshStandardMaterial({ color: 0x121829, roughness: 0.95 }));
ground.rotation.x = -Math.PI / 2;
ground.receiveShadow = true;
scene.add(ground);
const grid = new THREE.GridHelper(8, 16, 0x2b3554, 0x1c243b);
grid.position.y = 0.001;
scene.add(grid);
{ // start cube (4 m), where drones are spawned
  const h = presets.start_box;
  const box = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(2 * h, 2 * h, 2 * h)),
    new THREE.LineBasicMaterial({ color: 0x3a4a78, transparent: true, opacity: 0.35 }));
  box.position.set(0, H, 0);
  scene.add(box);
  const pts = [[-h, -h], [h, -h], [h, h], [-h, h]].map((p) => toWorld(p, 0.002));
  scene.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.LineBasicMaterial({ color: 0x3a4a78, transparent: true, opacity: 0.7 })));
}

// ---------------------------------------------------------------- state
let drones = [];          // live: { drone, id, pos, vel, prev, acc, act, yaw, prevYaw, h, nn }
let wrecks = [];          // knocked-out Drone objects (falling or on the floor)
let effects = [];         // landing puffs
let goals = [], covered = [];
let paused = false, speed = 1, accum = 0, targetTime = 0;
let spellQueue = [], formedFor = 0;
const goalGroup = new THREE.Group(), outlineGroup = new THREE.Group();
scene.add(goalGroup, outlineGroup);
let target = null;        // { strokes, minPerStroke, u, label, heldOut }: redrawn for the drones left after a knock-out
let freshSwarm = false;   // no step flown yet: headings still to be set toward the goals
// Formation clock: time from a new target (or the last knock-out) until every live drone sits on a goal.
let clockStart = 0, clockKind = "form", clockDone = null;   // clockDone: seconds it took, or null while forming
// E2b's GRU memory was trained on 10 s flights that start from zero; past that its state drifts (a formed shape falls
// apart after ~20 s, a later target or knock-out fails). So it restarts from zero on every new target, every
// knock-out, and every MEMORY_SPAN seconds, making each stretch look like a training flight.
const MEMORY_SPAN = 10;   // s
let memoryTime = 0;       // s since the memory last started from zero
function resetMemory() {
  memoryTime = 0;
  for (const d of drones) d.h = zeroHidden(policy);
}
function startClock(kind) { clockStart = targetTime; clockKind = kind; clockDone = null; }

const ringGeo = new THREE.TorusGeometry(0.06, 0.0045, 8, 40);
const dotGeo = new THREE.CircleGeometry(0.03, 24);
const GOAL_OPEN = new THREE.Color(0x4cc9f0), GOAL_DONE = new THREE.Color(0x80ed99);

function setGoals(newGoals, strokes, label, heldOut, redraw = false) {
  goals = newGoals;
  if (freshSwarm && goals.length) for (const d of drones) d.yaw = d.prevYaw = yawToward(d.pos, goals);
  covered = goals.map(() => false);
  goalGroup.clear();
  outlineGroup.clear();
  for (const g of goals) {
    const mat = new THREE.MeshBasicMaterial({ color: GOAL_OPEN, transparent: true, opacity: 0.9 });
    const ring = new THREE.Mesh(ringGeo, mat);
    ring.rotation.x = Math.PI / 2;
    ring.position.copy(toWorld(g));
    const dot = new THREE.Mesh(dotGeo, new THREE.MeshBasicMaterial({ color: GOAL_OPEN, transparent: true, opacity: 0.35 }));
    dot.rotation.x = -Math.PI / 2;
    dot.position.copy(toWorld(g, 0.003));
    const beam = new THREE.Line(new THREE.BufferGeometry().setFromPoints([toWorld(g, 0.003), toWorld(g)]),
      new THREE.LineBasicMaterial({ color: GOAL_OPEN, transparent: true, opacity: 0.12 }));
    goalGroup.add(ring, dot, beam);
  }
  for (const st of strokes) {
    const geo = new THREE.BufferGeometry().setFromPoints(st.pts.map((p) => toWorld(p)));
    const mat = new THREE.LineBasicMaterial({ color: 0x4cc9f0, transparent: true, opacity: 0.35 });
    outlineGroup.add(st.closed ? new THREE.LineLoop(geo, mat) : new THREE.Line(geo, mat));
  }
  resetMemory();
  if (redraw) return;       // the same target with fewer goals: the flight goes on
  targetTime = 0;
  formedFor = 0;
  startClock("form");
  resetContacts();
  $("hud-target").textContent = label + (heldOut ? "  (not seen in training)" : "");
}

/** Sample the current target with one goal per live drone. */
function targetGoals(n, t = target) {
  const opts = { cornerDeg: presets.corner_deg, minPerStroke: t.minPerStroke, minDist: presets.min_dist, u: t.u };
  const g = sampleGoals(t.strokes, n, opts);
  if (g) return g;
  // can't be drawn with exactly n points (the cube below 16): thin out the smallest sample above n
  for (let m = n + 1; m <= N + 8; m++) {
    const more = sampleGoals(t.strokes, m, opts);
    if (more) return thinGoals(more, n);
  }
  return null;
}

/** After a knock-out: the same placed shape, redrawn with as many goals as drones left. */
function redrawForSurvivors() {
  if (!target || !drones.length) return;
  const g = targetGoals(drones.length);
  if (!g) { toast(`'${target.label}' can't be drawn with ${drones.length} drones; keeping ${goals.length} goals`); return; }
  setGoals(g, target.strokes, target.label, target.heldOut, true);
}

function paintGoals() {
  goalGroup.children.forEach((obj, k) => {
    obj.material.color.copy(covered[Math.floor(k / 3)] ? GOAL_DONE : GOAL_OPEN);
  });
}

// Placement: 2D shapes and characters stand upright facing the start camera (x, y) -> (x, 0, y); 3D wireframes keep
// z up. "Random orientation" uses a uniformly random rotation instead, as in training and test.
let randomOrient = false;
function place3d(strokes, size, flat) {
  const q = new THREE.Quaternion().random();
  return strokes.map((st) => ({ closed: st.closed, pts: st.pts.map((p) => {
    const v = flat ? new THREE.Vector3(p[0], 0, p[1]) : new THREE.Vector3(p[0], p[1], p[2]);
    if (randomOrient) v.copy(new THREE.Vector3(p[0], p[1], flat ? 0 : p[2]).applyQuaternion(q));
    return [v.x * size, v.y * size, v.z * size];
  }) }));
}

let lastPreset = null;
function setPreset(kind, name) {
  const entry = kind === "char" ? presets.chars[name] : kind === "shape3d" ? presets3.shapes3d[name] : presets.shapes[name];
  if (!entry) { toast(`'${name}' can't be drawn with ${N} drones`); return false; }
  const size = kind === "char" ? presets.char_size : kind === "shape3d" ? presets3.shape3d_size : presets.shape_size;
  const strokes = place3d(entry.strokes, size, kind !== "shape3d");
  const n = drones.length || N;                    // one goal per live drone
  const pretty = name.replace("3d", " 3D").replace("_", " ");
  const label = kind === "char" ? `Character ${name}` : pretty[0].toUpperCase() + pretty.slice(1);
  const t = { strokes, minPerStroke: kind === "char" ? 2 : 1, u: Math.random(), label, heldOut: entry.split === "held-out" };
  const g = targetGoals(n, t);
  if (!g) { toast(`Couldn't place ${n} goals on '${name}'`); return false; }
  lastPreset = [kind, name];
  target = t;
  setGoals(g, strokes, label, t.heldOut);
  document.querySelectorAll(".buttons button").forEach((b) => b.classList.toggle("active", b.dataset.key === `${kind}:${name}`));
  return true;
}

/** 16 drones at new random starts, flying to the full current target. */
function newSwarm() {
  spawn(sampleStarts(N, presets.start_box, presets.min_dist, Math.random, 3));
  if (target) {
    const g = targetGoals(N);
    if (g) setGoals(g, target.strokes, target.label, target.heldOut);
  }
}

function spawn(starts) {
  for (const d of drones) scene.remove(d.drone.group);
  for (const w of wrecks) scene.remove(w.group);
  drones = []; wrecks = [];
  freshSwarm = true;
  memoryTime = 0;
  starts.forEach((p, i) => {
    const drone = new Drone(i / N);
    const hit = new THREE.Mesh(new THREE.SphereGeometry(0.1, 8, 8),
      new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false, colorWrite: false }));
    hit.userData.drone = drone;
    drone.group.add(hit);
    scene.add(drone.group);
    const yaw = goals.length ? yawToward(p, goals) : 0;
    drones.push({ drone, id: nextId++, pos: [...p], vel: [0, 0, 0], prev: [...p], acc: [0, 0, 0], nn: Infinity,
      act: newActuator(), yaw, prevYaw: yaw, h: zeroHidden(policy) });
  });
  targetTime = 0;
  formedFor = 0;
  startClock("form");
  resetContacts();
}

function knockOut(entries) {
  for (const entry of entries) {
    drones = drones.filter((d) => d !== entry);
    entry.drone.knockOut(entry.vel);
    wrecks.push(entry.drone);
  }
  redrawForSurvivors();
  resetMemory();
  if (drones.length) startClock("reform");
}

function knockRandom(k) {
  const pool = [...drones], out = [];
  while (out.length < k && pool.length) out.push(pool.splice(Math.floor(Math.random() * pool.length), 1)[0]);
  if (out.length) knockOut(out);
}

// ---------------------------------------------------------------- simulation
const CONTACT_R = 0.10;   // m, contact (a Crazyflie is ~0.09-0.10 m across): drones light up red
let closest = Infinity;
let contacts = 0;         // contact events for the current target: a pair coming closer than CONTACT_R
let inContact = new Set(); // pairs ("id-id") closer than CONTACT_R at the last step
let nextId = 0;
function resetContacts() { contacts = 0; inContact = new Set(); }
function simStep() {
  freshSwarm = false;
  if (drones.length) {
    const pos = drones.map((d) => d.pos), vel = drones.map((d) => d.vel);
    drones.forEach((d) => { d.prev = [...d.pos]; d.prevYaw = d.yaw; });
    if (memoryTime >= MEMORY_SPAN - 1e-9) resetMemory();
    memoryTime += DT;
    const out = actE2(policy, pos, vel, drones.map((d) => d.yaw), drones.map((d) => d.h), goals, []);
    drones.forEach((d, i) => { d.h = out.hs[i]; });
    const acc = stepReal(pos, vel, drones.map((d) => d.act), out.cmd, DT, policy.a_max, PHYSICS);
    drones.forEach((d, i) => { d.acc = acc[i]; });
    // heading (the depth camera's direction) follows the horizontal velocity, as in training
    for (const d of drones) d.yaw = updateYaw(d.yaw, d.vel, DT, HEADING);
  }
  targetTime += DT;
  const cov = coverage(drones.map((d) => d.pos), goals, 0.1);
  covered = cov.covered;
  const formed = drones.length > 0 && cov.count >= Math.min(drones.length, goals.length);
  if (formed && clockDone === null) clockDone = targetTime - clockStart;
  closest = Infinity;
  const now = new Set();
  for (const d of drones) d.nn = Infinity;
  for (let i = 0; i < drones.length; i++) for (let j = i + 1; j < drones.length; j++) {
    const a = drones[i], b = drones[j];
    const d = dist(a.pos, b.pos);
    closest = Math.min(closest, d);
    a.nn = Math.min(a.nn, d); b.nn = Math.min(b.nn, d);
    if (d < CONTACT_R) {
      const key = `${Math.min(a.id, b.id)}-${Math.max(a.id, b.id)}`;
      if (!inContact.has(key)) contacts++;      // a new contact, not one still going on
      now.add(key);
    }
  }
  inContact = now;
  // spelling: move on once the letter is formed (all live drones on goals) for 1.2 s, or after 9 s
  if (spellQueue.length) {
    formedFor = formed ? formedFor + DT : 0;
    if (formedFor > 1.2 || targetTime > 9) nextLetter();
  }
}

function nextLetter() {
  while (spellQueue.length) {
    const ch = spellQueue.shift();
    if (setPreset("char", ch)) return;
  }
}

// ---------------------------------------------------------------- camera moves
let camAnim = null;
function flyCamera(to) {
  camAnim = { t: 0, fromPos: camera.position.clone(), fromTarget: controls.target.clone(), to };
}
function updateCamera(dt) {
  if (!camAnim) return;
  camAnim.t = Math.min(1, camAnim.t + dt / 0.6);
  const e = 1 - Math.pow(1 - camAnim.t, 3);
  camera.position.lerpVectors(camAnim.fromPos, camAnim.to.pos, e);
  controls.target.lerpVectors(camAnim.fromTarget, camAnim.to.target, e);
  if (camAnim.t >= 1) camAnim = null;
}

// ---------------------------------------------------------------- input: click a drone to knock it out
const raycaster = new THREE.Raycaster(), ndc = new THREE.Vector2();
let downAt = null;
renderer.domElement.addEventListener("pointerdown", (ev) => { downAt = [ev.clientX, ev.clientY]; });
renderer.domElement.addEventListener("pointerup", (ev) => {
  if (!downAt || Math.hypot(ev.clientX - downAt[0], ev.clientY - downAt[1]) > 5) return;   // that was an orbit drag
  const r = renderer.domElement.getBoundingClientRect();
  ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  const hit = raycaster.intersectObjects(drones.map((d) => d.drone.group), true)[0];
  if (hit) knockOut([drones.find((d) => d.drone === hit.object.userData.drone)]);
});

// ---------------------------------------------------------------- UI
function addButtons(container, entries, kind, text) {
  for (const [name, e] of Object.entries(entries)) {
    const b = document.createElement("button");
    b.textContent = text(name);
    b.dataset.key = `${kind}:${name}`;
    if (e.split === "held-out") { b.classList.add("heldout"); b.title = "Not seen in training"; }
    b.onclick = () => { spellQueue = []; setPreset(kind, name); };
    $(container).appendChild(b);
  }
}
const cap = (s) => s[0].toUpperCase() + s.slice(1);
addButtons("shape3d-buttons", presets3.shapes3d, "shape3d", (n) => cap(n.replace("3d", " 3D").replace("_", " ")));
addButtons("shape-buttons", presets.shapes, "shape", cap);
addButtons("char-buttons", presets.chars, "char", (c) => c);
$("spell-form").onsubmit = (ev) => {
  ev.preventDefault();
  const word = $("spell-input").value.toUpperCase().replace(/[^A-Z0-9]/g, "");
  const skipped = [...new Set([...word].filter((c) => !presets.chars[c]))];
  spellQueue = [...word].filter((c) => presets.chars[c]);
  if (skipped.length) toast(`Skipping ${skipped.join(", ")} (too detailed for ${N} drones)`);
  nextLetter();
  $("spell-input").blur();
};
$("orient").onclick = () => {
  randomOrient = !randomOrient;
  $("orient").classList.toggle("active", randomOrient);
  $("orient").textContent = randomOrient ? "Orientation: random" : "Orientation: upright";
  if (lastPreset && !spellQueue.length) setPreset(...lastPreset);
};
$("orient-new").onclick = () => { if (lastPreset && !spellQueue.length) setPreset(...lastPreset); };
$("knock-1").onclick = () => knockRandom(1);
$("knock-3").onclick = () => knockRandom(3);
$("reset").onclick = newSwarm;
$("pause").onclick = togglePause;
$("view").onclick = () => {
  const top = $("view").textContent === "Top view";
  flyCamera(top ? TOP : HOME);
  $("view").textContent = top ? "3D view" : "Top view";
};
$("speed").oninput = (e) => { speed = +e.target.value; $("speed-val").textContent = `${speed}×`; };
function togglePause() { paused = !paused; $("pause").textContent = paused ? "Play" : "Pause"; }
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  if (e.code === "Space") { e.preventDefault(); togglePause(); }
  else if (e.key === "k" || e.key === "K") knockRandom(1);
  else if (e.key === "r" || e.key === "R") newSwarm();
});
function fitView() {
  const w = window.innerWidth, h = window.innerHeight;
  camera.aspect = w / h;
  // centre the scene in the space right of the side panel (wide screens only)
  if (w > 760) camera.setViewOffset(w, h, -($("panel").offsetWidth + 12) / 2, 0, w, h);
  else camera.clearViewOffset();
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}
window.addEventListener("resize", fitView);
fitView();

let toastTimer = null;
function toast(msg) {
  $("toast").textContent = msg;
  $("toast").classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $("toast").classList.remove("show"), 3200);
}

function puff(at) {
  const m = new THREE.Mesh(new THREE.RingGeometry(0.02, 0.035, 32),
    new THREE.MeshBasicMaterial({ color: 0xff6b6b, transparent: true, opacity: 0.8, side: THREE.DoubleSide }));
  m.rotation.x = -Math.PI / 2;
  m.position.set(at.x, 0.005, at.z);
  scene.add(m);
  effects.push({ m, t: 0 });
}

function updateHud() {
  $("hud-drones").textContent = `${drones.length} / ${N}`;
  const c = covered.filter(Boolean).length;
  $("hud-cover").textContent = `${c} / ${goals.length}`;
  $("hud-cover").className = c === goals.length ? "good" : "";
  $("hud-clock-k").textContent = clockKind === "reform" ? "Re-formed in" : "Formed in";
  $("hud-clock").textContent = !drones.length ? "–"
    : clockDone !== null ? `${clockDone.toFixed(1)} s` : `… ${(targetTime - clockStart).toFixed(1)} s`;
  $("hud-clock").className = clockDone !== null ? "good" : "";
  $("hud-closest").textContent = Number.isFinite(closest) ? `${(closest * 100).toFixed(0)} cm` : "–";
  $("hud-closest").className = closest < CONTACT_R ? "bad" : "";
  $("hud-contacts").textContent = contacts;
  $("hud-contacts").className = contacts ? "bad" : "good";
  $("hud-time").textContent = `${targetTime.toFixed(1)} s`;
}

// ---------------------------------------------------------------- loop
const clock = new THREE.Clock();
let time = 0;
function frame() {
  const dtReal = Math.min(clock.getDelta(), 0.1);
  const dtSim = paused ? 0 : dtReal * speed;
  time += dtSim;
  if (!paused && goals.length) {
    accum += dtSim;
    let n = 0;
    while (accum >= DT && n < 10) { simStep(); accum -= DT; n++; }
    if (n === 10) accum = 0;
    if (n) paintGoals();
  }
  const alpha = paused ? 1 : Math.min(1, accum / DT);
  for (const d of drones) {
    const p = d.pos.map((v, k) => d.prev[k] + (v - d.prev[k]) * alpha);
    const dy = Math.atan2(Math.sin(d.yaw - d.prevYaw), Math.cos(d.yaw - d.prevYaw));    // shortest turn
    d.drone.fly(p[0], -p[1], H + p[2], d.acc, dtSim, TILT, time, d.prevYaw + dy * alpha);
    d.drone.setAlert(d.nn < CONTACT_R, d.nn < presets.min_dist, dtSim, time);
  }
  for (const w of wrecks) if (w.updateFall(dtSim)) puff(w.group.position);
  effects = effects.filter((e) => {
    e.t += dtReal;
    e.m.scale.setScalar(1 + e.t * 8);
    e.m.material.opacity = Math.max(0, 0.8 - e.t * 1.2);
    if (e.t > 0.7) { scene.remove(e.m); return false; }
    return true;
  });
  updateCamera(dtReal);
  controls.update();
  updateHud();
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}

newSwarm();
setPreset("shape3d", "cube");
// ?shape3d=helix, ?shape=star or ?char=A picks the target; ?t=8 starts 8 s into the flight (handy for screenshots)
if (params.get("char")) setPreset("char", params.get("char").toUpperCase());
else if (params.get("shape")) setPreset("shape", params.get("shape"));
else if (params.get("shape3d")) setPreset("shape3d", params.get("shape3d"));
for (let k = 0; k < Math.round(+(params.get("t") || 0) / DT); k++) simStep();
paintGoals();
frame();
