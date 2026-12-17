// Live demo: the trained policy flies 16 point-mass drones (same simulator as training, dt 0.05 s),
// drawn as 3D quadrotors. Two modes:
//   3D (default)  a dropdown picks the policy: E2b (Phase 9: depth camera + GRU, the default) or B (Phase 7: relative
//                 states only, contact term from the start); obstacles optional; sim (x, y, z) -> three.js (x, H + z, -y)
//   2D (?mode=2d) the Phase 4 policy; sim (x, y) -> three.js (x, ALT, -y), every drone at ALT metres
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { stepReal, newActuator, sampleStarts, dist } from "./core/sim.js";
import { act } from "./core/policy.js";
import { actE2, prepareE2, updateYaw, yawToward, zeroHidden, sampleObstacles, surfaceDistance, HEADING, OBSTACLES,
  CYLINDER } from "./core/depth.js";
import { sampleGoals, thinGoals, transform, drawingToGoals } from "./core/shapes.js";
import { coverage } from "./core/hungarian.js";
import { Drone } from "./drone.js";

const ALT = 1.0;           // 2D: flight altitude
const H = 2.3;             // 3D: height of the sim origin (the 4 m start cube then spans 0.3-4.3 m)
const params = new URLSearchParams(location.search);
const MODE3 = params.get("mode") !== "2d";
// 3D policies for the dropdown (?policy3d=b picks B at load). assets/policy_3d_e2.json holds the E2-architecture
// policy exported by export_demo.py --e2: E2b (E2 trained 15k iterations longer), the best Phase 9 policy.
const POLICIES3D = {
  e2b: { file: "assets/policy_3d_e2.json", label: "E2b: depth camera + GRU (Phase 9)" },
  b: { file: "assets/policy_3d.json", label: "B: relative states only (Phase 7)" },
};
const policyCache = {};
async function loadPolicy(file) {
  if (!policyCache[file]) policyCache[file] = fetch(file).then((r) => r.json()).then((p) => (p.kind === "e2" ? prepareE2(p) : p));
  return policyCache[file];
}
// ?policy=phase2 loads assets/policy_phase2.json (export_demo.py --name phase2), e.g. to compare with the default
const CUSTOM = params.get("policy");
let policyKey = POLICIES3D[params.get("policy3d")] ? params.get("policy3d") : "e2b";
let [policy, presets, presets3] = await Promise.all([
  loadPolicy(CUSTOM ? `assets/policy_${CUSTOM}.json` : MODE3 ? POLICIES3D[policyKey].file : "assets/policy.json"),
  fetch("assets/presets.json").then((r) => r.json()),
  MODE3 ? fetch("assets/presets3d.json").then((r) => r.json()) : null,
]);
const N = policy.n_train, DT = policy.dt, D = policy.dim || 2;
if (MODE3 && D !== 3) throw new Error("3D mode needs a 3D policy (export_demo.py --three-d)");
const $ = (id) => document.getElementById(id);
// sim point -> world; y overrides the height (floor markers)
const toWorld = (p, y) => new THREE.Vector3(p[0], y ?? (D === 3 ? H + p[2] : ALT), -p[1]);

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
scene.fog = D === 3 ? new THREE.Fog(0x0b1020, 14, 32) : new THREE.Fog(0x0b1020, 9, 22);

const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.02, 100);
const HOME = D === 3 ? { pos: new THREE.Vector3(1.6, 4.6, 8.2), target: new THREE.Vector3(0, H - 0.1, 0) }
  : { pos: new THREE.Vector3(0.5, 2.9, 4.1), target: new THREE.Vector3(0, 0.45, 0) };
const TOP = D === 3 ? { pos: new THREE.Vector3(0, 13, 0.001), target: new THREE.Vector3(0, 0, 0) }
  : { pos: new THREE.Vector3(0, 7.4, 0.001), target: new THREE.Vector3(0, 0, 0) };
camera.position.copy(HOME.pos);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.copy(HOME.target);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI / 2 - 0.05;
controls.minDistance = 1;
controls.maxDistance = D === 3 ? 22 : 14;

scene.add(new THREE.HemisphereLight(0xb8c7ff, 0x1a1f2e, 0.9));
const sun = new THREE.DirectionalLight(0xffffff, 2.0);
sun.position.set(2.5, D === 3 ? 11 : 7, 3);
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
{ // start box (4 x 4 m, or a 4 m cube in 3D), where drones are spawned
  const h = presets.start_box;
  const mat = new THREE.LineBasicMaterial({ color: 0x3a4a78, transparent: true, opacity: 0.7 });
  if (D === 3) {
    const box = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(2 * h, 2 * h, 2 * h)),
      new THREE.LineBasicMaterial({ color: 0x3a4a78, transparent: true, opacity: 0.35 }));
    box.position.set(0, H, 0);
    scene.add(box);
  }
  const pts = [[-h, -h], [h, -h], [h, h], [-h, h]].map((p) => toWorld(p, 0.002));
  scene.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts), mat));
}

// ---------------------------------------------------------------- state
let drones = [];          // live: { drone, pos, vel, prev, acc }
let wrecks = [];          // knocked-out Drone objects (falling or on the floor)
let effects = [];         // landing puffs
let goals = [], covered = [];
let paused = false, speed = 1, tiltGain = 2, accum = 0, targetTime = 0;
// realistic effects (Phase 8), on by default; ?physics=ideal starts with all three off
const physics = { lag: true, drag: true, gravity: true };
if (params.get("physics") === "ideal") physics.lag = physics.drag = physics.gravity = false;
let spellQueue = [], formedFor = 0;
const goalGroup = new THREE.Group(), outlineGroup = new THREE.Group(), drawGroup = new THREE.Group();
const obstGroup = new THREE.Group();
scene.add(goalGroup, outlineGroup, drawGroup, obstGroup);
// 3D: the current target, so it can be redrawn for the drones left after a knock-out (as in Phases 9 and 10)
let target = null;        // { strokes, minPerStroke, u, label, heldOut }
let swarmStarts = [];     // start positions of the current swarm (Replay and policy switches fly from them again)
let freshSwarm = false;   // no step flown yet: headings still to be set toward the goals
// obstacles (3D): spheres and vertical pillars, placed as in Phase 9 training; ?obstacles=0 starts with none
let obstaclesOn = MODE3 && params.get("obstacles") !== "0";
let obstacles = [];       // { c: [x, y, z], r, kind } in sim coordinates
let obstHits = 0;         // drones touching an obstacle (centre within 5 cm of its surface), counted per event
// E2's GRU memory was trained on 10 s flights that start from zero; past that its state drifts (a formed shape falls
// apart after ~20 s, a later target or knock-out fails). So it restarts from zero on every new target, every
// knock-out, and every MEMORY_SPAN seconds, making each stretch look like a training flight.
const MEMORY_SPAN = 10;   // s
let memoryTime = 0;       // s since E2's memory last started from zero
function resetMemory() {
  memoryTime = 0;
  if (policy.kind === "e2") for (const d of drones) d.h = zeroHidden(policy);
}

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
    const pts = st.pts.map((p) => toWorld(p, D === 3 ? undefined : 0.004));
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    const mat = new THREE.LineBasicMaterial({ color: 0x4cc9f0, transparent: true, opacity: 0.35 });
    outlineGroup.add(st.closed ? new THREE.LineLoop(geo, mat) : new THREE.Line(geo, mat));
  }
  resetMemory();
  if (redraw) return;       // the same target with fewer goals: the flight goes on
  targetTime = 0;
  formedFor = 0;
  resetContacts();
  $("hud-target").textContent = label + (heldOut ? "  (not seen in training)" : "");
}

/** 3D: sample the current target with one goal per live drone. */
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

/** After a knock-out (3D): the same placed shape, redrawn with as many goals as drones left. */
function redrawForSurvivors() {
  if (!target || !drones.length) return;
  const g = targetGoals(drones.length);
  if (!g) { toast(`'${target.label}' can't be drawn with ${drones.length} drones; keeping ${goals.length} goals`); return; }
  setGoals(g, target.strokes, target.label, target.heldOut, true);
}

// ---------------------------------------------------------------- obstacles
const obstMat = new THREE.MeshStandardMaterial({ color: 0x9a8670, roughness: 0.75, metalness: 0.05,
  transparent: true, opacity: 0.55, depthWrite: false });

function drawObstacles() {
  obstGroup.clear();
  for (const ob of obstacles) {
    const m = ob.kind === CYLINDER                 // floating pillar, axis vertical (three.js y)
      ? new THREE.Mesh(new THREE.CylinderGeometry(ob.r, ob.r, 2 * ob.hh, 40), obstMat)
      : new THREE.Mesh(new THREE.SphereGeometry(ob.r, 40, 24), obstMat);
    m.position.copy(toWorld(ob.c));
    m.castShadow = m.receiveShadow = true;
    obstGroup.add(m);
  }
  $("hud-obst").textContent = obstaclesOn ? `${obstacles.length}` : "off";
}

/** New obstacles between the drones and the goals (Phase 9 generator), if obstacles are on. Only on a new swarm,
 *  New obstacles, or turning obstacles on: a new target keeps them (keepObstacles). */
let obstaclesPlaced = false;
function rollObstacles() {
  obstaclesPlaced = obstaclesOn && drones.length > 0 && goals.length > 0;
  obstacles = obstaclesPlaced ? sampleObstacles(drones.map((d) => d.pos), goals, OBSTACLES) : [];
  drawObstacles();
}

/** A new target keeps the obstacles, minus those closer than goal_clearance to a new goal (as in training). */
function keepObstacles() {
  if (!obstaclesPlaced) { rollObstacles(); return; }   // first target with obstacles on
  const n = obstacles.length;
  obstacles = obstacles.filter((ob) => goals.every((p) => surfaceDistance(p, [ob]) >= OBSTACLES.goal_clearance));
  if (obstacles.length < n) toast(`Removed ${n - obstacles.length} obstacle${n - obstacles.length > 1 ? "s" : ""} too close to the new goals`);
  drawObstacles();
}

function paintGoals() {
  goalGroup.children.forEach((obj, k) => {
    const g = Math.floor(k / 3);
    obj.material.color.copy(covered[g] ? GOAL_DONE : GOAL_OPEN);
  });
}

// 3D placement of a target: 2D shapes and characters stand upright facing the start camera (x, y) -> (x, 0, y);
// 3D wireframes keep z up. "Random orientation" uses a uniformly random rotation instead, as in training and test.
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
  const entry = kind === "char" ? presets.chars[name] : kind === "shape3d" ? presets3?.shapes3d[name] : presets.shapes[name];
  if (!entry) { toast(`'${name}' can't be drawn with ${N} drones`); return false; }
  const size = kind === "char" ? presets.char_size : kind === "shape3d" ? presets3.shape3d_size : presets.shape_size;
  const strokes = D === 3 ? place3d(entry.strokes, size, kind !== "shape3d") : transform(entry.strokes, size);
  const n = D === 3 && drones.length ? drones.length : N;      // 3D: one goal per live drone
  const pretty = name.replace("3d", " 3D").replace("_", " ");
  const label = kind === "char" ? `Character ${name}` : pretty[0].toUpperCase() + pretty.slice(1);
  const t = { strokes, minPerStroke: kind === "char" ? 2 : 1, u: Math.random(), label, heldOut: entry.split === "held-out" };
  const g = D === 3 ? targetGoals(n, t)
    : sampleGoals(strokes, n, { cornerDeg: presets.corner_deg, minPerStroke: t.minPerStroke, minDist: presets.min_dist, u: t.u });
  if (!g) { toast(`Couldn't place ${n} goals on '${name}'`); return false; }
  lastPreset = [kind, name];
  target = t;
  setGoals(g, strokes, label, t.heldOut);
  if (D === 3) keepObstacles();
  document.querySelectorAll(".buttons button").forEach((b) => b.classList.toggle("active", b.dataset.key === `${kind}:${name}`));
  return true;
}

/** New random starts (and, in 3D, new obstacles for them). */
function newSwarm() {
  spawn(sampleStarts(N, presets.start_box, presets.min_dist, Math.random, D));
  if (D === 3 && target) {           // the full target again if drones were knocked out
    const g = targetGoals(N);
    if (g) setGoals(g, target.strokes, target.label, target.heldOut);
    rollObstacles();
  }
}

/** 3D: fly again from the same starts, target and obstacles (after a policy switch, or Replay). */
function replay() {
  if (!swarmStarts.length) return;
  spawn(swarmStarts);
  if (target) {
    const g = targetGoals(N);
    if (g) setGoals(g, target.strokes, target.label, target.heldOut);
  }
  // obstacles placed for later positions (a target picked mid-flight) may sit on a start or a goal: drop those
  obstacles = obstacles.filter((ob) => swarmStarts.every((p) => surfaceDistance(p, [ob]) >= OBSTACLES.start_clearance)
    && goals.every((p) => surfaceDistance(p, [ob]) >= OBSTACLES.goal_clearance));
  drawObstacles();
}

function spawn(starts) {
  for (const d of drones) scene.remove(d.drone.group);
  for (const w of wrecks) scene.remove(w.group);
  drones = []; wrecks = [];
  swarmStarts = starts.map((p) => [...p]);
  freshSwarm = true;
  memoryTime = 0;
  starts.forEach((p, i) => {
    const drone = new Drone(i / N);
    const hit = new THREE.Mesh(new THREE.SphereGeometry(0.1, 8, 8),
      new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false, colorWrite: false }));
    hit.userData.drone = drone;
    drone.group.add(hit);
    scene.add(drone.group);
    const yaw = goals.length && D === 3 ? yawToward(p, goals) : 0;
    drones.push({ drone, id: nextId++, pos: [...p], vel: p.map(() => 0), prev: [...p], acc: p.map(() => 0), nn: Infinity,
      act: newActuator(), prevZ: 0, yaw, prevYaw: yaw, h: policy.kind === "e2" ? zeroHidden(policy) : null,
      obstHit: false });
  });
  targetTime = 0;
  formedFor = 0;
  resetContacts();
}

function knockOut(entry) {
  drones = drones.filter((d) => d !== entry);
  entry.drone.knockOut(entry.vel);
  wrecks.push(entry.drone);
  if (D === 3) redrawForSurvivors();
  resetMemory();
}

// ---------------------------------------------------------------- simulation
const CONTACT_R = 0.10;   // m, contact (a Crazyflie is ~0.09-0.10 m across): drones light up red
let closest = Infinity, closePairs = 0;
let contacts = 0;         // contact events for the current target: a pair coming closer than CONTACT_R
let inContact = new Set(); // pairs ("id-id") closer than CONTACT_R at the last step
let nextId = 0;
function resetContacts() { contacts = 0; inContact = new Set(); obstHits = 0; }
function simStep() {
  freshSwarm = false;
  if (drones.length) {
    const pos = drones.map((d) => d.pos), vel = drones.map((d) => d.vel);
    drones.forEach((d) => { d.prev = [...d.pos]; d.prevZ = d.act.z; d.prevYaw = d.yaw; });
    let cmd;
    if (memoryTime >= MEMORY_SPAN - 1e-9) resetMemory();
    memoryTime += DT;
    if (policy.kind === "e2") {
      const out = actE2(policy, pos, vel, drones.map((d) => d.yaw), drones.map((d) => d.h), goals, obstacles);
      cmd = out.cmd;
      drones.forEach((d, i) => { d.h = out.hs[i]; });
    } else cmd = act(policy, pos, vel, goals);
    const acc = stepReal(pos, vel, drones.map((d) => d.act), cmd, DT, policy.a_max, physics);
    drones.forEach((d, i) => { d.acc = acc[i]; });
    // heading (the depth camera's direction) follows the horizontal velocity, as in training; drawn for B too
    if (D === 3) for (const d of drones) d.yaw = updateYaw(d.yaw, d.vel, DT, HEADING);
    for (const d of drones) {
      const hit = obstacles.length > 0 && surfaceDistance(d.pos, obstacles) < OBSTACLES.contact_radius;
      if (hit && !d.obstHit) obstHits++;
      d.obstHit = hit;
    }
  }
  targetTime += DT;
  const cov = coverage(drones.map((d) => d.pos), goals, 0.1);
  covered = cov.covered;
  closest = Infinity; closePairs = 0;
  const now = new Set();
  for (const d of drones) d.nn = Infinity;
  for (let i = 0; i < drones.length; i++) for (let j = i + 1; j < drones.length; j++) {
    const a = drones[i], b = drones[j];
    const d = dist(a.pos, b.pos);
    closest = Math.min(closest, d);
    a.nn = Math.min(a.nn, d); b.nn = Math.min(b.nn, d);
    if (d < presets.min_dist) closePairs++;
    if (d < CONTACT_R) {
      const key = `${Math.min(a.id, b.id)}-${Math.max(a.id, b.id)}`;
      if (!inContact.has(key)) contacts++;      // a new contact, not one still going on
      now.add(key);
    }
  }
  inContact = now;
  // spelling: move on once the letter is formed (all live drones on goals) for 1.2 s, or after 9 s
  if (spellQueue.length) {
    formedFor = cov.count >= Math.min(drones.length, goals.length) ? formedFor + DT : 0;
    if (formedFor > 1.2 || targetTime > 9) nextLetter();
  }
}

function nextLetter() {
  while (spellQueue.length) {
    const ch = spellQueue.shift();
    if (setPreset("char", ch)) return;
  }
}

// ---------------------------------------------------------------- drawing
let drawing = false, rawStrokes = [], current = null;
const raycaster = new THREE.Raycaster(), ndc = new THREE.Vector2();
const floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
let savedView = null;

function pointerToFloor(ev) {
  const r = renderer.domElement.getBoundingClientRect();
  ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  const p = new THREE.Vector3();
  return raycaster.ray.intersectPlane(floorPlane, p) ? [p.x, -p.z] : null;
}

function redrawSketch() {
  drawGroup.clear();
  for (const s of rawStrokes) {
    if (s.length < 2) continue;
    drawGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(s.map((p) => toWorld(p, 0.006))),
      new THREE.LineBasicMaterial({ color: 0xffb703 })));
  }
  $("draw-fly").disabled = $("draw-clear").disabled = !rawStrokes.length;
}

function setDrawing(on) {
  drawing = on;
  $("draw-toggle").classList.toggle("active", on);
  $("draw-toggle").textContent = on ? "Drawing… (cancel)" : "Draw a shape";
  $("app").classList.toggle("drawing", on);
  controls.enabled = !on;
  if (on) {
    savedView = { pos: camera.position.clone(), target: controls.target.clone() };
    flyCamera(TOP);
  } else {
    rawStrokes = []; current = null; redrawSketch();
    if (savedView) flyCamera(savedView);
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

// ---------------------------------------------------------------- input
let downAt = null;
renderer.domElement.addEventListener("pointerdown", (ev) => {
  downAt = [ev.clientX, ev.clientY];
  if (!drawing) return;
  const p = pointerToFloor(ev);
  if (p) { current = [p]; rawStrokes.push(current); renderer.domElement.setPointerCapture(ev.pointerId); }
});
renderer.domElement.addEventListener("pointermove", (ev) => {
  if (!drawing || !current) return;
  const p = pointerToFloor(ev), last = current[current.length - 1];
  if (p && Math.hypot(p[0] - last[0], p[1] - last[1]) > 0.02) { current.push(p); redrawSketch(); }
});
renderer.domElement.addEventListener("pointerup", (ev) => {
  if (drawing) { current = null; redrawSketch(); return; }
  if (!downAt || Math.hypot(ev.clientX - downAt[0], ev.clientY - downAt[1]) > 5) return;   // that was an orbit drag
  const r = renderer.domElement.getBoundingClientRect();
  ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  const hit = raycaster.intersectObjects(drones.map((d) => d.drone.group), true)[0];
  if (hit) knockOut(drones.find((d) => d.drone === hit.object.userData.drone));
});

function flyDrawing() {
  const res = drawingToGoals(rawStrokes, N, { sizeRange: presets.size_range, centerJitter: presets.center_jitter,
    cornerDeg: presets.corner_deg, minDist: presets.min_dist });
  if (!res) { toast(`Couldn't fit ${N} goals on that drawing. Try fewer corners or strokes.`); return; }
  spellQueue = [];
  setGoals(res.goals, res.strokes, "Your drawing", true);
  document.querySelectorAll(".buttons button").forEach((b) => b.classList.remove("active"));
  setDrawing(false);
}

// ---------------------------------------------------------------- UI
for (const [name, e] of Object.entries(presets.shapes)) {
  const b = document.createElement("button");
  b.textContent = name[0].toUpperCase() + name.slice(1);
  b.dataset.key = `shape:${name}`;
  if (e.split === "held-out") { b.classList.add("heldout"); b.title = "Not seen in training"; }
  b.onclick = () => { spellQueue = []; setPreset("shape", name); };
  $("shape-buttons").appendChild(b);
}
for (const [ch, e] of Object.entries(presets.chars)) {
  const b = document.createElement("button");
  b.textContent = ch;
  b.dataset.key = `char:${ch}`;
  if (e.split === "held-out") { b.classList.add("heldout"); b.title = "Not seen in training"; }
  b.onclick = () => { spellQueue = []; setPreset("char", ch); };
  $("char-buttons").appendChild(b);
}
$("spell-form").onsubmit = (ev) => {
  ev.preventDefault();
  const word = $("spell-input").value.toUpperCase().replace(/[^A-Z0-9]/g, "");
  const skipped = [...new Set([...word].filter((c) => !presets.chars[c]))];
  spellQueue = [...word].filter((c) => presets.chars[c]);
  if (skipped.length) toast(`Skipping ${skipped.join(", ")} (too detailed for ${N} drones)`);
  nextLetter();
  $("spell-input").blur();
};
if (D === 3) {
  for (const [name, e] of Object.entries(presets3.shapes3d)) {
    const b = document.createElement("button");
    const pretty = name.replace("3d", " 3D").replace("_", " ");
    b.textContent = pretty[0].toUpperCase() + pretty.slice(1);
    b.dataset.key = `shape3d:${name}`;
    if (e.split === "held-out") { b.classList.add("heldout"); b.title = "Not seen in training"; }
    b.onclick = () => { spellQueue = []; setPreset("shape3d", name); };
    $("shape3d-buttons").appendChild(b);
  }
  $("shape3d-section").hidden = false;
  $("draw-section").hidden = true;          // drawing is on the floor plane: 2D mode only
  $("orient").onclick = () => {
    randomOrient = !randomOrient;
    $("orient").classList.toggle("active", randomOrient);
    $("orient").textContent = randomOrient ? "Orientation: random" : "Orientation: upright";
    if (lastPreset && !spellQueue.length) setPreset(...lastPreset);
  };
  $("orient-new").onclick = () => { if (lastPreset && !spellQueue.length) setPreset(...lastPreset); };
}
$("mode-link").href = MODE3 ? "?mode=2d" : "?";
$("mode-link").textContent = MODE3 ? "Switch to 2D (Phase 4 policy)" : "Switch to 3D";
if (MODE3) {
  $("knock-hint").textContent = "Or click any drone. The shape is redrawn with one goal per drone left, as in training (Phases 9 and 10).";
  $("replay").hidden = false;
  $("replay").onclick = replay;
  $("obstacle-section").hidden = false;
  $("hud-obst-row").hidden = $("hud-obsthits-row").hidden = false;
  const paintObst = () => {
    $("obst-toggle").classList.toggle("active", obstaclesOn);
    $("obst-toggle").textContent = `Obstacles: ${obstaclesOn ? "on" : "off"}`;
    $("obst-new").disabled = !obstaclesOn;
  };
  $("obst-toggle").onclick = () => { obstaclesOn = !obstaclesOn; paintObst(); rollObstacles(); };
  $("obst-new").onclick = rollObstacles;
  paintObst();
}
if (MODE3 && !CUSTOM) {
  const sel = $("policy-select");
  for (const [k, p] of Object.entries(POLICIES3D)) sel.add(new Option(p.label, k, false, k === policyKey));
  sel.hidden = false;
  sel.onchange = async () => {
    sel.disabled = true;
    try {
      policyKey = sel.value;
      policy = await loadPolicy(POLICIES3D[policyKey].file);
      showPolicy();
      replay();                     // same starts, target and obstacles: a fair comparison
    } finally { sel.disabled = false; sel.blur(); }
  };
}
$("draw-toggle").onclick = () => setDrawing(!drawing);
$("draw-clear").onclick = () => { rawStrokes = []; redrawSketch(); };
$("draw-fly").onclick = flyDrawing;
$("knock-random").onclick = () => { if (drones.length) knockOut(drones[Math.floor(Math.random() * drones.length)]); };
$("reset").onclick = newSwarm;
$("pause").onclick = togglePause;
$("view").onclick = () => {
  const top = $("view").textContent === "Top view";
  flyCamera(top ? TOP : HOME);
  $("view").textContent = top ? "3D view" : "Top view";
};
for (const k of ["lag", "drag", "gravity"]) {
  const b = $(`fx-${k}`);
  const paint = () => { b.classList.toggle("active", physics[k]); b.textContent = `${k[0].toUpperCase() + k.slice(1)}: ${physics[k] ? "on" : "off"}`; };
  b.onclick = () => { physics[k] = !physics[k]; paint(); };
  paint();
}
$("speed").oninput = (e) => { speed = +e.target.value; $("speed-val").textContent = `${speed}×`; };
$("tilt").oninput = (e) => { tiltGain = +e.target.value; $("tilt-val").textContent = `${tiltGain}×`; };
function togglePause() { paused = !paused; $("pause").textContent = paused ? "Play" : "Pause"; }
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  if (e.code === "Space") { e.preventDefault(); togglePause(); }
  else if ((e.key === "d" || e.key === "D") && D === 2) setDrawing(!drawing);
  else if (e.key === "k" || e.key === "K") $("knock-random").click();
  else if (e.key === "r" || e.key === "R") newSwarm();
  else if (e.key === "Enter" && drawing && rawStrokes.length) flyDrawing();
  else if (e.key === "Escape" && drawing) setDrawing(false);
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
  $("hud-closest").textContent = Number.isFinite(closest) ? `${(closest * 100).toFixed(0)} cm` : "–";
  $("hud-closest").className = closest < 0.1 ? "bad" : "";
  $("hud-close").textContent = closePairs;
  $("hud-contacts").textContent = contacts;
  $("hud-contacts").className = contacts ? "bad" : "good";
  $("hud-obsthits").textContent = obstHits;
  $("hud-obsthits").className = obstHits ? "bad" : "good";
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
    d.drone.fly(p[0], -p[1], D === 3 ? H + p[2] : ALT + d.prevZ + (d.act.z - d.prevZ) * alpha, d.acc, dtSim, tiltGain,
      time, d.prevYaw + dy * alpha);
    d.drone.setAlert(d.nn < CONTACT_R || d.obstHit, d.nn < presets.min_dist, dtSim, time);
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

function showPolicy() {
  $("policy-label").textContent = `policy: ${policy.source} (it ${policy.iteration}` +
    (policy.val_coverage != null ? `, val ${(policy.val_coverage * 100).toFixed(1)}%)` : ")");
  $("policy-hint").hidden = policy.kind !== "e2";
}
showPolicy();
newSwarm();
if (D === 3) setPreset("shape3d", "cube"); else setPreset("shape", "circle");
// ?t=8 starts 8 s into the flight (handy for screenshots); ?shape=star, ?shape3d=helix or ?char=A picks the target
if (params.get("char")) setPreset("char", params.get("char").toUpperCase());
else if (params.get("shape")) setPreset("shape", params.get("shape"));
else if (params.get("shape3d") && D === 3) setPreset("shape3d", params.get("shape3d"));
for (let k = 0; k < Math.round(+(params.get("t") || 0) / DT); k++) simStep();
paintGoals();
frame();
