// Live demo: the trained policy flies 16 point-mass drones (same simulator as training, dt 0.05 s),
// drawn as 3D quadrotors. Sim (x, y) maps to three.js (x, -z); drones fly at ALT metres.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { step, sampleStarts } from "./core/sim.js";
import { act } from "./core/policy.js";
import { sampleGoals, transform, drawingToGoals } from "./core/shapes.js";
import { coverage } from "./core/hungarian.js";
import { Drone } from "./drone.js";

const ALT = 1.0;
const [policy, presets] = await Promise.all([
  // ?policy=phase2 loads assets/policy_phase2.json (export_demo.py --name phase2), e.g. to compare with the default
  fetch(new URLSearchParams(location.search).get("policy") ? `assets/policy_${new URLSearchParams(location.search).get("policy")}.json` : "assets/policy.json").then((r) => r.json()),
  fetch("assets/presets.json").then((r) => r.json()),
]);
const N = policy.n_train, DT = policy.dt;
const $ = (id) => document.getElementById(id);
const toWorld = (p, y = ALT) => new THREE.Vector3(p[0], y, -p[1]);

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
scene.fog = new THREE.Fog(0x0b1020, 9, 22);

const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.02, 100);
const HOME = { pos: new THREE.Vector3(0.5, 2.9, 4.1), target: new THREE.Vector3(0, 0.45, 0) };
const TOP = { pos: new THREE.Vector3(0, 7.4, 0.001), target: new THREE.Vector3(0, 0, 0) };
camera.position.copy(HOME.pos);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.copy(HOME.target);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI / 2 - 0.05;
controls.minDistance = 1;
controls.maxDistance = 14;

scene.add(new THREE.HemisphereLight(0xb8c7ff, 0x1a1f2e, 0.9));
const sun = new THREE.DirectionalLight(0xffffff, 2.0);
sun.position.set(2.5, 7, 3);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4, near: 1, far: 20 });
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
{ // start box (4 x 4 m), where drones are spawned
  const h = presets.start_box;
  const pts = [[-h, -h], [h, -h], [h, h], [-h, h]].map((p) => toWorld(p, 0.002));
  scene.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.LineBasicMaterial({ color: 0x3a4a78, transparent: true, opacity: 0.7 })));
}

// ---------------------------------------------------------------- state
let drones = [];          // live: { drone, pos, vel, prev, acc }
let wrecks = [];          // knocked-out Drone objects (falling or on the floor)
let effects = [];         // landing puffs
let goals = [], covered = [];
let paused = false, speed = 1, tiltGain = 2, accum = 0, targetTime = 0;
let spellQueue = [], formedFor = 0;
const goalGroup = new THREE.Group(), outlineGroup = new THREE.Group(), drawGroup = new THREE.Group();
scene.add(goalGroup, outlineGroup, drawGroup);

const ringGeo = new THREE.TorusGeometry(0.06, 0.0045, 8, 40);
const dotGeo = new THREE.CircleGeometry(0.03, 24);
const GOAL_OPEN = new THREE.Color(0x4cc9f0), GOAL_DONE = new THREE.Color(0x80ed99);

function setGoals(newGoals, strokes, label, heldOut) {
  goals = newGoals;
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
    const pts = st.pts.map((p) => toWorld(p, 0.004));
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    const mat = new THREE.LineBasicMaterial({ color: 0x4cc9f0, transparent: true, opacity: 0.35 });
    outlineGroup.add(st.closed ? new THREE.LineLoop(geo, mat) : new THREE.Line(geo, mat));
  }
  targetTime = 0;
  formedFor = 0;
  resetContacts();
  $("hud-target").textContent = label + (heldOut ? "  (not seen in training)" : "");
}

function paintGoals() {
  goalGroup.children.forEach((obj, k) => {
    const g = Math.floor(k / 3);
    obj.material.color.copy(covered[g] ? GOAL_DONE : GOAL_OPEN);
  });
}

function setPreset(kind, name) {
  const entry = kind === "char" ? presets.chars[name] : presets.shapes[name];
  if (!entry) { toast(`'${name}' can't be drawn with ${N} drones`); return false; }
  const size = kind === "char" ? presets.char_size : presets.shape_size;
  const strokes = transform(entry.strokes, size);
  const g = sampleGoals(strokes, N, { cornerDeg: presets.corner_deg, minPerStroke: kind === "char" ? 2 : 1, minDist: presets.min_dist });
  if (!g) { toast(`Couldn't place ${N} goals on '${name}'`); return false; }
  setGoals(g, strokes, kind === "char" ? `Character ${name}` : name[0].toUpperCase() + name.slice(1), entry.split === "held-out");
  document.querySelectorAll(".buttons button").forEach((b) => b.classList.toggle("active", b.dataset.key === `${kind}:${name}`));
  return true;
}

function newSwarm() {
  for (const d of drones) scene.remove(d.drone.group);
  for (const w of wrecks) scene.remove(w.group);
  drones = []; wrecks = [];
  sampleStarts(N, presets.start_box, presets.min_dist).forEach((p, i) => {
    const drone = new Drone(i / N);
    const hit = new THREE.Mesh(new THREE.SphereGeometry(0.1, 8, 8),
      new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false, colorWrite: false }));
    hit.userData.drone = drone;
    drone.group.add(hit);
    scene.add(drone.group);
    drones.push({ drone, id: nextId++, pos: [...p], vel: [0, 0], prev: [...p], acc: [0, 0], nn: Infinity });
  });
  targetTime = 0;
  formedFor = 0;
  resetContacts();
}

function knockOut(entry) {
  drones = drones.filter((d) => d !== entry);
  entry.drone.knockOut(entry.vel);
  wrecks.push(entry.drone);
}

// ---------------------------------------------------------------- simulation
const CONTACT_R = 0.10;   // m, contact (a Crazyflie is ~0.09-0.10 m across): drones light up red
let closest = Infinity, closePairs = 0;
let contacts = 0;         // contact events for the current target: a pair coming closer than CONTACT_R
let inContact = new Set(); // pairs ("id-id") closer than CONTACT_R at the last step
let nextId = 0;
function resetContacts() { contacts = 0; inContact = new Set(); }
function simStep() {
  if (drones.length) {
    const pos = drones.map((d) => d.pos), vel = drones.map((d) => d.vel);
    drones.forEach((d) => { d.prev = [...d.pos]; });
    const cmd = act(policy, pos, vel, goals);
    const acc = step(pos, vel, cmd, DT, policy.a_max);
    drones.forEach((d, i) => { d.acc = acc[i]; });
  }
  targetTime += DT;
  const cov = coverage(drones.map((d) => d.pos), goals, 0.1);
  covered = cov.covered;
  closest = Infinity; closePairs = 0;
  const now = new Set();
  for (const d of drones) d.nn = Infinity;
  for (let i = 0; i < drones.length; i++) for (let j = i + 1; j < drones.length; j++) {
    const a = drones[i], b = drones[j];
    const d = Math.hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1]);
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
$("speed").oninput = (e) => { speed = +e.target.value; $("speed-val").textContent = `${speed}×`; };
$("tilt").oninput = (e) => { tiltGain = +e.target.value; $("tilt-val").textContent = `${tiltGain}×`; };
function togglePause() { paused = !paused; $("pause").textContent = paused ? "Play" : "Pause"; }
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  if (e.code === "Space") { e.preventDefault(); togglePause(); }
  else if (e.key === "d" || e.key === "D") setDrawing(!drawing);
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
    const x = d.prev[0] + (d.pos[0] - d.prev[0]) * alpha, y = d.prev[1] + (d.pos[1] - d.prev[1]) * alpha;
    d.drone.fly(x, -y, ALT, d.acc, dtSim, tiltGain, time);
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

$("policy-label").textContent = `policy: ${policy.source} (it ${policy.iteration}` +
  (policy.val_coverage != null ? `, val ${(policy.val_coverage * 100).toFixed(1)}%)` : ")");
newSwarm();
setPreset("shape", "circle");
// ?t=8 starts 8 s into the flight (handy for screenshots); ?shape=star or ?char=A picks the target
const params = new URLSearchParams(location.search);
if (params.get("char")) setPreset("char", params.get("char").toUpperCase());
else if (params.get("shape")) setPreset("shape", params.get("shape"));
for (let k = 0; k < Math.round(+(params.get("t") || 0) / DT); k++) simStep();
paintGoals();
frame();
