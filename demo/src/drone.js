// Procedural quadrotor (X configuration, Crazyflie-like proportions, drawn ~1.6x real size so it reads on screen).
// Units: metres; three.js y is up. The body tilts toward its acceleration, propellers spin.
import * as THREE from "three";

const G = 9.81;
const R_ARM = 0.06;           // centre to motor
const PROP_R = 0.026;         // propeller radius

const darkMat = new THREE.MeshStandardMaterial({ color: 0x2a2f38, roughness: 0.55, metalness: 0.35 });
const armMat = new THREE.MeshStandardMaterial({ color: 0x1b1e24, roughness: 0.6, metalness: 0.2 });
const motorMat = new THREE.MeshStandardMaterial({ color: 0xb8bec9, roughness: 0.3, metalness: 0.85 });
const bladeMat = new THREE.MeshStandardMaterial({ color: 0xe8ecf2, roughness: 0.4, metalness: 0.0 });
const discMat = new THREE.MeshBasicMaterial({ color: 0xdfe8ff, transparent: true, opacity: 0.13, depthWrite: false, side: THREE.DoubleSide });

const bodyGeo = new THREE.BoxGeometry(0.046, 0.012, 0.046);
const canopyGeo = new THREE.BoxGeometry(0.028, 0.007, 0.034);
const armGeo = new THREE.BoxGeometry(2 * R_ARM + 0.012, 0.005, 0.008);
const motorGeo = new THREE.CylinderGeometry(0.0085, 0.0085, 0.014, 16);
const bladeGeo = new THREE.BoxGeometry(2 * PROP_R, 0.0015, 0.0075);
const discGeo = new THREE.CircleGeometry(PROP_R, 32);
const ledGeo = new THREE.SphereGeometry(0.0032, 8, 8);
const haloGeo = new THREE.TorusGeometry(0.085, 0.006, 8, 48);   // ~0.21 m across after the 1.25x scale
const CONTACT = new THREE.Color(0xff2d2d), NEAR = new THREE.Color(0xffb020);
const HOLD = 0.6;             // s, a contact keeps the drone lit this long after it ends (so brief brushes show)

export class Drone {
  constructor(hue) {
    this.group = new THREE.Group();          // position + attitude
    this.color = new THREE.Color().setHSL(hue, 0.75, 0.55);
    const canopyMat = new THREE.MeshStandardMaterial({ color: this.color, emissive: this.color, emissiveIntensity: 0.25, roughness: 0.4 });
    const parts = [new THREE.Mesh(bodyGeo, darkMat), new THREE.Mesh(canopyGeo, canopyMat)];
    parts[1].position.y = 0.009;
    for (const a of [Math.PI / 4, -Math.PI / 4]) {
      const arm = new THREE.Mesh(armGeo, armMat);
      arm.rotation.y = a;
      parts.push(arm);
    }
    this.props = [];
    for (let k = 0; k < 4; k++) {
      const ang = Math.PI / 4 + (k * Math.PI) / 2;
      const x = R_ARM * Math.cos(ang), z = R_ARM * Math.sin(ang);
      const motor = new THREE.Mesh(motorGeo, motorMat);
      motor.position.set(x, 0.004, z);
      const prop = new THREE.Group();
      prop.position.set(x, 0.0125, z);
      prop.add(new THREE.Mesh(bladeGeo, bladeMat));
      const disc = new THREE.Mesh(discGeo, discMat.clone());   // own material: its opacity fades when knocked out
      disc.rotation.x = -Math.PI / 2;
      prop.add(disc);
      prop.userData.dir = k % 2 ? 1 : -1;   // diagonal pairs spin the same way
      prop.rotation.y = Math.random() * Math.PI;
      this.props.push(prop);
      parts.push(motor, prop);
    }
    // LEDs: front (+x) green, back red
    this.leds = [];
    for (const [x, c] of [[0.024, 0x39ff88], [-0.024, 0xff3b3b]]) {
      const m = new THREE.MeshBasicMaterial({ color: c });
      const led = new THREE.Mesh(ledGeo, m);
      led.position.set(x, -0.007, 0);
      this.leds.push(led);
      parts.push(led);
    }
    for (const p of parts) { p.castShadow = true; this.group.add(p); }
    // proximity alert: a halo around the drone and a glowing canopy (red = contact, amber = near)
    this.canopyMat = canopyMat;
    this.halo = new THREE.Mesh(haloGeo, new THREE.MeshBasicMaterial({ color: CONTACT, transparent: true, opacity: 0, depthWrite: false }));
    this.halo.rotation.x = Math.PI / 2;
    this.halo.visible = false;
    this.group.add(this.halo);
    this.heat = 0;            // 1 during a contact, fading to 0 over HOLD seconds afterwards
    this.group.traverse((o) => { o.userData.drone = this; });
    this.group.scale.setScalar(1.25);   // ~0.21 m tip to tip: a bit larger than a Crazyflie so it reads on screen

    this.accSmooth = new THREE.Vector3();
    this.spin = 1;            // propeller speed factor (1 = flying, -> 0 when knocked out)
    this.phase = Math.random() * 10;
    this.alive = true;
    this.fall = null;         // { vel: Vector3, omega: Vector3, landed }
  }

  /** Flying: place at (x, z) on the flight plane, tilt toward the acceleration (sim units), nose (+x, green LED)
   *  along the heading yaw (sim angle from +x toward +y; the camera of the depth policy looks this way). */
  fly(x, z, altitude, acc, dt, tiltGain, time, yaw = 0) {
    // low-pass the commanded acceleration so the attitude moves like a real airframe (~0.12 s)
    const k = 1 - Math.exp(-dt / 0.12);
    this.accSmooth.lerp(new THREE.Vector3(acc[0], 0, -acc[1]), k);
    // thrust points along (a + g): tilt angle atan(|a| / g), optionally exaggerated for visibility
    const up = new THREE.Vector3(this.accSmooth.x * tiltGain, G, this.accSmooth.z * tiltGain).normalize();
    const Y = new THREE.Vector3(0, 1, 0);
    this.group.quaternion.setFromUnitVectors(Y, up).multiply(new THREE.Quaternion().setFromAxisAngle(Y, yaw));
    const bob = 0.004 * Math.sin(2.1 * time + this.phase);
    this.group.position.set(x, altitude + bob, z);
    const throttle = Math.hypot(this.accSmooth.length(), G) / G;    // 1 at hover
    this.spinProps(dt, 34 * throttle);
  }

  /** Proximity alert from the nearest other drone: contact (< 10 cm) lights it red, near (< 15 cm) amber. */
  setAlert(contact, near, dt, time) {
    this.heat = contact ? 1 : Math.max(0, this.heat - dt / HOLD);
    const h = this.halo, m = h.material;
    if (this.heat > 0) {
      h.visible = true;
      m.color.copy(CONTACT);
      m.opacity = 0.95 * this.heat;
      h.scale.setScalar(1 + 0.12 * Math.sin(time * 25) * this.heat);   // fast pulse while it lasts
      this.canopyMat.emissive.copy(this.color).lerp(CONTACT, this.heat);
      this.canopyMat.emissiveIntensity = 0.25 + 1.6 * this.heat;
    } else {
      h.visible = near;
      m.color.copy(NEAR);
      m.opacity = 0.5;
      h.scale.setScalar(1);
      this.canopyMat.emissive.copy(this.color);
      this.canopyMat.emissiveIntensity = 0.25;
    }
  }

  spinProps(dt, omega) {
    for (const p of this.props) {
      p.rotation.y += p.userData.dir * omega * this.spin * dt;
      p.children[1].material.opacity = 0.13 * this.spin;
    }
  }

  /** Knock out: keep the current velocity (sim units), add a jolt, then fall and tumble. */
  knockOut(vel) {
    this.alive = false;
    this.setAlert(false, false, HOLD, 0);
    this.fall = {
      vel: new THREE.Vector3(vel[0] + (Math.random() - 0.5), 0.6 + Math.random() * 0.5, -vel[1] + (Math.random() - 0.5)),
      omega: new THREE.Vector3((Math.random() - 0.5) * 14, (Math.random() - 0.5) * 8, (Math.random() - 0.5) * 14),
      landed: false,
    };
    for (const l of this.leds) l.material.color.set(0xff2020);
  }

  /** Falling under gravity until it hits the floor; returns true on the frame it lands. */
  updateFall(dt) {
    const f = this.fall;
    this.spin = Math.max(0, this.spin - dt * 1.2);
    this.spinProps(dt, 34);
    if (f.landed) return false;
    f.vel.y -= G * dt;
    this.group.position.addScaledVector(f.vel, dt);
    const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(f.omega.x * dt, f.omega.y * dt, f.omega.z * dt));
    this.group.quaternion.multiply(q);
    if (this.group.position.y <= 0.012) {
      f.landed = true;
      this.group.position.y = 0.012;
      const flip = Math.random() < 0.35 ? Math.PI : 0;     // sometimes it ends upside down
      this.group.quaternion.setFromEuler(new THREE.Euler(flip, Math.random() * Math.PI * 2, 0));
      for (const l of this.leds) l.material.color.set(0x551010);
      return true;
    }
    return false;
  }
}
