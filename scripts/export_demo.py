"""Export a trained policy and the preset shapes for the browser demo (demo/).

    uv run python scripts/export_demo.py                                  # the Phase 4 policy (w10 full), the default
    uv run python scripts/export_demo.py --run runs/phase2/seed0 --name phase2   # extra policy, ?policy=phase2
    uv run python scripts/export_demo.py --run archive/attempt3_dec2026/runs/run2_fullview_5s   # any other run folder's best.pt
    uv run python scripts/export_demo.py --three-d                       # the Phase 7 3D policy (B_scratch), 3D mode

Writes
  demo/assets/policy.json    MLP weights + observation settings + simulator constants
  demo/assets/presets.json   preset shapes (unit strokes) and Hershey characters, with train / held-out labels
  demo/test/cases.json       reference observations, actions and goal points from Python, for demo/test/check.mjs
With --three-d (default run runs/phase7/B_scratch/seed0):
  demo/assets/policy_3d.json   the 3D policy (dim 3)
  demo/assets/presets3d.json   unit 3D wireframes (shapes3d), train / held-out labels
  demo/test/cases3d.json       3D reference observations, actions and goal points
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so `import swarm` works from scripts/

from swarm.config import ROOT, load_config
from swarm.dataset import char_split
from swarm.policy import load_policy, policy_observe
from swarm.shapes import Stroke, glyph_strokes, sample_goals, transform, unit_shape

DEMO = ROOT / "demo"
SHAPES = {  # name -> unit strokes (fixed versions of the random families)
    "circle": unit_shape("circle", None),
    "ellipse": [Stroke(np.stack([np.cos(a := 2 * np.pi * np.arange(240) / 240), 0.65 * np.sin(a)], -1), True)],
    "square": unit_shape("square", None),
    "rectangle": [Stroke(np.array([[1, 0.65], [-1, 0.65], [-1, -0.65], [1, -0.65]], float), True)],
    "triangle": unit_shape("triangle", None),
    "pentagon": unit_shape("pentagon", None),
    "hexagon": unit_shape("hexagon", None),
    "star": unit_shape("star", None),
    "heart": unit_shape("heart", None),
    "spiral": unit_shape("spiral", None),
}


def strokes_json(strokes):
    # full precision: rounding changes how ties between equal-length edges break (e.g. the star's 10 edges)
    return [dict(pts=np.asarray(s.pts, float).tolist(), closed=bool(s.closed)) for s in strokes]


def export_policy(run: Path, cfg) -> dict:
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    pol = load_policy(run, cfg)
    lin = [m for m in pol.net if isinstance(m, torch.nn.Linear)]
    pc = vars(pol.pcfg)
    return dict(
        source=str(run.relative_to(ROOT)), iteration=int(ck.get("it", -1)),
        val_coverage=float(ck["val"]["mean"]["coverage"]) if "val" in ck else None,
        layers=[dict(W=l.weight.detach().numpy().round(7).tolist(), b=l.bias.detach().numpy().round(7).tolist())
                for l in lin],
        activation="silu", a_max=cfg.sim.a_max, dt=cfg.sim.dt,
        k_neighbors=pc["k_neighbors"], k_goals=pc["k_goals"], taken_radius=pc["taken_radius"],
        sense_radius=pc.get("sense_radius", 0.0), n_train=cfg.data.n_min, dim=int(pc.get("dim", 2)),
    ), pol


def physics_case(pol, dim, seed) -> dict:
    """20 policy steps with lag, drag and gravity on (swarm/realsim.py, the demo's defaults), for check.mjs."""
    from swarm.realsim import Effects, fly
    rng = np.random.default_rng(seed)
    start = torch.tensor(rng.uniform(-2, 2, (1, 16, dim)), dtype=torch.float32)
    goals = torch.tensor(rng.uniform(-1.5, 1.5, (1, 16, dim)), dtype=torch.float32)
    out = fly(pol, start, goals, Effects(lag=True, theta1=0.05, theta2=0.46, gravity=True), steps=20)
    return dict(start=start[0].tolist(), goals=goals[0].tolist(), pos=out["pos"][0].tolist())


def export_presets(cfg) -> dict:
    train_chars, test_chars = char_split(cfg, cfg.data.n_min)
    chars = {}
    for ch in cfg.data.chars:
        st = glyph_strokes(ch, cfg.data.font)
        g = sample_goals(transform(st, cfg.data.test_size, 0, (0, 0)), cfg.data.n_min, np.random.default_rng(0),
                         cfg.data.corner_angle_deg, min_per_stroke=2, min_dist=cfg.loss.d_min)
        if g is not None:
            chars[ch] = dict(strokes=strokes_json(st), split="held-out" if ch in test_chars else "train")
    shapes = {k: dict(strokes=strokes_json(v), split="held-out" if k in cfg.data.shape_test else "train")
              for k, v in SHAPES.items()}
    return dict(shapes=shapes, chars=chars, shape_size=1.5, char_size=cfg.data.test_size,
                corner_deg=cfg.data.corner_angle_deg, min_dist=cfg.loss.d_min, start_box=cfg.data.start_box,
                size_range=cfg.data.size_range, center_jitter=cfg.data.center_jitter)


def export_cases(pol, cfg) -> dict:
    """Reference values: observations/actions at N = 16 and N = 13 (3 drones knocked out, 16 goals),
    and goal points for shapes whose sampling has no random offset (they have corners)."""
    rng = np.random.default_rng(7)
    cases = []
    for n in (16, 13):
        pos = torch.tensor(rng.uniform(-2, 2, (1, n, 2)), dtype=torch.float32)
        vel = torch.tensor(rng.normal(0, 0.5, (1, n, 2)), dtype=torch.float32)
        goals = torch.tensor(rng.uniform(-1.5, 1.5, (1, 16, 2)), dtype=torch.float32)
        pos[0, 0] = goals[0, 3] + 0.05                                   # one drone on a goal -> a taken flag
        with torch.no_grad():
            obs = policy_observe(pos, vel, goals, pol.pcfg)
            act = pol(obs)
        cases.append(dict(pos=pos[0].tolist(), vel=vel[0].tolist(), goals=goals[0].tolist(),
                          obs=obs[0].tolist(), act=act[0].tolist()))
    goal_cases = []
    for name, strokes, mps, size in [("square", SHAPES["square"], 1, 1.5), ("star", SHAPES["star"], 1, 1.5),
                                     ("E", glyph_strokes("E"), 2, 1.5), ("A", glyph_strokes("A"), 2, 1.5),
                                     ("spiral", SHAPES["spiral"], 1, 1.5)]:
        g = sample_goals(transform(strokes, size, 0, (0, 0)), 16, np.random.default_rng(0),
                         cfg.data.corner_angle_deg, min_per_stroke=mps, min_dist=cfg.loss.d_min)
        goal_cases.append(dict(name=name, strokes=strokes_json(strokes), size=size, min_per_stroke=mps,
                               goals=None if g is None else np.asarray(g).tolist()))
    return dict(policy_cases=cases, goal_cases=goal_cases, physics_case=physics_case(pol, 2, 9))


def export_3d(run: Path):
    """The 3D policy, the 3D wireframes (unit size, z up) and 3D reference cases for check.mjs."""
    from swarm.shapes3d import TEST_3D, TRAIN_3D, unit_shape3d
    cfg = load_config(**{"sim.dim": 3, "policy.dim": 3})
    pj, pol = export_policy(run, cfg)
    shapes = {f: dict(strokes=strokes_json(unit_shape3d(f, np.random.default_rng(3))),
                      split="held-out" if f in TEST_3D else "train") for f in TRAIN_3D + TEST_3D}
    presets = dict(shapes3d=shapes, shape3d_size=1.5)
    rng = np.random.default_rng(8)
    cases = []
    for n in (16, 13):
        pos = torch.tensor(rng.uniform(-2, 2, (1, n, 3)), dtype=torch.float32)
        vel = torch.tensor(rng.normal(0, 0.5, (1, n, 3)), dtype=torch.float32)
        goals = torch.tensor(rng.uniform(-1.5, 1.5, (1, 16, 3)), dtype=torch.float32)
        pos[0, 0] = goals[0, 3] + 0.05
        with torch.no_grad():
            obs = policy_observe(pos, vel, goals, pol.pcfg)
            act = pol(obs)
        cases.append(dict(pos=pos[0].tolist(), vel=vel[0].tolist(), goals=goals[0].tolist(),
                          obs=obs[0].tolist(), act=act[0].tolist()))
    goal_cases = []
    for f in ["cube", "pyramid", "prism"]:          # cornered only (smooth rings get a random phase)
        st = [Stroke(np.asarray(s["pts"]) * 1.5, s["closed"]) for s in shapes[f]["strokes"]]
        g = sample_goals(st, 16, np.random.default_rng(0), cfg.data.corner_angle_deg, min_per_stroke=1,
                         min_dist=cfg.loss.d_min)
        goal_cases.append(dict(name=f, strokes=shapes[f]["strokes"], size=1.5, min_per_stroke=1,
                               goals=None if g is None else np.asarray(g).tolist()))
    (DEMO / "assets/policy_3d.json").write_text(json.dumps(pj))
    (DEMO / "assets/presets3d.json").write_text(json.dumps(presets))
    (DEMO / "test/cases3d.json").write_text(json.dumps(dict(policy_cases=cases, goal_cases=goal_cases,
                                                            physics_case=physics_case(pol, 3, 10))))
    print(f"exported {pj['source']} (it {pj['iteration']}, val coverage {pj['val_coverage']}) to demo/assets/policy_3d.json")


def _b64(t: torch.Tensor) -> str:
    import base64
    return base64.b64encode(t.detach().float().contiguous().numpy().astype("<f4").tobytes()).decode()


def export_e2(ckpt: Path, name: str = "3d_e2"):
    """Phase 9 depth-camera policy E2 (Back to Newton CNN + GRU, docs/phase9.md) for the demo's 3D mode.

    Writes demo/assets/policy_<name>.json (weights as base64 little-endian float32, plus camera, heading, obstacle and
    observation settings) and demo/test/cases_<name>.json: depth images, observations and one network step for random
    states with obstacles (N = 16, and N = 13 with 13 goals: a redrawn shape after 3 knock-outs), and a 20-step
    closed-loop flight (rollout9e, depth noise off, as in the Phase 9 evaluation)."""
    from swarm.obstacles import pad_obstacles, sample_obstacles
    from swarm.phase9 import NO_DROP, camera_dirs, observe9, render_depth, rotate_to_world
    from swarm.phase9e import make_e2, rollout9e
    from swarm.train9e import DEFAULTS
    cfg = load_config(**DEFAULTS)
    p9 = cfg.phase9
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    pol = make_e2(p9, cfg.sim.a_max)
    pol.load_state_dict(ck["state_dict"])
    pol.eval()
    sd = pol.state_dict()
    weights = {k: dict(shape=list(v.shape), data=_b64(v)) for k, v in sd.items()}
    pj = dict(
        kind="e2", source=str(ckpt.relative_to(ROOT)), iteration=int(ck.get("it", -1)), val_coverage=None,
        weights=weights, hidden=pol.hidden, leaky=0.05, a_max=cfg.sim.a_max, dt=cfg.sim.dt, dim=3, n_train=16,
        k_neighbors=15, k_goals=16, taken_radius=0.2, flags=True,
        camera=dict(img_w=p9.img_w, img_h=p9.img_h, pool=p9.pool, fov_x_half_tan=p9.fov_x_half_tan,
                    cam_pitch_deg=p9.cam_pitch_deg, depth_min=p9.depth_min, depth_max=p9.depth_max,
                    drone_r_xy=p9.drone_r_xy, drone_r_z=p9.drone_r_z),
        heading=dict(yaw_rate=p9.yaw_rate, yaw_min_speed=p9.yaw_min_speed),
        obstacles=dict(n_max=p9.n_obstacles_max, radius_range=list(p9.radius_range), place_jitter=p9.place_jitter,
                       place_tries=p9.place_tries, start_clearance=p9.start_clearance,
                       goal_clearance=p9.goal_clearance, contact_radius=cfg.metrics.obstacle_contact_radius),
    )
    # reference cases
    rng = np.random.default_rng(11)
    cases = []
    for n in (16, 13):
        pos = rng.uniform(-2, 2, (n, 3))
        goals = rng.uniform(-1.5, 1.5, (n, 3))
        ob = []
        while len(ob) < 6:                                  # guaranteed obstacles, some right in front of drones
            ob = sample_obstacles(pos, [goals], rng, p9).tolist()
        ob = np.array(ob)
        obst, mask = pad_obstacles([ob], p9.n_obstacles_max)
        P = torch.tensor(pos[None], dtype=torch.float32)
        V = torch.tensor(rng.normal(0, 0.6, (1, n, 3)), dtype=torch.float32)
        Y = torch.tensor(rng.uniform(-np.pi, np.pi, (1, n)), dtype=torch.float32)
        G = torch.tensor(goals[None], dtype=torch.float32)
        P[0, 0] = G[0, 3] + 0.05                              # a taken flag
        alive = torch.ones(1, n, dtype=torch.bool)
        H0 = torch.tensor(rng.normal(0, 0.3, (n, pol.hidden)), dtype=torch.float32)
        with torch.no_grad():
            img = render_depth(P, Y, alive, obst, mask, camera_dirs(p9, "cpu"), p9, noise=False)[0]
            obs = observe9(P, V, Y, G, torch.ones(1, n, dtype=torch.bool), alive, 15, 16, True, 0.2)[0]
            a_h, h1 = pol(img, obs, H0)
            u = rotate_to_world(a_h[None], torch.cos(Y), torch.sin(Y))[0]
        cases.append(dict(pos=P[0].tolist(), vel=V[0].tolist(), yaw=Y[0].tolist(), goals=G[0].tolist(),
                          obst=ob.tolist(), h=H0.tolist(), img=img.reshape(n, -1).tolist(), obs=obs.tolist(),
                          act=u.tolist(), h_next=h1.tolist()))
    # closed loop: 20 steps from rest, obstacles, ideal physics
    n = 16
    start = rng.uniform(-2, 2, (n, 3))
    goals = rng.uniform(-1.5, 1.5, (n, 3))
    ob = []
    while len(ob) < 6:
        ob = sample_obstacles(start, [goals], rng, p9).tolist()
    ob = np.array(ob)
    obst, mask = pad_obstacles([ob], p9.n_obstacles_max)
    f = lambda x: torch.tensor(np.asarray(x)[None], dtype=torch.float32)
    sc = dict(start=f(start), goals=f(goals), goals_after=f(goals), goal_valid_after=torch.ones(1, n, dtype=torch.bool),
              alive_after=torch.ones(1, n, dtype=torch.bool), t_drop=torch.tensor([NO_DROP]), obst=obst, obst_mask=mask)
    with torch.no_grad():
        fl = rollout9e(pol, sc, cfg.sim, p9, noise=False, steps=20)
    loop = dict(start=start.tolist(), goals=goals.tolist(), obst=ob.tolist(), pos=fl.pos[0].tolist(),
                yaw=fl.yaw[0].tolist())
    (DEMO / f"assets/policy_{name}.json").write_text(json.dumps(pj))
    (DEMO / f"test/cases_{name}.json").write_text(json.dumps(dict(policy_cases=cases, rollout_case=loop)))
    print(f"exported {pj['source']} (it {pj['iteration']}) to demo/assets/policy_{name}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2", default="", help="export a Phase 9 E2-type checkpoint (.pt) as demo/assets/policy_3d_e2.json")
    ap.add_argument("--run", default="runs/phase4/w10_full/seed0", help="run folder with best.pt")
    ap.add_argument("--name", default="", help="write only demo/assets/policy_<name>.json (load with ?policy=<name>)")
    ap.add_argument("--three-d", action="store_true", help="export the 3D policy (Phase 7) and 3D presets")
    a = ap.parse_args()
    if a.e2:
        export_e2(ROOT / a.e2)
        sys.exit()
    if a.three_d:
        export_3d(ROOT / (a.run if a.run != ap.get_default("run") else "runs/phase7/B_scratch/seed0"))
        sys.exit()
    cfg = load_config()
    pj, pol = export_policy(ROOT / a.run, cfg)
    for sub in ("assets", "test"):
        (DEMO / sub).mkdir(parents=True, exist_ok=True)
    if a.name:                                       # an extra policy for comparison; the default stays as it is
        (DEMO / f"assets/policy_{a.name}.json").write_text(json.dumps(pj))
        print(f"exported {pj['source']} (it {pj['iteration']}) to demo/assets/policy_{a.name}.json")
        sys.exit()
    (DEMO / "assets/policy.json").write_text(json.dumps(pj))
    (DEMO / "assets/presets.json").write_text(json.dumps(export_presets(cfg)))
    (DEMO / "test/cases.json").write_text(json.dumps(export_cases(pol, cfg)))
    print(f"exported {pj['source']} (it {pj['iteration']}, val coverage {pj['val_coverage']}) to demo/assets/")
