"""Export a trained policy and the preset shapes for the browser demo (demo/).

    uv run python scripts/export_demo.py                                  # run 2 (full view), the default
    uv run python scripts/export_demo.py --run archive/attempt3_dec2026/runs/run2_fullview_5s   # any other run folder's best.pt

Writes
  demo/assets/policy.json    MLP weights + observation settings + simulator constants
  demo/assets/presets.json   preset shapes (unit strokes) and Hershey characters, with train / held-out labels
  demo/test/cases.json       reference observations, actions and goal points from Python, for demo/test/check.mjs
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
        sense_radius=pc.get("sense_radius", 0.0), n_train=cfg.data.n_min,
    ), pol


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
    return dict(policy_cases=cases, goal_cases=goal_cases)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/phase2/seed0", help="run folder with best.pt")
    a = ap.parse_args()
    cfg = load_config()
    pj, pol = export_policy(ROOT / a.run, cfg)
    for sub in ("assets", "test"):
        (DEMO / sub).mkdir(parents=True, exist_ok=True)
    (DEMO / "assets/policy.json").write_text(json.dumps(pj))
    (DEMO / "assets/presets.json").write_text(json.dumps(export_presets(cfg)))
    (DEMO / "test/cases.json").write_text(json.dumps(export_cases(pol, cfg)))
    print(f"exported {pj['source']} (it {pj['iteration']}, val coverage {pj['val_coverage']}) to demo/assets/")
