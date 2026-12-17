"""Phase 8: the demo policies under lag, drag and gravity (swarm/realsim.py), on their test sets.

    uv run python scripts/eval_realistic.py

Policies: 2D Phase 4 w10 full (runs/phase4/w10_full) on the 2D test set, 3D Phase 7 B (runs/phase7/B_scratch) on the
3D test set. Each effect alone, then all together. Writes docs/figures/phase8/realistic.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swarm import dataset, dataset3d                                     # noqa: E402
from swarm.config import ROOT, load_config                               # noqa: E402
from swarm.metrics import batch_metrics, summarize                       # noqa: E402
from swarm.policy import controller, load_policy                         # noqa: E402
from swarm.realsim import Effects, fly                                   # noqa: E402
from swarm.sim import initial_state, rollout                             # noqa: E402

TH2 = 0.46       # Crazyflie linear drag, 1/s
SETTINGS = {
    "ideal (1/60 s step)": Effects(),
    "lag (paper)": Effects(lag=True),
    "drag linear": Effects(theta2=TH2),
    "drag + quad 0.05": Effects(theta2=TH2, theta1=0.05),
    "drag + quad 0.10": Effects(theta2=TH2, theta1=0.10),
    "gravity, thrust 1.49 g": Effects(gravity=True),
    "all (quad 0)": Effects(lag=True, theta2=TH2, gravity=True),
    "all (quad 0.05)": Effects(lag=True, theta2=TH2, theta1=0.05, gravity=True),
    "all (quad 0.10)": Effects(lag=True, theta2=TH2, theta1=0.10, gravity=True),
}


def metrics(pos, goals, cfg):
    r = summarize(batch_metrics(pos, goals, cfg.sim.dt, cfg.metrics, cfg.loss.d_min))
    p = pos[:, 1:]
    iu = torch.triu_indices(p.shape[2], p.shape[2], 1)
    closest = (p[:, :, :, None] - p[:, :, None]).norm(dim=-1)[..., iu[0], iu[1]].amin((1, 2)).numpy()
    r.update(contact=float((closest < 0.10).mean()), closest_median=float(np.median(closest)))
    return r


def main():
    res = {}
    for label, run, dim in [("2D w10 full", "runs/phase4/w10_full/seed0", 2), ("3D B", "runs/phase7/B_scratch/seed0", 3)]:
        cfg = load_config(**({"sim.dim": 3, "policy.dim": 3} if dim == 3 else {}))
        test = (dataset3d if dim == 3 else dataset).load_or_build("test", cfg)[16]
        pol = load_policy(ROOT / run, cfg)
        start, goals = test["start"], test["goals"]
        rows = {}
        with torch.no_grad():
            tr = rollout(initial_state(start), controller(pol, goals, pol.pcfg), cfg.sim)
        rows["training simulator"] = metrics(tr.pos, goals, cfg)
        for name, fx in SETTINGS.items():
            out = fly(pol, start, goals, fx, cfg.sim.a_max, cfg.sim.dt, cfg.sim.steps)
            rows[name] = metrics(out["pos"], goals, cfg) | dict(z_max=out["z_max"])
            print(f"  {label}: {name}", flush=True)
        res[label] = rows
        print(f"\n{label} on its test set ({len(test['family'])} scenes)")
        for name, m in rows.items():
            print(f"  {name:24s} cov {m['coverage']:6.1%}  formed {m['formed']:5.0%}  ttf {m['time_to_form']:5.2f}s  "
                  f"err {m['final_error']:.3f}  coll {m['collisions']:5.1f}  contact {m['contact']:5.1%}  "
                  f"closest {m['closest_median']:.3f}" + (f"  |z|max {m['z_max']:.3f}" if dim == 2 and "z_max" in m else ""))
    out = ROOT / "docs" / "figures" / "phase8"
    out.mkdir(parents=True, exist_ok=True)
    (out / "realistic.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
