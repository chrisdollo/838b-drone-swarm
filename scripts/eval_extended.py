"""Every method on the extended test set (580 scenes, N = 16, 10 s; decided 2026-12-12).

    uv run python scripts/eval_extended.py

Set (swarm.dataset.build_extended, seed 4000, all random placements and start layouts):
  train_shape  the 9 training shape families x 20          (fresh draws of seen content)
  train_char   the 25 training characters x 4
  test_shape   heart, star, hexagon x 20                   (held out from training)
  test_char    the 8 held-out characters x 5, random size, rotation and offset
  new_shape    10 families no method was trained or tuned on x 20 (shapes.NEW_FAMILIES)
Methods: Phase 2 policy, the Phase 4 fine-tuned policies (best.pt of runs/phase4/w{10,30,100} and of the full-length
w10 rerun runs/phase4/w10_full),
Hungarian (start) + PD and tuned Boids with the Phase 3 settings (docs/figures/phase3/results.json).
Writes docs/figures/phase4/extended.json and prints tables per group and per new family.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swarm.baselines import boids, evaluate_controller, hungarian_pd   # noqa: E402
from swarm.config import ROOT, load_config                              # noqa: E402
from swarm.dataset import EXTENDED_GROUPS, load_or_build                # noqa: E402
from swarm.policy import controller, load_policy                        # noqa: E402
from swarm.shapes import NEW_FAMILIES                                   # noqa: E402


def pick(sc, idx):
    return dict(start=sc["start"][idx], goals=sc["goals"][idx], family=[sc["family"][i] for i in idx])


def main():
    cfg = load_config()
    ext = load_or_build("extended", cfg)[16]
    sets = {"all": pick(ext, list(range(len(ext["family"]))))}
    for g in EXTENDED_GROUPS:
        sets[g] = pick(ext, [i for i, x in enumerate(ext["group"]) if x == g])
    for f in NEW_FAMILIES:
        sets[f"new:{f}"] = pick(ext, [i for i, x in enumerate(ext["family"]) if x == f])

    p3 = json.loads((ROOT / "docs" / "figures" / "phase3" / "results.json").read_text())
    kp, kd = p3["hungarian_start_pd"]["params"]["kp"], p3["hungarian_start_pd"]["params"]["kd"]
    bprm = p3["boids_tuned"]["params"]
    methods = {}
    for name, d in [("Phase 2 policy", "runs/phase2/seed0"), ("Phase 4 w10", "runs/phase4/w10/seed0"),
                    ("Phase 4 w30", "runs/phase4/w30/seed0"), ("Phase 4 w100", "runs/phase4/w100/seed0"),
                    ("Phase 4 w10 full", "runs/phase4/w10_full/seed0")]:
        pol = load_policy(ROOT / d, cfg)
        methods[name] = lambda g, pol=pol: controller(pol, g, pol.pcfg)
    methods["Hungarian + PD"] = lambda g: hungarian_pd(g, kp, kd, "start")
    methods["Boids, tuned"] = lambda g: boids(g, cfg.policy, bprm)

    res = {}
    for name, make in methods.items():
        res[name] = evaluate_controller(make, sets, cfg)
        print(f"done: {name}", flush=True)

    for s in ["all", *EXTENDED_GROUPS]:
        print(f"\n{s} ({len(sets[s]['family'])} scenes)")
        for name, r in res.items():
            m = r[s]
            print(f"  {name:16s} cov {m['coverage']:6.1%}  formed {m['formed']:5.0%}  ttf {m['time_to_form']:5.2f}s  "
                  f"coll {m['collisions']:6.1f}  contact {m['contact']:5.1%}  closest {m['closest_median']:.3f}  "
                  f"effort {m['effort']:.2f}")
    print("\nnew families: coverage / contact")
    print(f"  {'':14s}" + "".join(f"{n[:14]:>16s}" for n in res))
    for f in NEW_FAMILIES:
        print(f"  {f:14s}" + "".join(f"{r[f'new:{f}']['coverage']:8.1%} /{r[f'new:{f}']['contact']:5.0%}" for r in res.values()))

    out = ROOT / "docs" / "figures" / "phase4"
    out.mkdir(parents=True, exist_ok=True)
    (out / "extended.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
