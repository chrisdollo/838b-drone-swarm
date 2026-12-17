"""Phase 7: the three 3D policies on the 3D validation and test sets (N = 16, 10 s).

    uv run python scripts/eval_phase7.py

Test set (swarm.dataset3d.build_test, 190 scenes): held-out characters x 5 (tilted), held-out 2D shapes x 25 (tilted),
TEST_3D families (cone, pyramid, prism) x 25. Methods: best.pt of runs/phase7/{A_base, A_finetune, B_scratch} and
Hungarian (start) + PD with the Phase 3 gains (centralized reference, tuned in 2D).
Writes docs/figures/phase7/results.json and prints tables per set, per kind and per test family.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swarm.baselines import evaluate_controller, hungarian_pd   # noqa: E402
from swarm.config import ROOT, load_config                      # noqa: E402
from swarm.dataset3d import load_or_build                       # noqa: E402
from swarm.policy import controller, load_policy                # noqa: E402


def pick(sc, idx):
    return dict(start=sc["start"][idx], goals=sc["goals"][idx], family=[sc["family"][i] for i in idx])


def main():
    cfg = load_config(**{"sim.dim": 3, "policy.dim": 3})
    val = load_or_build("val", cfg)[16]
    test = load_or_build("test", cfg)[16]
    sets = {"val": pick(val, list(range(len(val["family"])))),
            "test": pick(test, list(range(len(test["family"]))))}
    kinds = {"char": "held-out chars", "shape": "held-out 2D shapes", "3d": "held-out 3D shapes"}
    for k, label in kinds.items():
        sets[label] = pick(test, [i for i, x in enumerate(test["kind"]) if x == k])
    fams = sorted({f for f, k in zip(test["family"], test["kind"]) if k != "char"})
    for f in fams:
        sets[f"fam:{f}"] = pick(test, [i for i, x in enumerate(test["family"]) if x == f])

    p3 = json.loads((ROOT / "docs" / "figures" / "phase3" / "results.json").read_text())
    kp, kd = p3["hungarian_start_pd"]["params"]["kp"], p3["hungarian_start_pd"]["params"]["kd"]
    methods = {}
    for name in ["A_base", "A_finetune", "B_scratch"]:
        pol = load_policy(ROOT / "runs" / "phase7" / name / "seed0", cfg)
        methods[name] = lambda g, pol=pol: controller(pol, g, pol.pcfg)
    methods["Hungarian + PD"] = lambda g: hungarian_pd(g, kp, kd, "start")

    res = {}
    for name, make in methods.items():
        res[name] = evaluate_controller(make, sets, cfg)
        print(f"done: {name}", flush=True)

    for s in ["val", "test", *kinds.values()]:
        print(f"\n{s} ({len(sets[s]['family'])} scenes)")
        for name, r in res.items():
            m = r[s]
            print(f"  {name:15s} cov {m['coverage']:6.1%}  formed {m['formed']:5.0%}  ttf {m['time_to_form']:5.2f}s  "
                  f"coll {m['collisions']:6.1f}  contact {m['contact']:5.1%}  closest {m['closest_median']:.3f}  "
                  f"effort {m['effort']:.2f}")
    print("\nper test family: coverage / contact")
    print(f"  {'':14s}" + "".join(f"{n[:14]:>16s}" for n in res))
    for f in fams:
        print(f"  {f:14s}" + "".join(f"{r[f'fam:{f}']['coverage']:8.1%} /{r[f'fam:{f}']['contact']:5.0%}"
                                     for r in res.values()))

    out = ROOT / "docs" / "figures" / "phase7"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
