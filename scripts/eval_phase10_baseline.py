"""Phase 10 step 1: the Phase 7 B_scratch policy, unchanged, with 0, 1, 2, 4 drones knocked out mid-flight.

    PYTHONPATH=. uv run python scripts/eval_phase10_baseline.py

Knock-out test set: swarm.phase10.build_knockout_test (190 scenes: the Phase 7 test items, new placements; one knock-out
time U(1, 6) s per scene; the shape redrawn for the survivors). Knocked-out drones freeze and vanish: the policy, which
has no present flags, sees their slots (and the unused goal slots) as zeros. 10 s flights, a_max 2 (Phase 7).
Writes docs/figures/phase10/baseline.json.
"""

import json

import numpy as np
import torch

from swarm.config import ROOT, load_config
from swarm.phase9 import metrics9
from swarm.phase10 import load_or_build_knockout_test, rollout10
from swarm.policy import load_policy

KEYS = ["coverage", "formed", "time_to_form", "contact", "closest_median", "collisions", "recovery"]


def summarize(m: dict, mcfg, idx=None) -> dict:
    idx = np.arange(len(m["coverage"])) if idx is None else idx
    tf, rec = m["time_to_form"][idx], m["recovery"][idx]
    return dict(scenes=len(idx), coverage=float(m["coverage"][idx].mean()), formed=float(np.isfinite(tf).mean()),
                time_to_form=float(np.nanmedian(tf)) if np.isfinite(tf).any() else float("nan"),
                contact=float((m["closest"][idx] < mcfg.contact_radius).mean()),
                closest_median=float(np.median(m["closest"][idx])), collisions=float(m["collisions"][idx].mean()),
                recovery=float(np.nanmedian(rec)) if np.isfinite(rec).any() else float("nan"),
                recovered=float(np.isfinite(rec).mean()))


def main():
    cfg = load_config(**{"sim.dim": 3, "policy.dim": 3})
    pol = load_policy(ROOT / "runs" / "phase7" / "B_scratch" / "seed0", cfg)
    sets = load_or_build_knockout_test(cfg)
    out = {}
    for m, sc in sets.items():
        with torch.no_grad():
            fl = rollout10(pol, sc, cfg.sim, pol.pcfg.k_neighbors, pol.pcfg.k_goals, False, pol.pcfg.taken_radius)
        met = metrics9(fl, sc, cfg.sim.dt, cfg.metrics, cfg.loss.d_min)
        t_drop = sc["t_drop"].numpy() * cfg.sim.dt
        res = {"all": summarize(met, cfg.metrics)}
        for k in ["char", "shape", "3d"]:
            res[k] = summarize(met, cfg.metrics, np.array([i for i, x in enumerate(sc["kind"]) if x == k]))
        if m:
            for lo, hi in [(1, 3), (3, 4.5), (4.5, 6.01)]:
                res[f"drop {lo}-{min(hi, 6):g}s"] = summarize(met, cfg.metrics, np.where((t_drop >= lo) & (t_drop < hi))[0])
        out[m] = res
        r = res["all"]
        print(f"m={m}: cov {r['coverage']:6.1%}  formed {r['formed']:5.0%}  ttf {r['time_to_form']:.2f}s  "
              f"contact {r['contact']:5.1%}  closest {r['closest_median']:.3f}  coll {r['collisions']:.1f}  "
              f"recovered {r['recovered']:5.0%} in {r['recovery']:.2f}s", flush=True)
    for m in [x for x in out if x]:
        print(f"\nm={m} by knock-out time")
        for k, r in out[m].items():
            if k.startswith("drop"):
                print(f"  {k:12s} ({r['scenes']:3d})  cov {r['coverage']:6.1%}  formed {r['formed']:5.0%}  "
                      f"contact {r['contact']:5.1%}  recovered {r['recovered']:5.0%} in {r['recovery']:.2f}s")
    d = ROOT / "docs" / "figures" / "phase10"
    d.mkdir(parents=True, exist_ok=True)
    (d / "baseline.json").write_text(json.dumps({str(k): v for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
