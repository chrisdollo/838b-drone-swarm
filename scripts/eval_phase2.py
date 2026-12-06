"""Compare the Phase 2 policy with the earlier policies on the fixed validation (200) and test (115) sets, 10 s.

    uv run python scripts/eval_phase2.py

Policies: the Phase 2 policy (runs/phase2/seed0/best.pt) and the five earlier policies it replaced, archived in
archive/attempt3_dec2026/runs/. Every policy flies 10 s (200 steps), whatever length it was trained on. Writes
docs/figures/phase2/comparison.json and prints one table per set.

Metrics (swarm/metrics.py, at the end of the 10 s flight unless noted)
  coverage       goals whose one-to-one matched drone is within 0.1 m
  formed         scenes that reach >= 95% coverage and hold it to the end
  collisions     pair-steps closer than 0.15 m, summed over the flight, mean per scene
  contact        share of scenes in which some pair is ever closer than 0.10 m (Crazyflie ~0.09-0.10 m across)
  closest        median over scenes of the smallest pair distance during the flight
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swarm.config import ROOT, load_config            # noqa: E402
from swarm.dataset import load_or_build               # noqa: E402
from swarm.metrics import batch_metrics, summarize    # noqa: E402
from swarm.policy import controller, load_policy      # noqa: E402
from swarm.sim import initial_state, rollout          # noqa: E402

CONTACT = 0.10
OLD = "archive/attempt3_dec2026/runs"
POLICIES = [  # (label, run folder[, checkpoint, default best.pt])
    ("Phase 2 policy", "runs/phase2/seed0"),
    ("full view, weight 10 (10 s)", f"{OLD}/10s/full/seed0"),
    ("run 2: full view (5 s)", f"{OLD}/run2_fullview_5s/seed0"),
    ("run 1: 8 nearest (5 s)", f"{OLD}/run1_8nearest_5s/seed0"),
    ("barrier (10 s)", f"{OLD}/10s/full_barrier/seed0"),
    ("sensing radius 1 m (10 s)", f"{OLD}/10s/radius1m/seed0"),
]


def evaluate(pol, scenes, cfg) -> dict:
    goals = scenes["goals"]
    with torch.no_grad():
        tr = rollout(initial_state(scenes["start"]), controller(pol, goals, pol.pcfg), cfg.sim)
    m = batch_metrics(tr.pos, goals, cfg.sim.dt, cfg.metrics, cfg.loss.d_min)
    p = tr.pos[:, 1:]
    iu = torch.triu_indices(p.shape[2], p.shape[2], 1)
    d = (p[:, :, :, None] - p[:, :, None]).norm(dim=-1)[..., iu[0], iu[1]]     # [B, T, pairs]
    closest = d.amin((1, 2)).numpy()
    s = summarize(m)
    s.update(contact=float((closest < CONTACT).mean()), closest_median=float(np.median(closest)))
    return s


def subset(scenes, keep):
    idx = [i for i, f in enumerate(scenes["family"]) if keep(f)]
    return dict(start=scenes["start"][idx], goals=scenes["goals"][idx], family=[scenes["family"][i] for i in idx])


if __name__ == "__main__":
    cfg = load_config(**{"sim.steps": 200})
    val = load_or_build("val", cfg)[16]
    test = load_or_build("test", cfg)[16]
    sets = {"validation (200)": val, "test, all (115)": test,
            "test, held-out characters (40)": subset(test, lambda f: len(f) == 1),
            "test, held-out shapes (75)": subset(test, lambda f: len(f) > 1)}
    results = {}
    for label, run, *ck in POLICIES:
        ck = ck[0] if ck else "best.pt"
        if not (ROOT / run / ck).exists():
            print(f"skip {label}: no {ck}"); continue
        pol = load_policy(ROOT / run, cfg, ck)
        it = torch.load(ROOT / run / ck, map_location="cpu", weights_only=False).get("it")
        results[label] = dict(run=run, checkpoint=ck, iteration=it, **{k: evaluate(pol, s, cfg) for k, s in sets.items()})
    out = ROOT / "docs/figures/phase2/comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    for k in sets:
        print(f"\n{k}, flown 10 s")
        print(f"  {'policy':27s} {'it':>6s} {'coverage':>9s} {'formed':>7s} {'err (m)':>8s} {'pairs<.15':>9s} "
              f"{'contact':>8s} {'closest':>8s}")
        for label, r in results.items():
            s = r[k]
            print(f"  {label:27s} {r['iteration']:>6} {s['coverage']:9.1%} {s['formed']:7.0%} {s['final_error']:8.3f} "
                  f"{s['collisions']:9.1f} {s['contact']:8.0%} {s['closest_median']:7.3f}m")
    print(f"\nwrote {out.relative_to(ROOT)}")
