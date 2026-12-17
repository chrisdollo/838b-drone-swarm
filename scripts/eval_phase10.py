"""Phase 10: policies on the knock-out test set (185 scenes x m = 0, 1, 2, 4 knocked out).

    PYTHONPATH=. uv run python scripts/eval_phase10.py [--runs C_finetune ...]

Methods: B (Phase 7 B_scratch, no flags) and best.pt / final.pt of each runs/phase10/<run>/seed0.
Writes docs/figures/phase10/results.json and results.txt (results_<s>s.* with --seconds other than 10).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_phase10_baseline import summarize                      # noqa: E402
from swarm.config import ROOT, load_config                        # noqa: E402
from swarm.phase9 import metrics9                                 # noqa: E402
from swarm.phase10 import load_or_build_knockout_test, rollout10  # noqa: E402
from swarm.policy import Policy, load_policy                      # noqa: E402
from swarm.train10 import obs_dim                                 # noqa: E402


def load10(path, cfg):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ck["meta"]
    pol = Policy(tuple(m["hidden"]), m["a_max"], obs_dim(m["k_neighbors"], m["k_goals"], int(m["flags"])), 3)
    pol.load_state_dict(ck["state_dict"]); pol.eval()
    return pol, (m["k_neighbors"], m["k_goals"], m["flags"]), ck["it"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["C_finetune"])
    ap.add_argument("--seconds", type=float, default=10.0, help="flight length (10 s = the training horizon)")
    a = ap.parse_args()
    cfg = load_config(**{"sim.dim": 3, "policy.dim": 3})
    sets = load_or_build_knockout_test(cfg)
    steps = int(round(a.seconds / cfg.sim.dt))
    sfx = "" if steps == cfg.sim.steps else f"_{a.seconds:g}s"
    b = load_policy(ROOT / "runs" / "phase7" / "B_scratch" / "seed0", cfg)
    methods = {"B (no retraining)": (b, (15, 16, False))}
    for r in a.runs:
        for ck in ["best", "final"]:
            pol, obs, it = load10(ROOT / "runs" / "phase10" / r / "seed0" / f"{ck}.pt", cfg)
            methods[f"{r} {ck} (it {it})"] = (pol, obs)
    res = {}
    for name, (pol, (k, kg, flags)) in methods.items():
        res[name] = {}
        for m, sc in sets.items():
            with torch.no_grad():
                fl = rollout10(pol, sc, cfg.sim, k, kg, flags, steps=steps)
            met = metrics9(fl, sc, cfg.sim.dt, cfg.metrics, cfg.loss.d_min)
            t_drop = sc["t_drop"].numpy() * cfg.sim.dt
            r = {"all": summarize(met, cfg.metrics)}
            if m:
                r["late (4.5-6 s)"] = summarize(met, cfg.metrics, np.where(t_drop >= 4.5)[0])
            res[name][m] = r
        print("done:", name, flush=True)

    lines = [f"Phase 10: knock-out test set (185 scenes, N = 16, m drones knocked out at 1-6 s, shape redrawn, {a.seconds:g} s flights)", ""]
    head = f"{'method':34s} {'m':>2} {'coverage':>9} {'formed':>7} {'ttf(s)':>7} {'contact':>8} {'closest':>8} {'recovery':>9} {'late formed':>12}"
    lines += [head, "-" * len(head)]
    for name, r in res.items():
        for m, x in r.items():
            s = x["all"]
            late = f"{x['late (4.5-6 s)']['formed']:.0%}" if m else "-"
            rec = f"{s['recovery']:.2f}" if m else "-"
            lines.append(f"{name:34s} {m:>2} {s['coverage']:>9.1%} {s['formed']:>7.0%} {s['time_to_form']:>7.2f} "
                         f"{s['contact']:>8.1%} {s['closest_median']:>8.3f} {rec:>9} {late:>12}")
        lines.append("")
    print("\n".join(lines))
    d = ROOT / "docs" / "figures" / "phase10"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"results{sfx}.json").write_text(json.dumps({n: {str(m): x for m, x in r.items()} for n, r in res.items()}, indent=1))
    (d / f"results{sfx}.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
