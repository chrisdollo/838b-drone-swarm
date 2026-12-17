"""Phase 9: depth policies on the test sets (docs/phase9.md).

    PYTHONPATH=. python scripts/eval_phase9.py [--seconds 10 15]

Test scenes: the Phase 10 knock-out test set (185 held-out test items: held-out characters, held-out 2D shapes and
TEST_3D families; m = 0, 1, 2, 4 drones knocked out at 1-6 s, shape redrawn). Two versions of it:
    no obstacles    the set as it is (m = 0 is the plain obstacle-free test set)
    obstacles       the same scenes (same starts, goals, knock-outs) plus obstacles drawn as in training
                    (data_version 2: fixed kind, 20% of scenes empty), from a fixed seed; saved to
                    data/obstacle_test3d_n16_5x25.pt
Methods: B (Phase 7 B_scratch; run through rollout9e as E1 at iteration 0, which is an exact copy of B), E1 best.pt
(it 11000), E2 final.pt, E2b final.pt, E3b final.pt (their best.pt hold iteration 0: see docs/phase9.md).
Writes docs/figures/phase9/test_results{,_15s}.{json,txt}.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from swarm import dataset9                                     # noqa: E402
from swarm.config import ROOT, load_config                     # noqa: E402
from swarm.obstacles import pad_obstacles, sample_obstacles    # noqa: E402
from swarm.phase9 import metrics9, summarize9                  # noqa: E402
from swarm.phase9e import rollout9e                            # noqa: E402
from swarm.phase10 import load_or_build_knockout_test          # noqa: E402
from swarm.train9e import DEFAULTS, make_policy                # noqa: E402

CKPTS = {"E1": "best", "E2": "final", "E2b": "final", "E3b": "final"}
OBST_SEED = 9_009


def with_obstacles(sets: dict, p9) -> dict:
    """Same scenes, plus obstacles clear of the starts and of both goal sets. One obstacle layout per test item,
    shared by every m (drawn clear of the goals of all m), so the m sets still differ only in the knock-out."""
    rng = np.random.default_rng(OBST_SEED)
    ms = sorted(sets)
    B = sets[ms[0]]["start"].shape[0]
    obst = []
    for i in range(B):
        start = sets[ms[0]]["start"][i].numpy()
        goals = [sets[ms[0]]["goals"][i].numpy()]
        for m in ms:
            v = sets[m]["goal_valid_after"][i].numpy()
            goals.append(sets[m]["goals_after"][i].numpy()[v])
        obst.append(sample_obstacles(start, goals, rng, p9))
    o, mask = pad_obstacles(obst, p9.n_obstacles_max)
    return {m: {**sc, "obst": o.clone(), "obst_mask": mask.clone()} for m, sc in sets.items()}


def load_or_build_obstacle_test(cfg, sets):
    path = dataset9.DATA / f"obstacle_test3d_n16_{cfg.data.test_per_char}x{cfg.data.test_per_shape}.pt"
    if path.exists():
        return torch.load(path, weights_only=False)
    o = with_obstacles(sets, cfg.phase9)
    torch.save(o, path)
    return o


def load_methods(cfg):
    methods = {"B (no camera)": make_policy("E1", cfg)}
    for run, ck in CKPTS.items():
        pol = make_policy(run, cfg)
        d = torch.load(ROOT / "runs" / "phase9" / run / "seed0" / f"{ck}.pt", map_location="cpu", weights_only=False)
        pol.load_state_dict(d["state_dict"])
        methods[f"{run} {ck} (it {d['it']})"] = pol
    return methods


def run_set(pol, sc, cfg, steps, device, compiled, chunk=100):
    rows = []
    B = sc["start"].shape[0]
    with torch.no_grad():
        for i in range(0, B, chunk):
            s = dataset9.to_device({k: (v[i:i + chunk] if torch.is_tensor(v) else v) for k, v in sc.items()}, device)
            fl = rollout9e(pol, s, cfg.sim, cfg.phase9, noise=False, steps=steps, compiled=compiled)
            rows.append(metrics9(fl, s, cfg.sim.dt, cfg.metrics, cfg.loss.d_min))
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def summ(met, sc, cfg, late=False):
    s = summarize9(met, cfg.metrics)
    if late:
        idx = np.where(sc["t_drop"].numpy() * cfg.sim.dt >= 4.5)[0]
        s["late_formed"] = summarize9({k: v[idx] for k, v in met.items()}, cfg.metrics)["formed"]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, nargs="+", default=[10.0, 15.0])
    a = ap.parse_args()
    cfg = load_config(**DEFAULTS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    compiled = device.type == "cuda"
    free = load_or_build_knockout_test(cfg)
    obst = load_or_build_obstacle_test(cfg, free)
    o = obst[0]["obst_mask"]
    print(f"obstacle test: {o.shape[0]} scenes, {o.sum(1).float().mean():.1f} obstacles per scene, "
          f"{(o.sum(1) == 0).float().mean():.0%} empty, "
          f"{(obst[0]['obst'][..., 4][o] > 0.5).float().mean():.0%} pillars", flush=True)
    methods = {k: v.to(device).eval() for k, v in load_methods(cfg).items()}
    out = ROOT / "docs" / "figures" / "phase9"
    out.mkdir(parents=True, exist_ok=True)
    for sec in a.seconds:
        steps = int(round(sec / cfg.sim.dt))
        res = {}
        for name, pol in methods.items():
            t = time.time()
            res[name] = {}
            for env, sets in (("obstacles", obst), ("no obstacles", free)):
                res[name][env] = {m: summ(run_set(pol, sc, cfg, steps, device, compiled), sc, cfg, late=m > 0)
                                  for m, sc in sets.items()}
            print(f"{sec:g} s  done: {name} ({time.time() - t:.0f}s)", flush=True)
        lines = [f"Phase 9: test sets (185 held-out test items, N = 16, m drones knocked out at 1-6 s with the shape "
                 f"redrawn, {sec:g} s flights). Obstacles: the same scenes plus obstacles as in training (v2).", ""]
        head = (f"{'method':24s} {'env':12s} {'m':>2} {'coverage':>9} {'formed':>7} {'contact':>8} {'obst cont':>10} "
                f"{'success':>8} {'closest obst':>13} {'recovery':>9} {'late formed':>12}")
        lines += [head, "-" * len(head)]
        for name, r in res.items():
            for env, rm in r.items():
                for m, s in rm.items():
                    oc = f"{s['obstacle_contact']:.1%}" if env == "obstacles" else "-"
                    co = f"{s['closest_obstacle_median']:.3f}" if env == "obstacles" else "-"
                    rec = f"{s['recovery']:.2f}s" if m else "-"
                    late = f"{s['late_formed']:.0%}" if m else "-"
                    lines.append(f"{name:24s} {env:12s} {m:>2} {s['coverage']:>9.1%} {s['formed']:>7.0%} "
                                 f"{s['contact']:>8.1%} {oc:>10} {s['success']:>8.0%} {co:>13} {rec:>9} {late:>12}")
                lines.append("")
        print("\n".join(lines), flush=True)
        sfx = "" if steps == cfg.sim.steps else f"_{sec:g}s"
        (out / f"test_results{sfx}.json").write_text(json.dumps(
            {n: {e: {str(m): s for m, s in rm.items()} for e, rm in r.items()} for n, r in res.items()}, indent=1))
        (out / f"test_results{sfx}.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
