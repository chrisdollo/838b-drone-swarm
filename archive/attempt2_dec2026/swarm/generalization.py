"""Phase 4: does the N = 6 policy generalize to bigger swarms and to shapes it never saw?

    uv run python -m swarm.generalization                                  # policies from runs/phase2 (trained at N = 6)
    uv run python -m swarm.generalization --runs phase2_n12                # policies trained at N = 12

The Phase 2 policies (trained only at N = 6) fly, without retraining, on three shape sets at
every N in generalization.ns:
  training families   the Phase 2 validation generator (seed 1000), 50 scenes per N
  font glyphs         the Phase 2 test generator (seed 2000), every glyph that fits, 5 start layouts each
  unseen families     star, heart, spiral, open polyline (seed 4000), 25 scenes per family per N
Because the generators are reused with their seeds, the N = 6 rows are the exact Phase 2 scenes.
Sets are cached in data/phase4_{families,glyphs,unseen}.pt. Results: runs/phase4/results_<runs>.json.
"""

import json
import time
from types import SimpleNamespace

import numpy as np
import torch

from swarm.config import ROOT, load_config
from swarm.dataset import DATA, build_test, build_val, sample_shape_goals, sample_starts
from swarm.metrics import batch_metrics, summarize

from swarm.policy import Policy, controller, make_policy
from swarm.sim import initial_state, rollout


def build_unseen(cfg) -> dict[int, dict]:
    """unseen_per_family scenes of each unseen family at each N; a family that can't be drawn at N is skipped."""
    g = cfg.generalization
    rng = np.random.default_rng(g.unseen_seed)
    out = {}
    for n in g.ns:
        goals, starts, fams = [], [], []
        for fam in g.unseen_families:
            for _ in range(g.unseen_per_family):
                try:
                    goals.append(sample_shape_goals(fam, n, rng, cfg.data, cfg.loss.d_min))
                except RuntimeError:            # e.g. a star has 10 corners, so not at N = 6
                    break
                starts.append(sample_starts(n, rng, cfg.data.start_box, cfg.loss.d_min))
                fams.append(fam)
        out[n] = dict(start=torch.tensor(np.stack(starts), dtype=torch.float32),
                      goals=torch.tensor(np.stack(goals), dtype=torch.float32), family=fams, n=n)
    return out


def load_sets(cfg) -> dict[str, dict]:
    ns = list(cfg.generalization.ns)
    big = load_config(**{"data.val_ns": ns, "data.test_ns": ns})
    builders = {"families": lambda: build_val(big), "glyphs": lambda: build_test(big), "unseen": lambda: build_unseen(cfg)}
    sets = {}
    for name, build in builders.items():
        path = DATA / f"phase4_{name}.pt"
        if path.exists():
            sets[name] = torch.load(path)
        else:
            DATA.mkdir(exist_ok=True)
            sets[name] = build()
            torch.save(sets[name], path)
    return sets


def load_policy(seed: int, cfg, runs: str = "phase2") -> Policy:
    """Best checkpoint of runs/<runs>/seed<k>. The policy carries its own observation config as `.pcfg`
    (saved in the checkpoint; older checkpoints use the current config)."""
    ck = torch.load(ROOT / "runs" / runs / f"seed{seed}" / "best.pt", map_location="cpu")
    pcfg = SimpleNamespace(**ck["policy"]) if "policy" in ck else cfg.policy
    p = make_policy(pcfg, cfg.sim.a_max)
    p.load_state_dict(ck["state_dict"]); p.eval()
    p.pcfg = pcfg
    return p


def per_scene(pol, sc, cfg) -> dict:
    """Per-scene metrics for one set at one N (no gradients)."""
    with torch.no_grad():
        tr = rollout(initial_state(sc["start"]), controller(pol, sc["goals"], getattr(pol, "pcfg", cfg.policy)), cfg.sim)
    return batch_metrics(tr.pos, sc["goals"], cfg.sim.dt, cfg.metrics, cfg.loss.d_min)


def main(runs: str = "phase2"):
    """Evaluate every seed in runs/<runs>/ on every set and N."""
    cfg = load_config()
    sets = load_sets(cfg)
    seeds = sorted(int(p.name[4:]) for p in (ROOT / "runs" / runs).glob("seed*") if (p / "best.pt").exists())
    res, t0 = {}, time.time()
    for s in seeds:
        pol = load_policy(s, cfg, runs)
        for name, by_n in sets.items():
            for n, sc in by_n.items():
                m = per_scene(pol, sc, cfg)
                res.setdefault(name, {}).setdefault(str(n), {})[f"seed{s}"] = dict(
                    summary=summarize(m), by_label={lab: float(np.mean([float(c) for c, l in zip(m["coverage"], sc["family"]) if l == lab]))
                                                    for lab in dict.fromkeys(sc["family"])})
        print(f"seed {s} done ({time.time() - t0:.0f}s)", flush=True)
    for name in sets:
        print(f"\n{name}: coverage % (mean ± std over {len(seeds)} seeds), scenes per N:",
              {n: len(sc["family"]) for n, sc in sets[name].items()})
        for n in sets[name]:
            c = [res[name][str(n)][f"seed{s}"]["summary"]["coverage"] * 100 for s in seeds]
            e = [res[name][str(n)][f"seed{s}"]["summary"]["final_error"] for s in seeds]
            k = [res[name][str(n)][f"seed{s}"]["summary"]["collisions"] for s in seeds]
            f = [res[name][str(n)][f"seed{s}"]["summary"]["formed"] * 100 for s in seeds]
            print(f"  N={n:2d}  coverage {np.mean(c):5.1f} ± {np.std(c):4.1f}   final error {np.mean(e):.3f} m   "
                  f"collisions {np.mean(k):6.1f}   formed {np.mean(f):5.1f}%")
    out = ROOT / "runs" / "phase4"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"results_{runs}.json").write_text(json.dumps(res))
    return res, sets


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="phase2", help="folder under runs/ holding seed*/best.pt")
    main(ap.parse_args().runs)
