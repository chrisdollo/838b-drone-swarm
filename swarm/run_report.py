"""Figures for one trained run: loss history and GIFs, in docs/figures/phase2/<name>/.

    uv run python -m swarm.run_report --runs phase2 --name policy --seed 0

Writes:
  loss_history.png   every loss term (times its weight, 200-iteration average) and the validation curve
  gifs               validation: 2 training shapes + 2 training characters; test: the 3 best and 2 worst
                     held-out items (characters and shapes, first scene of each, ranked by coverage then
                     final error)
  summary.json       validation and test metrics of the best checkpoint (test also split into
                     held-out characters and held-out shapes)
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from swarm.config import ROOT, load_config
from swarm.dataset import load_or_build
from swarm.metrics import batch_metrics, summarize
from swarm.policy import controller, load_policy
from swarm.sim import initial_state, rollout
from swarm.viz import animate_swarm

VAL_SHAPES = ("circle", "spiral")


def fly(pol, sc, idx, cfg):
    one = dict(start=sc["start"][idx], goals=sc["goals"][idx])
    with torch.no_grad():
        tr = rollout(initial_state(one["start"]), controller(pol, one["goals"], pol.pcfg), cfg.sim)
    return tr, one, batch_metrics(tr.pos, one["goals"], cfg.sim.dt, cfg.metrics, cfg.loss.d_min)


def loss_history(log: dict, cfg, title: str, path):
    tl = log["train"]
    it = np.array([r["it"] for r in tl])
    W = {"shape": 1.0, "collision": cfg.loss.w_collision, "acc": cfg.loss.w_acc, "jerk": cfg.loss.w_jerk, "stop": cfg.loss.w_stop}
    k = min(200, len(tl))
    sm = lambda x: np.convolve(x, np.ones(k) / k, mode="valid")
    fig, ax = plt.subplots(1, 2, figsize=(16, 4.5))
    ax[0].semilogy(it[k - 1:], sm([r["loss"] for r in tl]), "k", lw=2, label="total")
    for name, w in W.items():
        ax[0].semilogy(it[k - 1:], np.maximum(sm([w * r[name] for r in tl]), 1e-7), lw=1.2, label=f"{w:g} x {name}")
    ax[0].set(title=f"{title}: training loss by term ({k}-iteration average)", xlabel="iteration", ylabel="loss")
    ax[0].legend(fontsize=8, ncol=2)
    vl = log["val"]
    vi = [r["it"] for r in vl]
    ax[1].plot(vi, [r["mean"]["coverage"] * 100 for r in vl], "C0", lw=1, label="coverage %")
    ax[1].axhline(95, color="k", ls="--", lw=.8)
    ax[1].set(title=f"{title}: validation", xlabel="iteration", ylabel="goal coverage %", ylim=(0, 102))
    b = ax[1].twinx()
    b.plot(vi, [r["mean"]["final_error"] for r in vl], "C3", lw=.8, label="final error (m)")
    b.set(ylabel="final error (m)", ylim=(0, 0.5))
    ax[1].legend(loc="center right", fontsize=8); b.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def _subset(m: dict, mask) -> dict:
    return {k: (v[mask] if hasattr(v, "__len__") and len(v) == len(mask) else v) for k, v in m.items()}


def main(runs: str, name: str, seed: int = 0):
    cfg = load_config()
    out = ROOT / "docs" / "figures" / "phase2" / name
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.gif"):
        old.unlink()
    run_dir = ROOT / "runs" / runs / f"seed{seed}"
    log = json.loads((run_dir / "log.json").read_text())
    pol = load_policy(run_dir, cfg)
    n = cfg.data.val_ns[0]
    title = f"N = {n}, {pol.pcfg.k_neighbors} drones + {pol.pcfg.k_goals} goals seen"
    loss_history(log, cfg, title, out / "loss_history.png")

    val, test = load_or_build("val", cfg)[n], load_or_build("test", cfg)[n]
    _, _, mv = fly(pol, val, slice(None), cfg)
    _, _, mt = fly(pol, test, slice(None), cfg)
    is_char = np.array([len(f) == 1 for f in test["family"]])
    summary = dict(runs=runs, n=n, k_neighbors=pol.pcfg.k_neighbors, k_goals=pol.pcfg.k_goals,
                   best_it=torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)["it"],
                   val=summarize(mv), test=summarize(mt),
                   test_chars=summarize(_subset(mt, is_char)), test_shapes=summarize(_subset(mt, ~is_char)),
                   test_by_item={f: float(np.mean([c for c, g in zip(mt["coverage"], test["family"]) if g == f]))
                                 for f in dict.fromkeys(test["family"])})

    gifs = []
    val_chars = [f for f in val["family"] if len(f) == 1][:2]
    for lab in list(VAL_SHAPES) + val_chars:
        k = val["family"].index(lab)
        tr, one, m = fly(pol, val, slice(k, k + 1), cfg)
        c = round(float(m["coverage"][0]) * n)
        gifs.append(animate_swarm(tr.pos[0], out / f"val_{lab}", cfg.sim.dt, goals=one["goals"][0],
                                  title=f"{title}: {lab} (trained family), {c}/{n} covered"))
    first = {}
    for i, lab in enumerate(test["family"]):
        first.setdefault(lab, i)
    score = {lab: (float(mt["coverage"][i]), -float(mt["final_error"][i])) for lab, i in first.items()}
    ranked = sorted(score, key=score.get)
    for tag, labs in (("best", ranked[::-1][:3]), ("worst", ranked[:2])):
        for lab in labs:
            i = first[lab]
            tr, one, m = fly(pol, test, slice(i, i + 1), cfg)
            c = round(float(m["coverage"][0]) * n)
            gifs.append(animate_swarm(tr.pos[0], out / f"test_{tag}_{lab}", cfg.sim.dt, goals=one["goals"][0],
                                      title=f"{title}: held-out '{lab}' ({tag}), {c}/{n} covered"))
    summary["gifs"] = [g.name for g in gifs]
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("gifs", "test_by_item")}, indent=1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.runs, a.name, a.seed)
