"""Figures for one trained config: loss history and test GIFs, in docs/figures/phase2/<name>/.

    uv run python -m swarm.run_report --runs phase2_n12_k6_50k --name n12_k6 --n 12

Writes:
  loss_history.png   every loss term (times its weight, 200-iteration average) and the validation curve
  gifs               3 training families (validation scenes) and the 3 best + 2 worst font glyphs (test
                     scenes, ranked by coverage then final error, one start layout per glyph), at the config's N
  summary.json       validation and glyph-test metrics of the best checkpoint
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
from swarm.generalization import load_policy, load_sets
from swarm.metrics import batch_metrics, summarize
from swarm.policy import controller
from swarm.sim import initial_state, rollout
from swarm.viz import animate_swarm

FAMILY_GIFS = ("circle", "square", "convex_polygon")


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


def main(runs: str, name: str, n: int, seed: int = 0):
    cfg = load_config(**{"data.val_ns": [n]})
    out = ROOT / "docs" / "figures" / "phase2" / name
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.gif"):
        old.unlink()
    log = json.loads((ROOT / "runs" / runs / f"seed{seed}" / "log.json").read_text())
    pol = load_policy(seed, cfg, runs)
    title = f"N = {n}, {pol.pcfg.k_neighbors} neighbours"
    loss_history(log, cfg, title, out / "loss_history.png")

    val = load_or_build("val", cfg)[n]
    glyphs = load_sets(cfg)["glyphs"][n]                   # N = 6: the Phase 2 test set; N = 12: Phase 4 glyphs
    _, _, mv = fly(pol, val, slice(None), cfg)
    _, _, mt = fly(pol, glyphs, slice(None), cfg)
    summary = dict(runs=runs, n=n, k_neighbors=pol.pcfg.k_neighbors, best_it=torch.load(
        ROOT / "runs" / runs / f"seed{seed}" / "best.pt", map_location="cpu")["it"],
        val=summarize(mv), test_glyphs=summarize(mt))

    gifs = []
    for fam in FAMILY_GIFS:
        k = val["family"].index(fam)
        tr, one, m = fly(pol, val, slice(k, k + 1), cfg)
        c = round(float(m["coverage"][0]) * n)
        gifs.append(animate_swarm(tr.pos[0], out / f"family_{fam}", cfg.sim.dt, goals=one["goals"][0],
                                  title=f"{title}: {fam}, {c}/{n} covered"))
    # one start layout per glyph (the first), ranked by coverage, ties by final error
    first = {}
    for i, ch in enumerate(glyphs["family"]):
        first.setdefault(ch, i)
    score = {ch: (float(mt["coverage"][i]), -float(mt["final_error"][i])) for ch, i in first.items()}
    ranked = sorted(score, key=score.get)
    for tag, chars in (("best", ranked[::-1][:3]), ("worst", ranked[:2])):
        for ch in chars:
            i = first[ch]
            tr, one, m = fly(pol, glyphs, slice(i, i + 1), cfg)
            c = round(float(m["coverage"][0]) * n)
            gifs.append(animate_swarm(tr.pos[0], out / f"glyph_{tag}_{ch}", cfg.sim.dt, goals=one["goals"][0],
                                      title=f"{title}: glyph '{ch}' ({tag}), {c}/{n} covered"))
    summary["gifs"] = [g.name for g in gifs]
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "gifs"}, indent=1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.runs, a.name, a.n, a.seed)
