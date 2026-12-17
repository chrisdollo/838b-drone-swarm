"""Phase 3 figures: method comparison on the test set, and side-by-side GIFs of the same scene.

    uv run python scripts/phase3_figures.py        # after `uv run python -m swarm.baselines`

Writes to docs/figures/phase3/:
  comparison_test.png   coverage, formed, time to form, contact per method (115 test scenes, 10 s), from results.json
  side_<item>.gif       one test scene flown by the planner, tuned Boids and the policy, side by side. A drone ringed
                        in red is within 10 cm of another drone at that moment (what "contact" counts).
Scenes: for a held-out character, the scene whose Boids coverage is closest to Boids' mean on held-out characters
(a typical scene, not the worst); for a held-out shape, the first star scene.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swarm.baselines import boids, hungarian_pd                  # noqa: E402
from swarm.config import ROOT, load_config                       # noqa: E402
from swarm.dataset import load_or_build                          # noqa: E402
from swarm.policy import controller, load_policy                 # noqa: E402
from swarm.sim import initial_state, rollout                     # noqa: E402

OUT = ROOT / "docs/figures/phase3"
TEXT, MUTED, GRID, CONTACT_RED = "#1f2329", "#6b7280", "#e6e8ec", "#d1242f"
# fixed order: policy, Boids, planner (categorical slots 1-3 of the palette used in Phase 2 figures)
METHODS = [("policy", "Phase 2 policy", "#257de0"),
           ("boids_tuned", "Boids, tuned", "#f47230"),
           ("hungarian_start_pd", "Hungarian + PD (planner)", "#00b894")]
CONTACT, COVER = 0.10, 0.1


def comparison(res):
    panels = [("coverage", "Coverage", "%", False), ("formed", "Scenes formed", "%", False),
              ("time_to_form", "Time to form (median)", "s", True), ("contact", "Scenes with contact", "%", True)]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.1), dpi=150, sharey=True)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.68, bottom=0.12, wspace=0.18)
    ys = np.arange(len(METHODS))[::-1]
    for ax, (key, title, unit, lower) in zip(axes, panels):
        vals = [res[m]["test"][key] for m, *_ in METHODS]
        shown = [v * 100 if unit == "%" else v for v in vals]
        top = 100 if unit == "%" else 10
        ax.barh(ys, shown, height=0.58, color=[c for *_, c in METHODS])
        for y, v in zip(ys, shown):
            ax.text(v + top * 0.02, y, f"{v:.1f}%" if unit == "%" else f"{v:.2f} s", va="center",
                    fontsize=9, color=TEXT)
        ax.set_xlim(0, top * 1.22)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left", pad=16)
        ax.text(0, 1.03, "lower is better" if lower else "higher is better", transform=ax.transAxes,
                fontsize=8, color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _, u=unit: f"{v:g}%" if u == "%" else f"{v:g} s"))
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_yticks(ys, [name for _, name, _ in METHODS], fontsize=9.5, color=TEXT)
    fig.suptitle("Phase 3: the policy against the baselines", x=0.14, ha="left", fontsize=13, color=TEXT,
                 fontweight="bold")
    fig.text(0.14, 0.855, "115 held-out test scenes (40 characters, 75 shapes), N = 16, 10 s flights; "
             "contact = some pair of drones ever closer than 10 cm", fontsize=8.5, color=MUTED)
    path = OUT / "comparison_test.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def coverage_curve(pos, goals):
    """pos [T+1, N, 2], goals [N, 2] -> coverage per step (one-to-one matching)."""
    out = []
    for p in pos:
        d = np.linalg.norm(p[:, None] - goals[None], axis=-1)
        r, c = linear_sum_assignment(d ** 2)
        out.append(float((d[r, c] < COVER).mean()))
    return np.array(out)


def side_by_side(trajs, goals, path, title, dt, every=2, trail=15, hold=12):
    """trajs: list of [T+1, N, 2] arrays in METHODS order."""
    cov = [coverage_curve(p, goals) for p in trajs]
    near = []
    for p in trajs:
        d = np.linalg.norm(p[:, :, None] - p[:, None], axis=-1) + np.eye(p.shape[1]) * 9
        near.append(d.min(-1) < CONTACT)                                  # [T+1, N] drone has a neighbour < 10 cm
    pts = np.concatenate([np.concatenate(trajs).reshape(-1, 2), goals])
    lo, hi = pts.min(0), pts.max(0)
    pad = 0.06 * (hi - lo).max() + 0.1
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), dpi=80)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.82, bottom=0.02, wspace=0.04)
    fig.suptitle(title, fontsize=12, color=TEXT, y=0.985)
    fig.text(0.5, 0.905, "open circles: goals;  red ring: a drone within 10 cm of another at that moment (contact)",
             ha="center", fontsize=9, color=MUTED)
    arts = []
    for ax, (_, name, col), p in zip(axes, METHODS, trajs):
        ax.set_xlim(lo[0] - pad, hi[0] + pad); ax.set_ylim(lo[1] - pad, hi[1] + pad)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.set_title(name, fontsize=10.5, color=TEXT)
        ax.scatter(*goals.T, s=150, facecolors="none", edgecolors="0.6", lw=1.1, zorder=1)
        trails = [ax.plot([], [], color=col, lw=1.0, alpha=0.45)[0] for _ in range(p.shape[1])]
        dots = ax.scatter(p[0, :, 0], p[0, :, 1], s=30, color=col, zorder=3)
        rings = ax.scatter([], [], s=130, facecolors="none", edgecolors=CONTACT_RED, lw=1.6, zorder=4)
        label = ax.text(0.03, 0.97, "", transform=ax.transAxes, va="top", fontsize=9, color=TEXT)
        arts.append((p, trails, dots, rings, label))
    T1 = trajs[0].shape[0]
    frames = list(range(0, T1, every))
    frames = (frames if frames[-1] == T1 - 1 else frames + [T1 - 1]) + [T1 - 1] * hold
    seen = [np.zeros(T1, bool) for _ in trajs]
    for k, nr in enumerate(near):
        seen[k] = np.maximum.accumulate(nr.any(-1))

    def draw(t):
        out = []
        for k, (p, trails, dots, rings, label) in enumerate(arts):
            for i, ln in enumerate(trails):
                seg = p[max(0, t - trail):t + 1, i]
                ln.set_data(seg[:, 0], seg[:, 1])
            dots.set_offsets(p[t])
            rings.set_offsets(p[t][near[k][t]] if near[k][t].any() else np.empty((0, 2)))
            label.set_text(f"t = {t * dt:4.1f} s   coverage {cov[k][t]:4.0%}\n"
                           f"contact so far: {'yes' if seen[k][t] else 'no'}")
            out += [*trails, dots, rings, label]
        return out

    FuncAnimation(fig, draw, frames=frames, blit=True).save(path, writer=PillowWriter(fps=10))
    plt.close(fig)
    return path


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.loads((OUT / "results.json").read_text())
    print(comparison(res))

    cfg = load_config()
    test = load_or_build("test", cfg)[16]
    pol = load_policy(ROOT / "runs/phase2/seed0", cfg)
    pd_p, bd_p = res["hungarian_start_pd"]["params"], res["boids_tuned"]["params"]
    makers = {"policy": lambda g: controller(pol, g, pol.pcfg),
              "boids_tuned": lambda g: boids(g, cfg.policy, bd_p),
              "hungarian_start_pd": lambda g: hungarian_pd(g, pd_p["kp"], pd_p["kd"], "start")}
    with torch.no_grad():
        full = {m: rollout(initial_state(test["start"]), makers[m](test["goals"]), cfg.sim).pos.numpy()
                for m, *_ in METHODS}
    goals = test["goals"].numpy()
    fam = test["family"]
    boids_cov = np.array([coverage_curve(full["boids_tuned"][i], goals[i])[-1] for i in range(len(fam))])
    chars = [i for i, f in enumerate(fam) if len(f) == 1]
    target = boids_cov[chars].mean()
    i_char = min(chars, key=lambda i: (abs(boids_cov[i] - target), i))
    i_star = fam.index("star")
    for i in (i_char, i_star):
        kind = "held-out character" if len(fam[i]) == 1 else "held-out shape"
        name = f"side_{fam[i]}.gif"
        print(side_by_side([full[m][i] for m, *_ in METHODS], goals[i], OUT / name,
                           f"Test scene {i}: {kind} '{fam[i]}', same start for all three", cfg.sim.dt),
              {m: round(float(coverage_curve(full[m][i], goals[i])[-1]), 3) for m, *_ in METHODS})
