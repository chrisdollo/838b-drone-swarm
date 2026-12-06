"""Validation coverage and collisions vs iteration for the five 10 s runs (started 2026-12-05), two figures.

    uv run python scripts/plot_progress.py --max-it 15000

Reads watcher.txt (written by scripts/watcher.py): one validation check every 500 iterations for every run, so
all five are sampled alike even when the cluster can't be reached. Each check is drawn faintly; the solid line
is a centred rolling mean over 3 checks (1,500 iterations). Dashed: the previous full-view policy (run 2,
trained on 5 s) flown 10 s on the same set.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from watcher import OUT as WATCHER, RUNS   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures/10s"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # categorical slots 1-5, fixed order
LABELS = {"full": "Full view", "coll100": "Collision weight 100", "barrier": "Barrier penalty",
          "ramp": "Weight ramp 0→100", "radius1m": "Sensing radius 1 m"}
OLD = dict(coverage=0.966, collisions=42.8)   # run 2 flown 10 s (docs/figures/phase2/test_5s_vs_10s.json)
TEXT, MUTED, GRID = "#1f2329", "#6b7280", "#e6e8ec"


def rolling(y, k=3):
    pad = k // 2
    yp = np.pad(y, pad, mode="edge")
    return np.convolve(yp, np.ones(k) / k, mode="valid")


def place_labels(ends, lo, hi, min_gap):
    """Nudge end-label y positions apart (in data units) so they don't overlap."""
    order = sorted(range(len(ends)), key=lambda i: ends[i])
    ys = [ends[i] for i in order]
    for k in range(1, len(ys)):
        ys[k] = max(ys[k], ys[k - 1] + min_gap)
    shift = max(0, ys[-1] - hi)
    ys = [min(max(y - shift, lo), hi) for y in ys]
    out = [0] * len(ends)
    for k, i in enumerate(order):
        out[i] = ys[k]
    return out


def figure(series, key, max_it, ylabel, title, fname, log=False):
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    fig.subplots_adjust(left=0.08, right=0.78, top=0.86, bottom=0.12)
    ends = []
    for (name, it, y), c in zip(series, COLORS):
        ax.plot(it, y, color=c, lw=0.8, alpha=0.28)
        sm = rolling(y)
        ax.plot(it, sm, color=c, lw=2, label=LABELS[name], solid_capstyle="round")
        ends.append((it[-1], sm[-1]))
    old = OLD[key]
    ax.axhline(old, color=MUTED, lw=1.2, ls=(0, (4, 3)))
    ax.set_xlim(0, max_it * 1.005)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    else:
        ax.set_ylim(0, 1.0)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.text(max_it * 0.01, old, f"previous full-view policy, 10 s: {old:.1%}" if key == "coverage"
            else f"previous full-view policy, 10 s: {old:.0f}", color=MUTED, fontsize=8.5,
            va="bottom" if key == "coverage" else "top")
    # direct labels at the right edge, in text ink with a colour key mark
    lo, hi = ax.get_ylim()
    tr = (lambda v: np.log10(v)) if log else (lambda v: v)
    inv = (lambda v: 10 ** v) if log else (lambda v: v)
    ys = place_labels([tr(e[1]) for e in ends], tr(lo), tr(hi), (tr(hi) - tr(lo)) * 0.055)
    for (name, *_), c, (x, y), yl in zip(series, COLORS, ends, ys):
        val = f"{y:.0%}" if key == "coverage" else f"{y:.0f}"
        ax.annotate("", xy=(x, y), xytext=(max_it * 1.03, inv(yl)), xycoords="data",
                    arrowprops=dict(arrowstyle="-", color=c, lw=1, alpha=0.7), annotation_clip=False)
        ax.text(max_it * 1.035, inv(yl), f"■ ", color=c, fontsize=9, va="center", clip_on=False)
        ax.text(max_it * 1.06, inv(yl), f"{LABELS[name]}  {val}", color=TEXT, fontsize=9, va="center", clip_on=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("training iteration", color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
    fig.suptitle(title, x=0.08, ha="left", fontsize=13, color=TEXT, fontweight="semibold")
    fig.text(0.08, 0.895, "200 validation scenes flown 10 s, one check every 500 iterations (faint); "
             "solid = mean over 1,500 iterations; seed 0", color=MUTED, fontsize=8.5)
    ax.legend(loc="lower right" if key == "coverage" else "upper right", frameon=False, fontsize=8.5,
              labelcolor=TEXT, ncol=1)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / fname)
    plt.close(fig)
    return OUT / fname


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-it", type=int, default=15000)
    a = ap.parse_args()
    data = {name: {} for name, *_ in RUNS}
    for line in WATCHER.read_text().splitlines():          # table rows: "  iter |  cov% coll |  cov% coll | ..."
        cells = line.split("|")
        if len(cells) != len(RUNS) + 1 or not cells[0].strip().isdigit():
            continue
        it = int(cells[0])
        for (name, *_), c in zip(RUNS, cells[1:]):
            if c.split():
                cov, coll = c.split()
                data[name][it] = (float(cov.rstrip("%")) / 100, None, float(coll))
    out = {}
    for key, idx in (("coverage", 0), ("collisions", 2)):
        series = []
        for name, *_ in RUNS:
            its = sorted(i for i in data[name] if 0 < i <= a.max_it)
            series.append((name, np.array(its), np.array([data[name][i][idx] for i in its])))
        out[key] = series
    missing = [n for n, it, _ in out["coverage"] if not len(it) or it[-1] < a.max_it]
    if missing:
        print("not yet at", a.max_it, ":", ", ".join(f"{n} ({it[-1] if len(it) else 0})" for n, it, _ in out["coverage"] if n in missing))
    print(figure(out["coverage"], "coverage", a.max_it, "validation coverage (goals within 0.1 m)",
                 "Validation coverage while training", f"coverage_to_{a.max_it // 1000}k.png"))
    print(figure(out["collisions"], "collisions", a.max_it, "collision pair-steps per scene (< 0.15 m, log scale)",
                 "Collisions while training", f"collisions_to_{a.max_it // 1000}k.png", log=True))
