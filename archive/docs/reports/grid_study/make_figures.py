"""Figures for grid_report.tex from results/grid_results.json. Run from the repo root:

    uv run python docs/reports/grid_study/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
r = json.loads(Path("results/grid_results.json").read_text())
score = lambda v: 100 * (v["filled_train"] + v["filled_heldout"]) / 2  # noqa: E731

LOSSES = ["energy", "chamfer", "laplacian", "sinkhorn", "matching"]
TIMES = ["final", "last", "terminal", "discount", "every"]
TIME_LABELS = ["final", "last 20%", "terminal", "discount", "every"]

M = np.array([[np.mean([score(v) for k, v in r.items() if k.split("_")[0] == l and k.split("_")[2] == t])
               for t in TIMES] for l in LOSSES])

plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(3.3, 2.4))
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=80, aspect="auto")
for i in range(len(LOSSES)):
    for j in range(len(TIMES)):
        ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", color="white" if M[i, j] > 50 else "black")
ax.set_xticks(range(len(TIMES)), TIME_LABELS, rotation=30, ha="right")
ax.set_yticks(range(len(LOSSES)), LOSSES)
ax.set_xlabel("time weighting")
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
cb.set_label("slots filled (%)")
fig.tight_layout()
fig.savefig(HERE / "loss_x_time.pdf")
print("wrote", HERE / "loss_x_time.pdf")
