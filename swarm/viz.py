"""Plots and animations shared by all phases."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.animation import FuncAnimation, PillowWriter


def animate_swarm(pos: torch.Tensor, path: str | Path, dt: float, goals: torch.Tensor | None = None,
                  title: str = "", trail: int = 15, every: int = 1, fps: int = 20,
                  hold: int = 10) -> Path:
    """Save a GIF of one scene.

    pos:   [T+1, N, 2] positions over time
    goals: [M, 2] goal points drawn as open circles (optional)
    trail: number of past steps drawn behind each drone
    every: keep every k-th step (every=1 at fps=20 with dt=0.05 is real time)
    hold:  extra copies of the last frame so the final formation stays on screen
    """
    pos = pos.detach().cpu()
    T1, N, _ = pos.shape
    pts = pos.reshape(-1, 2) if goals is None else torch.cat([pos.reshape(-1, 2), goals.detach().cpu()])
    lo, hi = pts.min(0).values, pts.max(0).values
    pad = 0.08 * (hi - lo).max().item() + 0.1

    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    if goals is not None:
        ax.scatter(*goals.detach().cpu().T, s=140, facecolors="none", edgecolors="0.55", lw=1.2, zorder=1)
    colors = [f"C{i % 10}" for i in range(N)]
    trails = [ax.plot([], [], color=colors[i], lw=1.2, alpha=.6)[0] for i in range(N)]
    dots = ax.scatter(pos[0, :, 0], pos[0, :, 1], c=colors, s=28, zorder=3)
    label = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=9)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()

    frames = list(range(0, T1, every))
    if frames[-1] != T1 - 1:
        frames.append(T1 - 1)
    frames += [T1 - 1] * hold

    def draw(t):
        for i, ln in enumerate(trails):
            seg = pos[max(0, t - trail):t + 1, i]
            ln.set_data(seg[:, 0], seg[:, 1])
        dots.set_offsets(pos[t])
        label.set_text(f"t = {t * dt:.2f} s")
        return [*trails, dots, label]

    path = Path(path).with_suffix(".gif")
    FuncAnimation(fig, draw, frames=frames, blit=True).save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path
