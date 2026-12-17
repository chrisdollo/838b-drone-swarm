"""Phase 2 metrics, computed on CPU from finished trajectories.

goal coverage   share of goals whose one-to-one matched drone (Hungarian, scoring only) is within
                cover_radius at the end of the flight
final error     mean distance of each drone to its nearest goal at the end (no assignment)
collisions      pair-steps: number of (drone pair, step) with distance < d_min, summed over the flight
time to form    first time (s) from which coverage stays >= form_threshold until the end; nan if never
closest         smallest distance between two drones during the flight (m)
contact         (summarize) share of scenes whose closest pair is below contact_radius (0.10 m, a Crazyflie's width)
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def _coverage(p: np.ndarray, g: np.ndarray, r: float) -> float:
    d = np.linalg.norm(p[:, None] - g[None], axis=-1)
    i, j = linear_sum_assignment(d)
    return float((d[i, j] < r).mean())


def scene_metrics(pos: np.ndarray, goals: np.ndarray, dt: float, mcfg, d_min: float) -> dict:
    """pos [T+1, N, 2], goals [N, 2] for one scene."""
    cov_t = np.array([_coverage(p, goals, mcfg.cover_radius) for p in pos])
    ok = cov_t >= mcfg.form_threshold
    # first index from which all later steps are ok
    bad = np.where(~ok)[0]
    first = 0 if len(bad) == 0 else bad[-1] + 1
    t_form = first * dt if first < len(pos) else np.nan
    d_goal = np.linalg.norm(pos[-1][:, None] - goals[None], axis=-1).min(1)
    N = pos.shape[1]
    iu = np.triu_indices(N, 1)
    dd = np.linalg.norm(pos[1:, :, None] - pos[1:, None], axis=-1)[:, iu[0], iu[1]]
    return dict(coverage=cov_t[-1], final_error=d_goal.mean(), collisions=int((dd < d_min).sum()), time_to_form=t_form,
                closest=float(dd.min()))


def batch_metrics(pos, goals, dt: float, mcfg, d_min: float) -> dict:
    """pos [B, T+1, N, 2], goals [B, N, 2] (tensors or arrays) -> dict of per-scene arrays."""
    pos, goals = np.asarray(pos.detach().cpu() if hasattr(pos, "detach") else pos), np.asarray(goals.cpu() if hasattr(goals, "cpu") else goals)
    rows = [scene_metrics(pos[b], goals[b], dt, mcfg, d_min) for b in range(len(pos))]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def summarize(m: dict, contact_radius: float = 0.10) -> dict:
    """Means over scenes; time to form over the scenes that formed, plus the share that formed;
    contact = share of scenes with some pair ever closer than contact_radius; median closest pair."""
    tf = m["time_to_form"]
    return dict(coverage=float(m["coverage"].mean()), final_error=float(m["final_error"].mean()),
                collisions=float(m["collisions"].mean()), formed=float(np.isfinite(tf).mean()),
                time_to_form=float(np.nanmedian(tf)) if np.isfinite(tf).any() else float("nan"),
                contact=float((m["closest"] < contact_radius).mean()), closest_median=float(np.median(m["closest"])))
