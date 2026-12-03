"""Phase 3 baselines, flown in the same simulator and scored with the same metrics as the policy.

    uv run python -m swarm.baselines        # PD grid search on validation, then every method on val + test

Controllers follow the simulator's `controller(state, t)` interface; the simulator caps |a| at a_max.

  Hungarian + PD (centralized assignment, classical feedback)
      a_i = kp (g_sigma(i) - p_i) - kd v_i
      sigma = Hungarian matching (min total squared distance), either once on the start
      positions ("start") or recomputed on the current positions every step ("every").
  Boids + goal (decentralized, hand-set Reynolds rules, same sensing as the policy)
      a_i = 1.5 separation + 1.0 alignment + 1.0 cohesion + 1.0 arrive
      each rule = desired velocity - own velocity (Reynolds steering); see `boids`.
"""

import json
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from swarm.config import ROOT, load_config
from swarm.dataset import load_or_build
from swarm.metrics import batch_metrics, summarize
from swarm.observations import observe
from swarm.generalization import load_policy
from swarm.policy import controller
from swarm.sim import initial_state, rollout

BOIDS = dict(max_speed=1.0, sep_radius=0.3, nb_radius=0.6, slow_radius=0.5,
             w_sep=1.5, w_align=1.0, w_coh=1.0, w_goal=1.0)


def match(pos: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
    """Hungarian matching per scene, min total squared distance. pos, goals [B, N, 2] -> own goal [B, N, 2]."""
    d2 = ((pos[:, :, None] - goals[:, None]) ** 2).sum(-1).cpu().numpy()
    cols = torch.stack([torch.as_tensor(linear_sum_assignment(m)[1]) for m in d2])
    return goals.gather(1, cols[..., None].expand(-1, -1, 2).to(goals.device))


def hungarian_pd(goals: torch.Tensor, kp: float, kd: float, mode: str = "start"):
    """Centralized: every drone is told its goal. mode "start" (assign once) or "every" (re-assign each step)."""
    own = {}

    def act(state, t):
        if mode == "every" or "g" not in own:
            own["g"] = match(state.pos, goals)
        return kp * (own["g"] - state.pos) - kd * state.vel
    return act


def _toward(x: torch.Tensor, speed: float) -> torch.Tensor:
    """Vector of length `speed` along x (zero where x is zero)."""
    n = x.norm(dim=-1, keepdim=True)
    return torch.where(n > 1e-9, x / n.clamp_min(1e-9) * speed, torch.zeros_like(x))


def boids(goals: torch.Tensor, pcfg, p: dict = BOIDS):
    """Decentralized Reynolds rules + goal arrival, using exactly the policy's observation
    (6 nearest drones with relative position/velocity, 6 nearest goals, 'taken' flags).

    separation: away from neighbours closer than sep_radius, each weighted by 1/distance
    alignment:  match the mean velocity of neighbours within nb_radius
    cohesion:   toward the mean position of neighbours within nb_radius
    arrive:     toward the nearest goal not taken by another drone (the nearest goal if all are),
                at max_speed, slowing linearly inside slow_radius
    Each rule's steering = desired velocity - own velocity (Reynolds); the weighted sum is capped by the simulator.
    """
    k_nb, k_g = pcfg.k_neighbors, pcfg.k_goals

    def act(state, t):
        obs = observe(state.pos, state.vel, goals, k_nb, k_g, pcfg.taken_radius)
        v = obs[..., :2]                                                   # [B, N, 2]
        nb = obs[..., 2:2 + 4 * k_nb].unflatten(-1, (k_nb, 4))             # [B, N, k, 4]
        rp, rv = nb[..., :2], nb[..., 2:]
        d = rp.norm(dim=-1)                                                # [B, N, k]
        real = d > 0                                                       # zero-padded slots are not drones
        g = obs[..., 2 + 4 * k_nb:2 + 4 * k_nb + 2 * k_g].unflatten(-1, (k_g, 2))   # [B, N, kg, 2]
        taken = obs[..., -k_g:]                                            # [B, N, kg]

        def steer(desired, active):
            return torch.where(active[..., None], desired - v, torch.zeros_like(v))

        close = (real & (d < p["sep_radius"])).float()
        away = -(rp / d.clamp_min(1e-6)[..., None] ** 2 * close[..., None]).sum(2)
        sep = steer(_toward(away, p["max_speed"]), close.sum(-1) > 0)

        near = (real & (d < p["nb_radius"])).float()
        cnt = near.sum(-1, keepdim=True).clamp_min(1)
        mean_v = v + (rv * near[..., None]).sum(2) / cnt                  # neighbours' mean absolute velocity
        align = steer(_toward(mean_v, p["max_speed"]), near.sum(-1) > 0)
        coh = steer(_toward((rp * near[..., None]).sum(2) / cnt, p["max_speed"]), near.sum(-1) > 0)

        free = taken < 0.5
        first_free = torch.where(free.any(-1), free.float().argmax(-1), torch.zeros_like(free[..., 0], dtype=torch.long))
        to_goal = g.gather(2, first_free[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)   # [B, N, 2]
        dist = to_goal.norm(dim=-1, keepdim=True)
        arrive = _toward(to_goal, 1.0) * p["max_speed"] * (dist / p["slow_radius"]).clamp(max=1.0) - v

        return p["w_sep"] * sep + p["w_align"] * align + p["w_coh"] * coh + p["w_goal"] * arrive
    return act


def evaluate_controller(make, sets: dict, cfg) -> dict:
    """make(goals) -> controller. Metrics per N and the mean over N, as swarm.train.evaluate."""
    out = {}
    for n, sc in sets.items():
        with torch.no_grad():
            tr = rollout(initial_state(sc["start"]), make(sc["goals"]), cfg.sim)
        out[n] = summarize(batch_metrics(tr.pos, sc["goals"], cfg.sim.dt, cfg.metrics, cfg.loss.d_min))
        out[n]["effort"] = float((tr.acc ** 2).sum(-1).mean())
    out["mean"] = {k: float(np.nanmean([out[n][k] for n in sets])) for k in out[next(iter(sets))]}
    return out


def pd_grid(val: dict, cfg, mode: str) -> tuple[dict, list]:
    """10 x 10 log grid, kp 0.5-8, kd 0.5-6, on validation.
    Best = highest coverage, ties -> fewer collisions, then -> fastest median time to form."""
    rows = []
    for kp in np.geomspace(0.5, 8, 10):
        for kd in np.geomspace(0.5, 6, 10):
            m = evaluate_controller(lambda g: hungarian_pd(g, kp, kd, mode), val, cfg)["mean"]
            rows.append(dict(kp=float(kp), kd=float(kd), **m))
    ttf = lambda r: r["time_to_form"] if np.isfinite(r["time_to_form"]) else np.inf
    best = max(rows, key=lambda r: (r["coverage"], -r["collisions"], -ttf(r)))
    return best, rows


def main():
    cfg = load_config()
    val, test = load_or_build("val", cfg), load_or_build("test", cfg)
    out_dir = ROOT / "runs" / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    t0 = time.time()
    for mode in ("start", "every"):
        best, grid = pd_grid(val, cfg, mode)
        kp, kd = best["kp"], best["kd"]
        print(f"Hungarian ({mode}) + PD: best kp {kp:.2f}, kd {kd:.2f}, val coverage {best['coverage']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        make = lambda g, kp=kp, kd=kd, mode=mode: hungarian_pd(g, kp, kd, mode)
        res[f"hungarian_{mode}_pd"] = dict(params=dict(kp=kp, kd=kd), grid=grid,
                                           val=evaluate_controller(make, val, cfg), test=evaluate_controller(make, test, cfg))
    make = lambda g: boids(g, cfg.policy)
    res["boids"] = dict(params=BOIDS, val=evaluate_controller(make, val, cfg), test=evaluate_controller(make, test, cfg))
    for s in sorted(int(p.name[4:]) for p in (ROOT / "runs" / "phase2").glob("seed*") if (p / "best.pt").exists()):
        pol = load_policy(s, cfg, "phase2")
        make = lambda g, pol=pol: controller(pol, g, pol.pcfg)
        res[f"policy_seed{s}"] = dict(val=evaluate_controller(make, val, cfg), test=evaluate_controller(make, test, cfg))
    for k, r in res.items():
        print(f"{k:22s} val {r['val']['mean']['coverage']*100:5.1f}%  test {r['test']['mean']['coverage']*100:5.1f}%  "
              f"test coll {r['test']['mean']['collisions']:6.1f}  test formed {r['test']['mean']['formed']*100:5.1f}%")
    (out_dir / "results.json").write_text(json.dumps(res, default=str))
    return res


if __name__ == "__main__":
    main()
