"""Phase 3 baselines, flown in the same simulator and scored with the same metrics as the policy.

    uv run python -m swarm.baselines        # grid searches on validation, then every method on validation + test

Every method flies the config's flight (10 s) on the fixed N = 16 sets. Controllers follow the simulator's
`controller(state, t)` interface; the simulator caps |a| at a_max.

  Hungarian + PD (centralized assignment, classical feedback)
      a_i = kp (g_sigma(i) - p_i) - kd v_i
      sigma = Hungarian matching (min total squared distance), either once on the start
      positions ("start") or recomputed on the current positions every step ("every").
      kp, kd: 10 x 10 log grid on validation.
  Boids + goal (decentralized, Reynolds rules, exactly the policy's observation)
      a_i = w_sep separation + w_align alignment + w_coh cohesion + w_goal arrive
      each rule = desired velocity - own velocity (Reynolds steering); see `boids`.
      Weights and max speed: 162-point grid on validation (BOIDS_GRID).

Selection on validation: highest coverage, then fewest collisions, then fastest median time to form.
Writes docs/figures/phase3/results.json (and the full grids to runs/phase3/grids.json).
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
from swarm.policy import controller, load_policy
from swarm.sim import initial_state, rollout

BOIDS = dict(max_speed=1.0, sep_radius=0.3, nb_radius=0.6, slow_radius=0.5,
             w_sep=1.5, w_align=1.0, w_coh=1.0, w_goal=1.0)


def match(pos: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
    """Hungarian matching per scene, min total squared distance. pos, goals [B, N, dim] -> own goal [B, N, dim]."""
    d2 = ((pos[:, :, None] - goals[:, None]) ** 2).sum(-1).cpu().numpy()
    cols = torch.stack([torch.as_tensor(linear_sum_assignment(m)[1]) for m in d2])
    return goals.gather(1, cols[..., None].expand(-1, -1, goals.shape[-1]).to(goals.device))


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
    (pcfg.k_neighbors nearest drones with relative position/velocity, pcfg.k_goals nearest goals, 'taken' flags).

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


BOIDS_GRID = dict(w_sep=[0.5, 1.5, 3.0], w_align=[0.0, 0.5, 1.0], w_coh=[0.0, 0.5, 1.0], w_goal=[1.0, 2.0],
                  max_speed=[0.5, 1.0, 2.0])
CONTACT = 0.10     # m, about a Crazyflie's width


def evaluate_controller(make, sets: dict, cfg) -> dict:
    """make(goals) -> controller. Metrics per set: summarize() plus effort (mean |a|^2), contact (share of scenes
    with some pair ever closer than CONTACT) and the median over scenes of the closest pair distance."""
    out = {}
    for name, sc in sets.items():
        with torch.no_grad():
            tr = rollout(initial_state(sc["start"]), make(sc["goals"]), cfg.sim)
        out[name] = summarize(batch_metrics(tr.pos, sc["goals"], cfg.sim.dt, cfg.metrics, cfg.loss.d_min))
        p = tr.pos[:, 1:]
        iu = torch.triu_indices(p.shape[2], p.shape[2], 1)
        closest = (p[:, :, :, None] - p[:, :, None]).norm(dim=-1)[..., iu[0], iu[1]].amin((1, 2)).numpy()
        out[name].update(effort=float((tr.acc ** 2).sum(-1).mean()), contact=float((closest < CONTACT).mean()),
                         closest_median=float(np.median(closest)))
    return out


def _rank(r):
    ttf = r["time_to_form"] if np.isfinite(r["time_to_form"]) else np.inf
    return (r["coverage"], -r["collisions"], -ttf)


def pd_grid(val: dict, cfg, mode: str) -> tuple[dict, list]:
    """10 x 10 log grid, kp 0.5-8, kd 0.5-6, on validation."""
    rows = []
    for kp in np.geomspace(0.5, 8, 10):
        for kd in np.geomspace(0.5, 6, 10):
            m = evaluate_controller(lambda g: hungarian_pd(g, kp, kd, mode), {"val": val}, cfg)["val"]
            rows.append(dict(kp=float(kp), kd=float(kd), **m))
    return max(rows, key=_rank), rows


def boids_grid(val: dict, cfg) -> tuple[dict, list]:
    """Every combination of BOIDS_GRID (radii as in BOIDS), on validation."""
    import itertools
    rows = []
    keys = list(BOIDS_GRID)
    for vals in itertools.product(*BOIDS_GRID.values()):
        prm = {**BOIDS, **dict(zip(keys, vals))}
        m = evaluate_controller(lambda g: boids(g, cfg.policy, prm), {"val": val}, cfg)["val"]
        rows.append(dict(params=prm, **m))
    return max(rows, key=_rank), rows


def subset(scenes, keep):
    idx = [i for i, f in enumerate(scenes["family"]) if keep(f)]
    return dict(start=scenes["start"][idx], goals=scenes["goals"][idx], family=[scenes["family"][i] for i in idx])


def main():
    cfg = load_config()
    n = cfg.data.val_ns[0]
    val, test = load_or_build("val", cfg)[n], load_or_build("test", cfg)[n]
    sets = {"val": val, "test": test, "test_chars": subset(test, lambda f: len(f) == 1),
            "test_shapes": subset(test, lambda f: len(f) > 1)}
    res, grids = {}, {}
    t0 = time.time()
    for mode in ("start", "every"):
        best, grids[f"pd_{mode}"] = pd_grid(val, cfg, mode)
        kp, kd = best["kp"], best["kd"]
        print(f"Hungarian ({mode}) + PD: best kp {kp:.2f}, kd {kd:.2f}, val {best['coverage']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        res[f"hungarian_{mode}_pd"] = dict(params=dict(kp=kp, kd=kd), **evaluate_controller(
            lambda g, kp=kp, kd=kd, mode=mode: hungarian_pd(g, kp, kd, mode), sets, cfg))
    best, grids["boids"] = boids_grid(val, cfg)
    prm = best["params"]
    print(f"Boids: best {prm}, val {best['coverage']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    res["boids_tuned"] = dict(params=prm, **evaluate_controller(lambda g: boids(g, cfg.policy, prm), sets, cfg))
    pol = load_policy(ROOT / "runs" / "phase2" / "seed0", cfg)
    res["policy"] = dict(params="runs/phase2/seed0/best.pt",
                         **evaluate_controller(lambda g: controller(pol, g, pol.pcfg), sets, cfg))
    for name in sets:
        print(f"\n{name}")
        for k, r in res.items():
            m = r[name]
            print(f"  {k:20s} cov {m['coverage']:6.1%}  formed {m['formed']:5.0%}  ttf {m['time_to_form']:5.2f}s  "
                  f"coll {m['collisions']:6.1f}  contact {m['contact']:4.0%}  closest {m['closest_median']:.3f}  "
                  f"effort {m['effort']:.2f}")
    out = ROOT / "docs" / "figures" / "phase3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str))
    (ROOT / "runs" / "phase3").mkdir(parents=True, exist_ok=True)
    (ROOT / "runs" / "phase3" / "grids.json").write_text(json.dumps(grids, default=str))
    return res


if __name__ == "__main__":
    main()
