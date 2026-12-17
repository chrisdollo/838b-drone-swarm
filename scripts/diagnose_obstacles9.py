"""Phase 9: what are E2's obstacle contacts? (docs/phase9.md, diagnosis requested 2026-12-16)

    PYTHONPATH=. python scripts/diagnose_obstacles9.py [--run E2 --ckpt final] [--seconds 10]

Flies the policy on the obstacle test set (185 items x m = 0, 1, 2, 4 knock-outs, 740 scenes; noise off) and, for
every drone that comes within obstacle_contact_radius (5 cm) of an obstacle surface while alive, records:
    when      first contact time, before / after the knock-out, before / after the shape first formed
    where     obstacle kind and radius, deepest penetration, steps in contact, distance to the nearest goal in force
    how       speed, vertical share of the velocity, approach speed toward the surface, heading vs horizontal velocity
    seen      was the obstacle in the drone's camera view (any full-resolution ray hits it within depth_max, other
              obstacles ignored, drones ignored) in each of the 10 steps (0.5 s) before contact
    crowding  other live drones within 0.3 m at contact
Writes docs/figures/phase9/obstacle_diagnosis_<run>.{txt,json}.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_phase9 import load_or_build_obstacle_test                       # noqa: E402
from swarm import dataset9                                               # noqa: E402
from swarm.config import ROOT, load_config                               # noqa: E402
from swarm.obstacles import CYLINDER, ray_hits                           # noqa: E402
from swarm.phase9 import _cov, camera_dirs, goals_at, rotate_to_world          # noqa: E402
from swarm.phase9e import rollout9e                                      # noqa: E402
from swarm.phase10 import load_or_build_knockout_test                    # noqa: E402
from swarm.train9e import DEFAULTS, make_policy                          # noqa: E402

LOOKBACK = 10


def per_obstacle_distance(pos, obst, mask):
    """pos [T, N, 3], obst [K, 5], mask [K] -> surface distance [T, N, K] (inf for padding)."""
    diff = pos[:, :, None, :] - obst[None, None, :, :3]
    cyl = obst[:, 4] == CYLINDER
    d = np.where(cyl, np.linalg.norm(diff[..., :2], axis=-1), np.linalg.norm(diff, axis=-1)) - obst[:, 3]
    return np.where(mask, d, np.inf)


def coverage_formed_step(pos, alive, goals, gvalid, cover_radius, thr):
    """First step from which coverage stays >= thr (None if never), as in metrics9."""
    T1 = pos.shape[0]
    ok = np.array([_cov(pos[t][alive[t]], goals[t][gvalid[t]], cover_radius) >= thr for t in range(T1)])
    bad = np.where(~ok)[0]
    first = 0 if len(bad) == 0 else bad[-1] + 1
    return first if first < T1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="E2")
    ap.add_argument("--ckpt", default="final")
    ap.add_argument("--seconds", type=float, default=10.0)
    a = ap.parse_args()
    cfg = load_config(**DEFAULTS)
    p9, mc = cfg.phase9, cfg.metrics
    rc = mc.obstacle_contact_radius
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    compiled = device.type == "cuda"
    obst_sets = load_or_build_obstacle_test(cfg, load_or_build_knockout_test(cfg))
    pol = make_policy(a.run if a.run != "B" else "E1", cfg)
    if a.run != "B":
        d = torch.load(ROOT / "runs" / "phase9" / a.run / "seed0" / f"{a.ckpt}.pt", map_location="cpu", weights_only=False)
        pol.load_state_dict(d["state_dict"])
    pol = pol.to(device).eval()
    steps = int(round(a.seconds / cfg.sim.dt))
    dt = cfg.sim.dt
    dirs = camera_dirs(p9, device)
    events, scenes = [], []
    for m, sc_all in obst_sets.items():
        B = sc_all["start"].shape[0]
        for i0 in range(0, B, 100):
            sc = dataset9.to_device({k: (v[i0:i0 + 100] if torch.is_tensor(v) else v) for k, v in sc_all.items()}, device)
            with torch.no_grad():
                fl = rollout9e(pol, sc, cfg.sim, p9, noise=False, steps=steps, compiled=compiled)
                goals, gvalid = goals_at(fl, sc)
            P, V, AL, Y = (x.cpu().numpy() for x in (fl.pos, fl.vel, fl.alive, fl.yaw))
            G, GV = goals.cpu().numpy(), gvalid.cpu().numpy()
            O, OM = sc["obst"].cpu().numpy(), sc["obst_mask"].cpu().numpy()
            td = sc["t_drop"].cpu().numpy()
            for b in range(P.shape[0]):
                n_obst = int(OM[b].sum())
                rec = dict(m=m, item=i0 + b, n_obst=n_obst, contact_drones=0)
                if n_obst == 0:
                    scenes.append(rec)
                    continue
                dk = per_obstacle_distance(P[b], O[b], OM[b])                    # [T+1, N, K]
                ds = dk.min(-1)
                ds = np.where(AL[b], ds, np.inf)
                ds[0] = np.inf                                                   # start (clear by construction)
                f_step = coverage_formed_step(P[b], AL[b], G[b], GV[b], mc.cover_radius, mc.form_threshold)
                for n in np.where((ds < rc).any(0))[0]:
                    tc = int(np.argmax(ds[:, n] < rc))
                    k = int(dk[tc, n].argmin())
                    ob = O[b, k]
                    c = ob[:3].copy()
                    if ob[4] == CYLINDER:
                        c[2] = P[b, tc, n, 2]
                    normal = P[b, tc, n] - c
                    normal /= np.linalg.norm(normal) + 1e-9
                    v = V[b, tc, n]
                    sp = float(np.linalg.norm(v))
                    hv = math.atan2(v[1], v[0])
                    head_err = abs((Y[b, tc, n] - hv + math.pi) % (2 * math.pi) - math.pi) if np.linalg.norm(v[:2]) > 0.1 else float("nan")
                    # visibility of obstacle k from drone n over the LOOKBACK steps before contact
                    ts = list(range(max(1, tc - LOOKBACK), tc))
                    seen = []
                    if ts:
                        o = torch.tensor(P[b, ts, n][:, None], dtype=torch.float32, device=device)      # [L, 1, 3]
                        yw = torch.tensor(Y[b, ts, n][:, None], dtype=torch.float32, device=device)
                        dw = rotate_to_world(dirs[None, None], torch.cos(yw)[..., None], torch.sin(yw)[..., None])
                        one = torch.tensor(ob[None, None], dtype=torch.float32, device=device).expand(len(ts), 1, 5)
                        hit = ray_hits(o, dw, one, torch.ones(len(ts), 1, dtype=torch.bool, device=device))
                        seen = ((hit < p9.depth_max).any(-1)[:, 0]).cpu().numpy().tolist()
                    others = np.linalg.norm(P[b, tc] - P[b, tc, n], axis=-1)
                    crowd = int(((others < 0.3) & AL[b, tc]).sum() - 1)
                    gd = np.linalg.norm(G[b, tc][GV[b, tc]] - P[b, tc, n], axis=-1).min()
                    events.append(dict(
                        m=int(m), item=int(i0 + b), drone=int(n), t=tc * dt,
                        after_drop=bool(tc >= td[b]), after_formed=bool(f_step is not None and tc >= f_step),
                        kind="pillar" if ob[4] == CYLINDER else "sphere", radius=float(ob[3]),
                        depth=float(ds[:, n].min()), steps_in_contact=int((ds[:, n] < rc).sum()),
                        goal_dist=float(gd), speed=sp, vert_share=float(abs(v[2]) / (sp + 1e-9)),
                        approach=float(-(v @ normal)), head_err_deg=math.degrees(head_err),
                        seen_frac=float(np.mean(seen)) if seen else float("nan"),
                        seen_any=bool(any(seen)) if seen else False,
                        seen_last=bool(seen[-1]) if seen else False, crowd=crowd))
                    rec["contact_drones"] += 1
                scenes.append(rec)
        print(f"m = {m} done", flush=True)
    write(a, events, scenes, rc)


def write(a, events, scenes, rc):
    E = events
    nsc = len(scenes)
    with_obst = [s for s in scenes if s["n_obst"] > 0]
    hit = [s for s in scenes if s["contact_drones"] > 0]
    q = lambda xs, p: float(np.nanpercentile(xs, p)) if len(xs) else float("nan")
    pct = lambda f: f"{np.mean([f(e) for e in E]):.0%}" if E else "-"
    med = lambda k: f"{q([e[k] for e in E], 50):.2f} (IQR {q([e[k] for e in E], 25):.2f}-{q([e[k] for e in E], 75):.2f})"
    cd = np.array([s["contact_drones"] for s in hit])
    L = [f"Phase 9 obstacle contacts of {a.run} {a.ckpt}.pt on the obstacle test set ({nsc} scenes = 185 items x "
         f"m = 0, 1, 2, 4; {a.seconds:g} s; contact = a live drone centre within {rc * 100:.0f} cm of a surface)", "",
         f"scenes with obstacles: {len(with_obst)}; with a contact: {len(hit)} ({len(hit) / nsc:.1%} of all scenes, "
         f"{len(hit) / max(1, len(with_obst)):.1%} of scenes with obstacles)",
         f"contacting drones per contact scene: 1: {(cd == 1).mean():.0%}, 2: {(cd == 2).mean():.0%}, "
         f"3+: {(cd >= 3).mean():.0%}  (total drone contacts: {len(E)})", "",
         "Per contacting drone (first contact):",
         f"  time of contact (s)                   {med('t')}",
         f"  after the knock-out                   {pct(lambda e: e['after_drop'])} (of drones in scenes with m > 0: "
         f"{np.mean([e['after_drop'] for e in E if e['m'] > 0]):.0%})" if any(e['m'] > 0 for e in E) else "",
         f"  after the shape first formed          {pct(lambda e: e['after_formed'])}",
         f"  pillar / sphere                       {pct(lambda e: e['kind'] == 'pillar')} / {pct(lambda e: e['kind'] == 'sphere')}",
         f"  obstacle radius (m)                   {med('radius')}",
         f"  deepest point (m, < 0 = inside)       {med('depth')}",
         f"  went inside the obstacle (< 0)        {pct(lambda e: e['depth'] < 0)}",
         f"  steps within 5 cm                     {med('steps_in_contact')}",
         f"  distance to nearest goal (m)          {med('goal_dist')}",
         f"  speed (m/s)                           {med('speed')}",
         f"  approach speed toward surface (m/s)   {med('approach')}",
         f"  vertical share of velocity            {med('vert_share')}",
         f"  heading vs horizontal velocity (deg)  {med('head_err_deg')}",
         f"  other drones within 0.3 m             {med('crowd')}",
         f"  obstacle in camera view, 0.5 s before contact:",
         f"    never                               {pct(lambda e: not e['seen_any'])}",
         f"    in the last step before contact     {pct(lambda e: e['seen_last'])}",
         f"    share of the 10 steps               {med('seen_frac')}", ""]
    for lab, f in [("pillar", lambda e: e["kind"] == "pillar"), ("sphere", lambda e: e["kind"] == "sphere"),
                   ("never seen", lambda e: not e["seen_any"]), ("seen", lambda e: e["seen_any"])]:
        s = [e for e in E if f(e)]
        if s:
            L.append(f"  {lab:11s} n = {len(s):3d}  median depth {q([e['depth'] for e in s], 50):+.3f} m  "
                     f"median t {q([e['t'] for e in s], 50):.2f} s  after formed {np.mean([e['after_formed'] for e in s]):.0%}  "
                     f"median goal dist {q([e['goal_dist'] for e in s], 50):.2f} m")
    txt = "\n".join(x for x in L if x is not None)
    print(txt, flush=True)
    out = ROOT / "docs" / "figures" / "phase9"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"obstacle_diagnosis_{a.run}.txt").write_text(txt + "\n")
    (out / f"obstacle_diagnosis_{a.run}.json").write_text(json.dumps(dict(events=E, scenes=scenes)))


if __name__ == "__main__":
    main()
