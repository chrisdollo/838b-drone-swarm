"""Phase 10 training (docs/phase10.md): the Phase 7 MLP with knock-outs (0-4 drones at 1-6 s, shape redrawn).

    C (fine-tune B_scratch, all slots + present flags):
        PYTHONPATH=. python -m swarm.train10 --out runs/phase10/C_finetune/seed0 --init runs/phase7/B_scratch/seed0/best.pt
    D (from scratch, k = 8 nearest + flags, N in [12, 20]):
        PYTHONPATH=. python -m swarm.train10 --out runs/phase10/D_scratch/seed0 --k 8 --n-start 12 20 \
            --set train.iters=40000 train.lr=3e-3 train.lr_min=3e-4

Loss: Phase 7 B (shape, collision 100, acc, jerk, stop, contact 10) over live drones / live pairs. best.pt = highest
validation coverage among checks with contact <= train.select_max_contact (coverage_under_contact, as B).
Validation: 200 scenes, N = 16, knock-outs 0-4 at 1-6 s, no obstacles (data/val10_v1_200.pt).
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from swarm import dataset9
from swarm.config import ROOT, load_config
from swarm.phase9 import loss9, metrics9, summarize9
from swarm.phase10 import rollout10
from swarm.policy import Policy

# C defaults (decided 2026-12-16): the Phase 7 A_finetune recipe on top of B_scratch
DEFAULTS = {"sim.dim": 3, "policy.dim": 3, "train.iters": 10000, "train.lr": 3e-4, "train.lr_min": 3e-5,
            "train.batch": 32, "train.val_every": 100, "train.select_max_contact": 0.05, "train.device": "cpu",
            "loss.w_contact": 10.0,
            # scenes: Phase 9 generator with knock-outs on and no obstacles
            "phase9.dropout": True, "phase9.drop_max": 4, "phase9.free_frac": 1.0}


def obs_dim(k_nb, k_goal, flags):
    return 3 + (6 + flags) * k_nb + (4 + flags) * k_goal


def expand_first_layer(state_dict: dict, k_nb: int, k_goal: int) -> dict:
    """Phase 7 weights (no flags) -> the same network with a present-flag input per neighbour and goal slot.
    Old inputs keep their weights; flag inputs get zero weights, so the expanded policy acts exactly like the old one.
    Old layout: vel 3 | k_nb x (dp 3, dv 3) | k_goal x dp 3 | k_goal taken.
    New layout: vel 3 | k_nb x (dp 3, dv 3, flag) | k_goal x dp 3 | k_goal taken | k_goal flag."""
    w = state_dict["net.0.weight"]
    H = w.shape[0]
    new = torch.zeros(H, obs_dim(k_nb, k_goal, 1))
    new[:, :3] = w[:, :3]
    for j in range(k_nb):
        new[:, 3 + 7 * j: 3 + 7 * j + 6] = w[:, 3 + 6 * j: 3 + 6 * j + 6]
    o, n = 3 + 6 * k_nb, 3 + 7 * k_nb
    new[:, n: n + 4 * k_goal] = w[:, o: o + 4 * k_goal]                # goal offsets and taken flags
    sd = dict(state_dict)
    sd["net.0.weight"] = new
    return sd


def contact_live(fl, d_safe: float) -> torch.Tensor:
    """Phase 4 closest-approach term over live pairs: sum over pairs of max(0, d_safe - min_t d)^2, per scene."""
    pos, alive = fl.pos[:, 1:], fl.alive[:, 1:]
    N = pos.shape[2]
    iu = torch.triu_indices(N, N, 1, device=pos.device)
    d = torch.sqrt(((pos[..., iu[0], :] - pos[..., iu[1], :]) ** 2).sum(-1) + 1e-6)
    live = alive[..., iu[0]] & alive[..., iu[1]]
    closest = torch.where(live, d, torch.full_like(d, 1e3)).amin(1)
    return (torch.relu(d_safe - closest) ** 2).sum(-1)


def loss10(fl, sc, cfg):
    lc = type(cfg.loss)(**{**vars(cfg.loss), "w_contact": 0.0})
    loss, parts = loss9(fl, sc, lc, cfg.phase9, cfg.sim.dt)
    if cfg.loss.w_contact:
        c = contact_live(fl, cfg.loss.d_safe).mean()
        loss = loss + cfg.loss.w_contact * c
        parts["contact"] = c.item()
    return loss, parts


def load_or_build_val(cfg) -> dict:
    path = dataset9.DATA / f"val10_v1_{cfg.data.val_per_n}.pt"
    if path.exists():
        return torch.load(path, weights_only=False)
    v = dataset9.build_val(cfg, cfg.phase9)
    torch.save(v, path)
    return v


def evaluate10(policy, val, cfg, k, flags):
    with torch.no_grad():
        fl = rollout10(policy, val, cfg.sim, k, k if k < 15 else 16, flags)
    return summarize9(metrics9(fl, val, cfg.sim.dt, cfg.metrics, cfg.loss.d_min), cfg.metrics)


def train10(cfg, seed, out_dir: Path, k: int, flags: bool, init: str | None, resume: bool):
    k_nb, k_goal = k, (k if k < 15 else 16)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(cfg.train.device if cfg.train.device != "cuda" or torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)
    policy = Policy(tuple(cfg.policy.hidden), cfg.sim.a_max, obs_dim(k_nb, k_goal, int(flags)), 3)
    if init:
        sd = torch.load(ROOT / init, map_location="cpu", weights_only=False)["state_dict"]
        policy.load_state_dict(expand_first_layer(sd, k_nb, k_goal) if flags else sd)
        print(f"initialized from {init}", flush=True)
    policy = policy.to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.train.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.train.iters, eta_min=cfg.train.lr_min)
    decay = math.exp(-cfg.train.decay_alpha * cfg.sim.dt)
    val = dataset9.to_device(load_or_build_val(cfg), device)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(k_neighbors=k_nb, k_goals=k_goal, flags=flags, init=init, n_start=cfg.phase9.n_start,
                hidden=list(cfg.policy.hidden), a_max=cfg.sim.a_max)
    log = dict(seed=seed, meta=meta, train=[], val=[])
    best_score, start, t0 = None, 0, time.time()
    if resume and (out_dir / "last.pt").exists():
        ck = torch.load(out_dir / "last.pt", map_location=device, weights_only=False)
        policy.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]; torch.set_rng_state(ck["torch_rng"].cpu())
        log, best_score, start = ck["log"], ck["best_score"], ck["it"]
        t0 -= ck["elapsed"]
        print(f"resumed at it {start}", flush=True)
    for it in range(start, cfg.train.iters + 1):
        if it % cfg.train.val_every == 0 and not (it == start and start > 0):
            v = evaluate10(policy, val, cfg, k_nb, flags)
            log["val"].append(dict(it=it, **v))
            score = (v["contact"] <= cfg.train.select_max_contact + 1e-9, v["coverage"], -v["contact"])
            if best_score is None or score > best_score:
                best_score = score
                torch.save(dict(state_dict=policy.state_dict(), it=it, val=v, meta=meta), out_dir / "best.pt")
            print(f"it {it:5d}  val cov {v['coverage']:.3f}  formed {v['formed']:.2f}  contact {v['contact']:.3f}  "
                  f"recovery {v['recovery']:.2f}s  best it {log_best(log, best_score)}  ({time.time() - t0:.0f}s)", flush=True)
            (out_dir / "log.json").write_text(json.dumps(log))
            if it % (10 * cfg.train.val_every) == 0:
                torch.save(dict(state_dict=policy.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                                rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(), log=log,
                                best_score=best_score, it=it, elapsed=time.time() - t0), out_dir / "last.pt")
        if it == cfg.train.iters:
            break
        sc = dataset9.to_device(dataset9.train_batch(rng, cfg, cfg.phase9), device)
        fl = rollout10(policy, sc, cfg.sim, k_nb, k_goal, flags, grad_decay=decay)
        loss, parts = loss10(fl, sc, cfg)
        opt.zero_grad()
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.train.grad_clip).item()
        if math.isfinite(gnorm):
            opt.step()
        sched.step()
        log["train"].append(dict(it=it, loss=loss.item(), grad_norm=gnorm, n=sc["n"], **parts))
        if it % 50 == 0:
            print(f"it {it:5d}  loss {loss.item():.4f}  shape {parts['shape']:.4f}  grad {gnorm:.2e}  N={sc['n']}", flush=True)
    torch.save(dict(state_dict=policy.state_dict(), it=it, meta=meta), out_dir / "final.pt")
    log["minutes"] = (time.time() - t0) / 60
    (out_dir / "log.json").write_text(json.dumps(log))


def log_best(log, best_score):
    for v in reversed(log["val"]):
        if (v["contact"] <= 0.05 + 1e-9, v["coverage"], -v["contact"]) == best_score:
            return v["it"]
    return "-"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--k", type=int, default=15, help="neighbour slots (15 = all; goals: 16 then, else k)")
    ap.add_argument("--no-flags", action="store_true")
    ap.add_argument("--n-start", type=int, nargs=2, default=[16, 16])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    over = dict(DEFAULTS)
    over["phase9.n_start"] = a.n_start
    for kv in a.set:
        kk, v = kv.split("=", 1)
        over[kk] = yaml.safe_load(v)
    cfg = load_config(**over)
    train10(cfg, a.seed, ROOT / a.out, a.k, not a.no_flags, a.init, a.resume)
