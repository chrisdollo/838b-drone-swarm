"""Phase 9 training (docs/phase9.md): depth camera + relative states, obstacles, optional knock-outs.

    PYTHONPATH=. python -m swarm.train9 --out runs/phase9/run1/seed0 --resume --set phase9.k_neighbors=8 ...

Same structure as swarm/train.py: full BPTT with gradient decay through the simulator, validation every
train.val_every iterations, best.pt by train.select (coverage | success), last.pt for resuming.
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
from swarm.phase9 import loss9, make_policy9, metrics9, rollout9, summarize9

# Phase 9 defaults on top of configs/default.yaml (decided 2026-12-16); --set overrides these too
# 2026-12-16 (to cut training time): 10 s flights (200 steps, was 15 s), batch 32 (was 64), validation every 500,
# 25k iterations (was 50k; the most promising runs are continued afterwards)
DEFAULTS = {"sim.dim": 3, "policy.dim": 3, "sim.steps": 200, "sim.a_max": 3.0, "train.lr": 1e-3,
            "train.lr_min": 1e-5, "train.iters": 25000, "train.batch": 32, "train.val_every": 500,
            "train.device": "cuda"}
WEIGHT_DECAY = 0.01   # AdamW (Back to Newton)


def evaluate9(policy, val: dict, cfg, device, chunk: int = 100) -> dict:
    p9 = cfg.phase9
    rows = []
    B = val["start"].shape[0]
    with torch.no_grad():
        for i in range(0, B, chunk):
            sc = {k: (v[i:i + chunk] if torch.is_tensor(v) else v) for k, v in val.items()}
            sc = dataset9.to_device(sc, device)
            fl = rollout9(policy, sc, cfg.sim, p9, noise=False)
            rows.append(metrics9(fl, sc, cfg.sim.dt, cfg.metrics, cfg.loss.d_min))
    m = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    return summarize9(m, cfg.metrics)


def selection_score(cfg, v: dict) -> tuple:
    if getattr(cfg.train, "select", "coverage") == "success":
        return (v["success"], v["coverage"])
    return (v["coverage"],)


def train9(cfg, seed: int, out_dir: Path, log_every: int = 25, resume: bool = False) -> dict:
    p9 = cfg.phase9
    device = torch.device(cfg.train.device if cfg.train.device != "cuda" or torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = make_policy9(p9, cfg.sim.a_max).to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.train.lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.train.iters, eta_min=cfg.train.lr_min)
    decay = math.exp(-cfg.train.decay_alpha * cfg.sim.dt)
    val = dataset9.load_or_build_val(cfg, p9)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(phase9=vars(p9), sim=vars(cfg.sim))
    log = dict(seed=seed, device=str(device), train=[], val=[], config=meta)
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
            policy.eval()
            v = evaluate9(policy, val, cfg, device)
            policy.train()
            log["val"].append(dict(it=it, **v))
            score = selection_score(cfg, v)
            if best_score is None or score > best_score:
                best_score = score
                torch.save(dict(state_dict=policy.state_dict(), it=it, val=v, **meta), out_dir / "best.pt")
            print(f"it {it:5d}  val cov {v['coverage']:.3f}  formed {v['formed']:.2f}  contact {v['contact']:.3f}  "
                  f"obst contact {v['obstacle_contact']:.3f}  success {v['success']:.3f}  "
                  f"recovery {v['recovery']:.2f}s  ({time.time() - t0:.0f}s)", flush=True)
            (out_dir / "log.json").write_text(json.dumps(log))
            if resume and it % (10 * cfg.train.val_every) == 0:
                torch.save(dict(state_dict=policy.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                                rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(), log=log,
                                best_score=best_score, it=it, elapsed=time.time() - t0), out_dir / "last.pt")
        if it == cfg.train.iters:
            break
        sc = dataset9.to_device(dataset9.train_batch(rng, cfg, p9), device)
        fl = rollout9(policy, sc, cfg.sim, p9, grad_decay=decay)
        loss, parts = loss9(fl, sc, cfg.loss, p9, cfg.sim.dt)
        opt.zero_grad()
        loss.backward()
        clip = cfg.train.grad_clip
        gnorm = (torch.nn.utils.clip_grad_norm_(policy.parameters(), clip) if clip else
                 torch.sqrt(sum((p.grad ** 2).sum() for p in policy.parameters()))).item()
        if math.isfinite(gnorm):
            opt.step()
        sched.step()
        log["train"].append(dict(it=it, loss=loss.item(), grad_norm=gnorm, n=sc["n"], **parts))
        if it % log_every == 0:
            print(f"it {it:5d}  loss {loss.item():.4f}  shape {parts['shape']:.4f}  obst {parts['obstacle']:.2e}  "
                  f"coll {parts['collision']:.2e}  grad {gnorm:.2e}  N={sc['n']}", flush=True)
    torch.save(dict(state_dict=policy.state_dict(), it=it, **meta), out_dir / "final.pt")
    log["minutes"] = (time.time() - t0) / 60
    (out_dir / "log.json").write_text(json.dumps(log))
    return log


def config_from_args(sets: list[str], **extra):
    over = dict(DEFAULTS)
    for kv in sets:
        k, v = kv.split("=", 1)
        over[k] = yaml.safe_load(v)
    over.update(extra)
    return load_config(**over)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = config_from_args(a.set)
    train9(cfg, a.seed, ROOT / a.out, resume=a.resume)
