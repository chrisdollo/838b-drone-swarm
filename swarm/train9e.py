"""Phase 9 runs E1 and E2 (docs/phase9.md, decided 2026-12-16).

    PYTHONPATH=. python -m swarm.train9e --run E1 --out runs/phase9/E1/seed0 [--resume] [--set key=value ...]

Common: obstacles (data_version 2: kind drawn once per obstacle, about half pillars), 0-4 knock-outs at 1-6 s with the
shape redrawn, start N = 16, 10 s flights, a_max 2, batch 32, gradient decay 0.92 /s, clip 1.0. Loss: Phase 7 B's
loss on live drones (contact term 10) + drone-obstacle hinge (0.15 m, weight 100). Validation on
data/val9_v2_drop_200.pt. best.pt = highest coverage among checks with drone contact <= 5% and obstacle contact
<= 5%. last.pt every 1000 iterations (resumable), final.pt at the end.
    E1  B_scratch + zero-initialised depth branch, Adam 3e-4 -> 3e-5 cosine, 15k iterations, validation every 250
    E2  Back to Newton CNN + GRU from scratch, AdamW (wd 0.01) 1e-3 -> 1e-5 cosine, 25k, validation every 500
    E3  E1 + an obstacle contact term: w_obst_contact (10) * sum over drones of max(0, d_safe_obst (0.15 m) -
        closest approach to any obstacle surface over the flight)^2, mean over scenes (decided 2026-12-16).
        Collapsed (coverage 96% -> 1% within 250 iterations; the term started at 5x the shape loss); cancelled.
    E3b E3 with w_obst_contact 1 (decided 2026-12-16)
    E2b E2 continued from runs/phase9/E2/seed0/final.pt (it 25000) with a new schedule: fresh AdamW (wd 0.01)
        3e-4 -> 1e-5 cosine, 15k iterations, validation every 500; everything else as E2 (decided 2026-12-16)
On a GPU the rollout is compiled (torch.compile) and the next batch of scenes is generated in a background process
while the current one trains.
"""

import argparse
import json
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import yaml

from swarm import dataset9
from swarm.config import ROOT, load_config
from swarm.phase9 import metrics9, summarize9
from swarm.phase9e import BDepthPolicy, init_from_b, make_e2, rollout9e
from swarm.train10 import loss10

DEFAULTS = {"sim.dim": 3, "policy.dim": 3, "sim.steps": 200, "sim.a_max": 2.0,
            "train.batch": 32, "train.select_max_contact": 0.05, "train.device": "cuda", "loss.w_contact": 10.0,
            "phase9.dropout": True, "phase9.drop_max": 4, "phase9.n_start": [16, 16], "phase9.fixed_kind": True,
            "phase9.data_version": 2}
RUNS = {"E1": {"train.iters": 15000, "train.lr": 3e-4, "train.lr_min": 3e-5, "train.val_every": 250},
        "E2": {"train.iters": 25000, "train.lr": 1e-3, "train.lr_min": 1e-5, "train.val_every": 500},
        "E3": {"train.iters": 15000, "train.lr": 3e-4, "train.lr_min": 3e-5, "train.val_every": 250,
               "phase9.w_obst_contact": 10.0, "phase9.d_safe_obst": 0.15},
        "E3b": {"train.iters": 15000, "train.lr": 3e-4, "train.lr_min": 3e-5, "train.val_every": 250,
                "phase9.w_obst_contact": 1.0, "phase9.d_safe_obst": 0.15},
        "E2b": {"train.iters": 15000, "train.lr": 3e-4, "train.lr_min": 1e-5, "train.val_every": 500}}
FINETUNED = ("E1", "E3", "E3b")
INIT = "runs/phase7/B_scratch/seed0/best.pt"
CONTINUED = {"E2b": "runs/phase9/E2/seed0/final.pt"}


def make_policy(run, cfg):
    p9 = cfg.phase9
    if run in FINETUNED:
        pol = BDepthPolicy(cfg.sim.a_max, (64, 64), img_hw=(p9.img_h // p9.pool, p9.img_w // p9.pool))
        return init_from_b(pol, torch.load(ROOT / INIT, map_location="cpu", weights_only=False)["state_dict"])
    pol = make_e2(p9, cfg.sim.a_max)
    if run in CONTINUED:
        pol.load_state_dict(torch.load(ROOT / CONTINUED[run], map_location="cpu", weights_only=False)["state_dict"])
    return pol


def make_opt(run, policy, cfg):
    if run in FINETUNED:
        return torch.optim.Adam(policy.parameters(), lr=cfg.train.lr)
    return torch.optim.AdamW(policy.parameters(), lr=cfg.train.lr, weight_decay=0.01)


def obstacle_contact_term(fl, sc, d_safe: float) -> torch.Tensor:
    """Per scene: sum over drones of max(0, d_safe - closest approach to any obstacle surface while alive)^2."""
    from swarm.obstacles import FAR, surface_distance
    ds = surface_distance(fl.pos[:, 1:], sc["obst"], sc["obst_mask"])               # [B, T, N]
    ds = torch.where(fl.alive[:, 1:], ds, torch.full_like(ds, FAR))
    return (torch.relu(d_safe - ds.amin(1)) ** 2).sum(-1)


def loss9e(fl, sc, cfg):
    loss, parts = loss10(fl, sc, cfg)
    w = getattr(cfg.phase9, "w_obst_contact", 0.0)
    if w:
        c = obstacle_contact_term(fl, sc, cfg.phase9.d_safe_obst).mean()
        loss = loss + w * c
        parts["obst_contact"] = c.item()
    return loss, parts


def _gen(rng_state, cfg):
    """Background worker: one training batch from the given generator state -> (batch, next state)."""
    rng = np.random.default_rng()
    rng.bit_generator.state = rng_state
    sc = dataset9.train_batch(rng, cfg, cfg.phase9)
    return sc, rng.bit_generator.state


def evaluate9e(policy, val, cfg, device, compiled, chunk: int = 100) -> dict:
    rows = []
    B = val["start"].shape[0]
    with torch.no_grad():
        for i in range(0, B, chunk):
            sc = dataset9.to_device({k: (v[i:i + chunk] if torch.is_tensor(v) else v) for k, v in val.items()}, device)
            fl = rollout9e(policy, sc, cfg.sim, cfg.phase9, noise=False, compiled=compiled)
            rows.append(metrics9(fl, sc, cfg.sim.dt, cfg.metrics, cfg.loss.d_min))
    return summarize9({k: np.concatenate([r[k] for r in rows]) for k in rows[0]}, cfg.metrics)


def score(v, cap):
    ok = v["contact"] <= cap + 1e-9 and v["obstacle_contact"] <= cap + 1e-9
    return (ok, v["coverage"], -(v["contact"] + v["obstacle_contact"]))


def train9e(run, cfg, seed, out_dir, resume):
    device = torch.device(cfg.train.device if cfg.train.device != "cuda" or torch.cuda.is_available() else "cpu")
    compiled = device.type == "cuda"
    print(f"run {run}  device {device}  compiled {compiled}", flush=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = make_policy(run, cfg).to(device)
    opt = make_opt(run, policy, cfg)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.train.iters, eta_min=cfg.train.lr_min)
    decay = math.exp(-cfg.train.decay_alpha * cfg.sim.dt)
    val = dataset9.load_or_build_val(cfg, cfg.phase9)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(run=run, init=INIT if run in FINETUNED else CONTINUED.get(run), w_obst_contact=cfg.phase9.w_obst_contact, a_max=cfg.sim.a_max, steps=cfg.sim.steps,
                data_version=cfg.phase9.data_version, hidden=[64, 64] if run in FINETUNED else cfg.phase9.hidden)
    log = dict(seed=seed, device=str(device), meta=meta, train=[], val=[])
    best, start, t0 = None, 0, time.time()
    if resume and (out_dir / "last.pt").exists():
        ck = torch.load(out_dir / "last.pt", map_location=device, weights_only=False)
        policy.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]; torch.set_rng_state(ck["torch_rng"].cpu())
        log, best, start = ck["log"], tuple(ck["best"]), ck["it"]
        t0 -= ck["elapsed"]
        print(f"resumed at it {start}", flush=True)
    cap = cfg.train.select_max_contact
    pool = ProcessPoolExecutor(1, mp_context=mp.get_context("spawn"))
    pending_state = rng.bit_generator.state            # generator state the in-flight batch starts from
    fut = pool.submit(_gen, pending_state, cfg)
    for it in range(start, cfg.train.iters + 1):
        if it % cfg.train.val_every == 0 and not (it == start and start > 0):
            tv = time.time()
            v = evaluate9e(policy, val, cfg, device, compiled)
            log["val"].append(dict(it=it, **v))
            s = score(v, cap)
            if best is None or s > best:
                best = s
                torch.save(dict(state_dict=policy.state_dict(), it=it, val=v, meta=meta), out_dir / "best.pt")
            print(f"it {it:5d}  val cov {v['coverage']:.3f}  formed {v['formed']:.2f}  contact {v['contact']:.3f}  "
                  f"obst contact {v['obstacle_contact']:.3f}  success {v['success']:.2f}  recovery {v['recovery']:.2f}s  "
                  f"(val {time.time() - tv:.0f}s, total {time.time() - t0:.0f}s)", flush=True)
            (out_dir / "log.json").write_text(json.dumps(log))
            if it % 1000 == 0:
                torch.save(dict(state_dict=policy.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                                rng=pending_state, torch_rng=torch.get_rng_state(), log=log, best=best,
                                it=it, elapsed=time.time() - t0), out_dir / "last.pt")
        if it == cfg.train.iters:
            break
        sc, pending_state = fut.result()
        fut = pool.submit(_gen, pending_state, cfg)
        sc = dataset9.to_device(sc, device)
        fl = rollout9e(policy, sc, cfg.sim, cfg.phase9, grad_decay=decay, compiled=compiled)
        loss, parts = loss9e(fl, sc, cfg)
        opt.zero_grad()
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.train.grad_clip).item()
        if math.isfinite(gnorm):
            opt.step()
        sched.step()
        log["train"].append(dict(it=it, loss=loss.item(), grad_norm=gnorm, **parts))
        if it % 50 == 0:
            oc = f"obst contact term {parts['obst_contact']:.4f}  " if "obst_contact" in parts else ""
            print(f"it {it:5d}  loss {loss.item():.4f}  shape {parts['shape']:.4f}  obstacle {parts['obstacle']:.5f}  {oc}"
                  f"grad {gnorm:.2e}  ({time.time() - t0:.0f}s)", flush=True)
    pool.shutdown(cancel_futures=True)
    torch.save(dict(state_dict=policy.state_dict(), it=it, meta=meta), out_dir / "final.pt")
    log["minutes"] = (time.time() - t0) / 60
    (out_dir / "log.json").write_text(json.dumps(log))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=list(RUNS), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    over = {**DEFAULTS, **RUNS[a.run]}
    for kv in a.set:
        k, v = kv.split("=", 1)
        over[k] = yaml.safe_load(v)
    train9e(a.run, load_config(**over), a.seed, ROOT / a.out, a.resume)
