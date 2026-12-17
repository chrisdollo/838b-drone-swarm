"""Phase 2 training: backpropagate the flight loss through the simulator into the shared policy.

    uv run python -m swarm.train --seed 0

Writes runs/phase2/seed<k>/{best.pt, log.json}. `best.pt` is the checkpoint with the highest
mean validation coverage (checked every val_every iterations), or with train.select = contact the one
with the fewest validation scenes with contact among those with coverage >= train.select_min_coverage.
Fine-tuning (Phase 4): train.init = a checkpoint to start from.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from swarm.config import ROOT, load_config
from swarm import dataset, dataset3d
from swarm.losses import flight_loss
from swarm.metrics import batch_metrics, summarize
from swarm.policy import controller, make_policy
from swarm.sim import initial_state, rollout


def run_policy(policy, scenes: dict, cfg, device) -> object:
    """Roll the policy out on one fixed batch (no gradients); returns the trajectory on CPU."""
    goals = scenes["goals"].to(device)
    with torch.no_grad():
        tr = rollout(initial_state(scenes["start"].to(device)), controller(policy, goals, cfg.policy), cfg.sim)
    return type(tr)(*(x.cpu() for x in tr))


def evaluate(policy, sets: dict[int, dict], cfg, device) -> dict:
    """Metrics per N and overall (mean over N) on a fixed set."""
    out = {}
    for n, scenes in sets.items():
        tr = run_policy(policy, scenes, cfg, device)
        out[n] = summarize(batch_metrics(tr.pos, scenes["goals"], cfg.sim.dt, cfg.metrics, cfg.loss.d_min),
                           getattr(cfg.metrics, "contact_radius", 0.10))
    out["mean"] = {k: float(np.nanmean([out[n][k] for n in sets])) for k in out[next(iter(sets))]}
    return out


def collision_weight(cfg, it: int) -> float:
    """Collision weight at iteration `it`: with train.collision_ramp = f > 0 it rises linearly from 0 to
    loss.w_collision over the first f * iters iterations, then stays there."""
    ramp = getattr(cfg.train, "collision_ramp", 0.0) * cfg.train.iters
    return cfg.loss.w_collision * (min(1.0, it / ramp) if ramp > 0 else 1.0)


def selection_score(cfg, v: dict) -> tuple:
    """Higher is better. select = coverage: validation coverage. select = contact (Phase 4): checks with
    coverage >= select_min_coverage first, then the fewest scenes with contact, then coverage.
    select = coverage_under_contact (Phase 4 rerun, 2026-12-12): checks with contact <= select_max_contact first,
    then the highest coverage, then the fewest scenes with contact."""
    m = v["mean"]
    sel = getattr(cfg.train, "select", "coverage")
    if sel == "contact":
        return (m["coverage"] >= cfg.train.select_min_coverage, -m["contact"], m["coverage"])
    if sel == "coverage_under_contact":
        return (m["contact"] <= cfg.train.select_max_contact + 1e-9, m["coverage"], -m["contact"])
    return (m["coverage"],)


def train(cfg, seed: int, out_dir: Path, log_every: int = 50, resume: bool = False) -> dict:
    """resume=True: save the full training state to out_dir/last.pt every 10 validation checks,
    and continue from it if it exists."""
    data = dataset3d if cfg.sim.dim == 3 else dataset          # Phase 7: 3D scenes
    if getattr(cfg.policy, "dim", 2) != cfg.sim.dim:
        raise ValueError(f"policy.dim {getattr(cfg.policy, 'dim', 2)} != sim.dim {cfg.sim.dim}")
    device = torch.device(cfg.train.device if (cfg.train.device != "mps" or torch.backends.mps.is_available()) else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = make_policy(cfg.policy, cfg.sim.a_max).to(device)
    init = getattr(cfg.train, "init", "")
    if init:                                                 # fine-tuning (Phase 4): start from a trained policy
        policy.load_state_dict(torch.load(ROOT / init, map_location=device, weights_only=False)["state_dict"])
        print(f"[seed {seed}] initialized from {init}", flush=True)
    opt =torch.optim.Adam(policy.parameters(), lr=cfg.train.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.train.iters, eta_min=cfg.train.lr_min)
    decay = math.exp(-cfg.train.decay_alpha * cfg.sim.dt)
    val = data.load_or_build("val", cfg)
    out_dir.mkdir(parents=True, exist_ok=True)

    log = dict(seed=seed, device=str(device), train=[], val=[], stopped_at=None)
    best, best_score, t0 = -1.0, None, time.time()          # best: coverage of best.pt; best_score: selection_score
    patience = getattr(cfg.train, "patience", 0)             # iterations without improvement before stopping (0 = off)
    min_delta = getattr(cfg.train, "min_delta", 0.0)         # an improvement must beat the reference by this much
    ref, ref_it = -1.0, 0                                    # early-stopping reference: last "real" improvement
    start = 0
    if resume and (out_dir / "last.pt").exists():           # pick up an interrupted run (e.g. a Colab disconnect)
        ck = torch.load(out_dir / "last.pt", map_location=device, weights_only=False)
        policy.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]; torch.set_rng_state(ck["torch_rng"].cpu())
        log, best, ref, ref_it, start = ck["log"], ck["best"], ck["ref"], ck["ref_it"], ck["it"]
        best_score = ck.get("best_score", (best,))
        t0 -= ck["elapsed"]
        print(f"[seed {seed}] resumed at it {start} (best {best:.3f})", flush=True)
    for it in range(start, cfg.train.iters + 1):
        if it % cfg.train.val_every == 0 and not (it == start and start > 0):   # resumed: this check is already logged
            policy.eval()
            v = evaluate(policy, val, cfg, device)
            policy.train()
            log["val"].append(dict(it=it, **{str(k): x for k, x in v.items()}))
            ck_val = dict(state_dict=policy.state_dict(), it=it, val=v, policy=vars(cfg.policy))
            score = selection_score(cfg, v)
            if (best_score is None or score > best_score) and it >= getattr(cfg.train, "best_after", 0):
                best, best_score = v["mean"]["coverage"], score
                torch.save(ck_val, out_dir / "best.pt")
            if getattr(cfg.train, "keep_checkpoints", False):
                (out_dir / "ckpts").mkdir(exist_ok=True)
                torch.save(ck_val, out_dir / "ckpts" / f"it{it}.pt")
            if v["mean"]["coverage"] > ref + min_delta:
                ref, ref_it = v["mean"]["coverage"], it
            print(f"[seed {seed}] it {it:5d}  val coverage {v['mean']['coverage']:.3f}  "
                  f"err {v['mean']['final_error']:.3f} m  coll {v['mean']['collisions']:.1f}  "
                  f"formed {v['mean']['formed']:.2f}  contact {v['mean']['contact']:.3f}  "
                  f"closest {v['mean']['closest_median']:.3f} m  best {best:.3f}  ({time.time() - t0:.0f}s)", flush=True)
            (out_dir / "log.json").write_text(json.dumps(log))
            if resume and it % (10 * cfg.train.val_every) == 0:  # full training state, to resume from
                torch.save(dict(state_dict=policy.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                                rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(), log=log, best=best,
                                best_score=best_score,
                                ref=ref, ref_it=ref_it, it=it, elapsed=time.time() - t0), out_dir / "last.pt")
            if patience and it - ref_it >= patience:
                log["stopped_at"] = it
                print(f"[seed {seed}] early stop at it {it}: no gain of {min_delta:.3f} since it {ref_it}", flush=True)
                break
        if it == cfg.train.iters:
            break

        batch = data.train_batch(rng, cfg)
        goals = batch["goals"].to(device)
        tr = rollout(initial_state(batch["start"].to(device)), controller(policy, goals, cfg.policy), cfg.sim,
                     grad_decay=decay, tbptt=getattr(cfg.train, "tbptt", 0))
        w_coll = collision_weight(cfg, it)
        loss, parts = flight_loss(tr, goals, cfg.loss, cfg.sim.dt, w_collision=w_coll)
        parts["w_collision"] = w_coll
        opt.zero_grad()
        loss.backward()
        clip = getattr(cfg.train, "grad_clip", 0.0)
        gnorm = (torch.nn.utils.clip_grad_norm_(policy.parameters(), clip) if clip else
                 torch.sqrt(sum((p.grad ** 2).sum() for p in policy.parameters()))).item()   # norm before clipping
        if math.isfinite(gnorm):                    # skip the update if the gradient blew up
            opt.step()
        sched.step()
        log["train"].append(dict(it=it, loss=loss.item(), grad_norm=gnorm, n=batch["n"], family=batch["family"][0], **parts))
        if it % log_every == 0:
            print(f"[seed {seed}] it {it:5d}  loss {loss.item():.4f}  shape {parts['shape']:.4f}  "
                  f"grad {gnorm:.2e}  N={batch['n']:2d} {batch['family'][0]}", flush=True)

    torch.save(dict(state_dict=policy.state_dict(), it=it, policy=vars(cfg.policy)), out_dir / "final.pt")
    log["best_val_coverage"] = best
    log["minutes"] = (time.time() - t0) / 60
    (out_dir / "log.json").write_text(json.dumps(log))
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true", help="checkpoint every 10 checks to last.pt; continue from it if present")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. loss.w_acc=0 train.decay_alpha=0")
    a = ap.parse_args()
    over = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        over[k] = yaml.safe_load(v)                  # numbers, strings and lists, e.g. data.val_ns=[12]
    if a.iters is not None:
        over["train.iters"] = a.iters
    if a.device is not None:
        over["train.device"] = a.device
    cfg = load_config(**over)
    train(cfg, a.seed, Path(a.out) if a.out else ROOT / "runs" / "phase2" / f"seed{a.seed}", resume=a.resume)
