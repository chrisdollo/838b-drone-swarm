"""Phase 9 timing benchmark: seconds per training iteration and peak GPU memory for runs 1-4 and several batches.

    PYTHONPATH=. python scripts/bench_phase9.py --batches 32 64 128 --iters 5

Per configuration: warm-up iterations, then timed full iterations (scene generation, rollout, loss incl. Hungarian
matching, backward, optimizer step), with the time split by stage; plus one validation pass (200 scenes).
Writes docs/figures/phase9/bench.json.
"""

import argparse
import json
import math
import time

import numpy as np
import torch

from swarm import dataset9
from swarm.config import ROOT
from swarm.phase9 import loss9, make_policy9, rollout9
from swarm.train9 import WEIGHT_DECAY, config_from_args, evaluate9

RUNS = {
    "run1": [],
    "run2": ["phase9.k_neighbors=8", "phase9.k_goals=8"],
    "run3": ["phase9.k_neighbors=8", "phase9.k_goals=8", "phase9.flags=true", "phase9.dropout=true",
             "phase9.n_start=[12,20]"],
    "run4": ["phase9.flags=true", "phase9.dropout=true"],
}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def bench(name, sets, batch, iters, warmup, device):
    cfg = config_from_args(sets + [f"train.batch={batch}"], **{"train.device": str(device)})
    p9 = cfg.phase9
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    policy = make_policy9(p9, cfg.sim.a_max).to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.train.lr, weight_decay=WEIGHT_DECAY)
    decay = math.exp(-cfg.train.decay_alpha * cfg.sim.dt)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(warmup + iters):
        t0 = time.time()
        sc = dataset9.to_device(dataset9.train_batch(rng, cfg, p9), device)
        sync(); t1 = time.time()
        fl = rollout9(policy, sc, cfg.sim, p9, grad_decay=decay)
        sync(); t2 = time.time()
        loss, _ = loss9(fl, sc, cfg.loss, p9, cfg.sim.dt)
        sync(); t3 = time.time()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.train.grad_clip)
        opt.step()
        sync(); t4 = time.time()
        del fl, loss
        if i >= warmup:
            times.append([t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0])
    t = np.array(times).mean(0)
    mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else float("nan")
    return dict(run=name, batch=batch, data=t[0], rollout=t[1], loss=t[2], backward=t[3], total=t[4], peak_gb=mem,
                hours_25k=t[4] * 25000 / 3600)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, nargs="+", default=[32, 64, 128])
    ap.add_argument("--runs", nargs="+", default=list(RUNS))
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    device = torch.device(a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu")
    print("device", device, torch.cuda.get_device_name() if device.type == "cuda" else "", flush=True)
    rows = []
    for name in a.runs:
        for b in a.batches:
            try:
                r = bench(name, RUNS[name], b, a.iters, a.warmup, device)
            except torch.cuda.OutOfMemoryError:
                r = dict(run=name, batch=b, oom=True)
                torch.cuda.empty_cache()
            rows.append(r)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
            torch.cuda.empty_cache() if device.type == "cuda" else None
    # one validation pass (200 scenes, run 3 settings: the most expensive scenes)
    cfg = config_from_args(RUNS["run3"], **{"train.device": str(device)})
    pol = make_policy9(cfg.phase9, cfg.sim.a_max).to(device).eval()
    val = dataset9.load_or_build_val(cfg, cfg.phase9)
    t0 = time.time(); evaluate9(pol, val, cfg, device); tv = time.time() - t0
    print(f"validation pass (200 scenes): {tv:.1f}s", flush=True)
    out = ROOT / "docs" / "figures" / "phase9"
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench.json").write_text(json.dumps(dict(device=str(torch.cuda.get_device_name() if device.type == "cuda" else device),
                                                    rows=rows, val_seconds=tv), indent=1))
