"""Depth render: eager vs torch.compile (same inputs, noise off), batch 32 x 16 drones, 12 obstacle slots."""
import time, numpy as np, torch
from swarm import dataset9
from swarm.config import load_config
from swarm.phase9 import camera_dirs, initial_yaw, render_depth
from swarm.train9e import DEFAULTS
dev = torch.device("cuda")
cfg = load_config(**DEFAULTS); p9 = cfg.phase9
sc = dataset9.to_device(dataset9.train_batch(np.random.default_rng(0), cfg, p9), dev)
pos = sc["start"]; yaw = initial_yaw(pos, sc["goals"]); dirs = camera_dirs(p9, dev)
alive = torch.ones(pos.shape[:2], dtype=torch.bool, device=dev)
args = (pos, yaw, alive, sc["obst"], sc["obst_mask"], dirs, p9, False)
def bench(f, n=50):
    for _ in range(3): f(*args)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n): f(*args)
    torch.cuda.synchronize(); return (time.time() - t) / n * 1000
e = bench(render_depth)
for mode in ["default", "max-autotune-no-cudagraphs"]:
    c = torch.compile(render_depth, mode=mode, dynamic=False)
    t0 = time.time(); c(*args); torch.cuda.synchronize(); ct = time.time() - t0
    ms = bench(c)
    diff = (c(*args) - render_depth(*args)).abs().max().item()
    print(f"compile {mode}: {ms:.2f} ms/step (eager {e:.2f}), x{e / ms:.1f}, compile time {ct:.0f}s, max diff {diff:.2e}")
