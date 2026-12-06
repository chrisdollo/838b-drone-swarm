"""Compare the five 10 s training runs (started 2026-12-05) every 500 iterations: validation coverage and collisions.

    uv run python scripts/watcher.py                 # write watcher.txt once
    uv run python scripts/watcher.py --every 600     # rewrite it every 10 minutes until all runs reach 40k

Reads the Mac run's log directly and the four cluster logs over ssh (host `nexus`, reusing the open session;
if ssh fails, the cluster columns keep their last known values).
"""

import argparse
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "watcher.txt"
REMOTE = "/fs/class-projects/fall2026/cmsc838b/cdollo/drone-swarm/slurm/logs"
ITERS, STEP = 40000, 500
# (column label, description, source): source is a local path or the cluster array task id
# cluster runs were stopped 2026-12-06 and their logs copied to runs/10s/slurm_logs/; weight 100 resumed on the Mac
RUNS = [
    ("full", "A3-7 full view, 10 s (stopped 27.2k)", ROOT / "runs/10s/full/seed0/train.out"),
    ("coll100", "A3-4 weight 100 (Mac, clip 1.0 from 18k)", ROOT / "runs/10s/full_coll100/seed0/train.out"),
    ("barrier", "A3-5 barrier (stopped 18k)", ROOT / "runs/10s/slurm_logs/swarm10s_2.out"),
    ("ramp", "A3-6 ramp 0 -> 100 (stopped 17.7k)", ROOT / "runs/10s/slurm_logs/swarm10s_3.out"),
    ("radius1m", "A3-3 sensing radius 1 m (stopped 16.1k)", ROOT / "runs/10s/slurm_logs/swarm10s_0.out"),
]
LINE = re.compile(r"it\s+(\d+)\s+val coverage ([\d.]+)\s+err ([\d.]+) m\s+coll ([\d.]+)\s+formed ([\d.]+)\s+best (-?[\d.]+)")
_cache: dict[int, str] = {}


def remote_logs() -> dict[int, str]:
    """Validation lines of every cluster task, one ssh call."""
    cmd = f"for i in 0 1 2 3; do echo @@$i; grep 'val coverage' {REMOTE}/swarm10s_$i.out; done"
    try:
        out = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "nexus", cmd],
                             capture_output=True, text=True, timeout=60).stdout
    except subprocess.TimeoutExpired:
        return _cache
    for block in out.split("@@")[1:]:
        tid, _, body = block.partition("\n")
        _cache[int(tid)] = body
    return _cache


def parse(text: str) -> dict[int, tuple]:
    return {int(m[1]): tuple(float(x) for x in m.groups()[1:]) for m in LINE.finditer(text)}


def render() -> tuple[str, bool]:
    rem = remote_logs()
    data = [parse(src.read_text() if isinstance(src, Path) and src.exists() else rem.get(src, "")) for *_, src in RUNS]
    W = 15
    lines = [f"WATCHER: 10 s training runs, validation (200 scenes, coverage at 10 s), updated "
             f"{datetime.now():%Y-%m-%d %H:%M}",
             "cov = validation coverage; coll = collision pair-steps (< 0.15 m) per scene over 10 s; "
             "every 500 iterations", ""]
    for (name, desc, _), d in zip(RUNS, data):
        last = max(d) if d else None
        best = max(d.items(), key=lambda kv: kv[1][0]) if d else None
        status = (f"it {last:>5} / {ITERS}, best cov {best[1][0]:.1%} at it {best[0]} (coll {best[1][2]:.0f})"
                  if d else "no data yet")
        lines.append(f"  {name:9s} {desc:40s} {status}")
    lines += ["", f"{'iter':>6} |" + "|".join(f"{n:^{W}}" for n, *_ in RUNS),
              f"{'':>6} |" + "|".join(f"{'cov    coll':^{W}}" for _ in RUNS), "-" * (8 + (W + 1) * len(RUNS))]
    top = max((max(d) for d in data if d), default=0)
    for it in range(0, top + 1, STEP):
        cells = [f"{d[it][0]:6.1%} {d[it][2]:6.0f}" if it in d else "" for d in data]
        lines.append(f"{it:>6} |" + "|".join(f"{c:^{W}}" for c in cells))
    done = all(d and max(d) >= ITERS for (name, *_), d in zip(RUNS, data) if name == "coll100")   # the only live run
    return "\n".join(lines) + "\n", done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=0, help="seconds between rewrites (0 = once)")
    a = ap.parse_args()
    while True:
        text, done = render()
        OUT.write_text(text)
        if not a.every or done:
            break
        time.sleep(a.every)
