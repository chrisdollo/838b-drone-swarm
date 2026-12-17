"""Progress table of a Phase 10 run: validation every 1000 iterations -> <run>/progress.txt.

    uv run python scripts/progress10.py runs/phase10/C_finetune/seed0 [--every 1000]

Metrics from <run>/log.json (validation set: 200 scenes, knock-outs 0-4), wall time from <run>/train.out.
"*" marks the check best.pt currently holds (highest coverage with contact <= 5%).
"""

import argparse
import json
import math
import re
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--every", type=int, default=1000)
    a = ap.parse_args()
    run = Path(a.run)
    log = json.loads((run / "log.json").read_text())
    secs = {int(m.group(1)): int(m.group(2)) for m in
            re.finditer(r"it\s+(\d+)\s+val.*\((\d+)s\)", (run / "train.out").read_text())}
    val = log["val"]
    best = max(val, key=lambda v: (v["contact"] <= 0.05 + 1e-9, v["coverage"], -v["contact"]))
    fmt = lambda x, f: "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, f)
    head = (f"{'iter':>6} {'coverage':>9} {'formed':>7} {'ttf(s)':>7} {'contact':>8} {'closest(m)':>11} "
            f"{'collisions':>11} {'recovery(s)':>12} {'elapsed':>8}")
    lines = [f"Phase 10 {run.parent.name}: validation (200 scenes, N = 16, knock-outs 0-4 at 1-6 s, 10 s flights)",
             f"* = check held by best.pt (highest coverage with contact <= 5%); now it {best['it']}", "", head,
             "-" * len(head)]
    for v in val:
        if v["it"] % a.every and v["it"] != best["it"]:
            continue
        t = secs.get(v["it"])
        el = f"{t // 3600}h{t % 3600 // 60:02d}m" if t is not None else "-"
        mark = "*" if v["it"] == best["it"] else " "
        lines.append(f"{v['it']:>5}{mark} {v['coverage']:>9.1%} {v['formed']:>7.0%} {fmt(v['time_to_form'], '.2f'):>7} "
                     f"{v['contact']:>8.1%} {v['closest_median']:>11.3f} {v['collisions']:>11.2f} "
                     f"{fmt(v['recovery'], '.2f'):>12} {el:>8}")
    (run / "progress.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
