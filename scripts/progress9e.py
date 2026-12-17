"""Progress table for Phase 9 runs E1 / E2: one row per 1500 iterations from <run>/log.json (validation, N = 16,
obstacles, 0-4 knock-outs). * marks the check best.pt currently holds.

    python scripts/progress9e.py [runs/phase9/E1/seed0] [--every 1500]
Writes <run>/progress.txt and prints it.
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default="runs/phase9/E1/seed0")
    ap.add_argument("--every", type=int, default=1500)
    a = ap.parse_args()
    run = Path(a.run)
    log = json.loads((run / "log.json").read_text())
    val = log["val"]
    key = lambda v: (v["contact"] <= 0.05 + 1e-9 and v["obstacle_contact"] <= 0.05 + 1e-9, v["coverage"],
                     -(v["contact"] + v["obstacle_contact"]))
    best = max(val, key=key)["it"]
    train = {r["it"]: r for r in log["train"]}
    rows = [v for v in val if v["it"] % a.every == 0 or v["it"] == best or v is val[-1]]
    head = (f"{'it':>6} {'coverage':>9} {'formed':>7} {'contact':>8} {'obst contact':>13} {'success':>8} "
            f"{'closest obst':>13} {'recovery':>9} {'path eff':>9} {'train loss':>11}")
    run_name = log.get("meta", {}).get("run", "E1")
    desc = {"E1": "B + depth branch; it 0 = B_scratch unchanged", "E2": "Back to Newton CNN + GRU from scratch",
            "E3": "E1 + obstacle contact term (0.15 m, weight 10)",
            "E3b": "E1 + obstacle contact term (0.15 m, weight 1)",
            "E2b": "E2 continued from final.pt (it 25000), 3e-4 -> 1e-5, 15k more; it 0 here = E2 it 25000"}[run_name]
    lines = [f"Phase 9 {run_name} ({desc}): validation, 200 scenes, N = 16, obstacles (v2), 0-4 knock-outs, 10 s",
             "* = check held by best.pt (highest coverage with drone and obstacle contact both <= 5%)", "",
             head, "-" * len(head)]
    for v in rows:
        tl = sum(train[i]["loss"] for i in range(max(0, v["it"] - 50), v["it"]) if i in train)
        n = sum(1 for i in range(max(0, v["it"] - 50), v["it"]) if i in train)
        tl = f"{tl / n:.4f}" if n else "-"
        lines.append(f"{v['it']:>6} {v['coverage']:>9.1%} {v['formed']:>7.0%} {v['contact']:>8.1%} "
                     f"{v['obstacle_contact']:>13.1%} {v['success']:>8.0%} {v['closest_obstacle_median']:>13.3f} "
                     f"{v['recovery']:>8.2f}s {v['path_eff']:>9.2f} {tl:>11}{' *' if v['it'] == best else ''}")
    txt = "\n".join(lines) + "\n"
    (run / "progress.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
