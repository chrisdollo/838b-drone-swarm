#!/bin/bash
# Five N = 16 policies on 10 s flights (200 steps), seed 0, 40k iterations, one GPU each (decided 2026-12-05).
#   sbatch slurm/train_10s.sbatch          (from the project root on the UMIACS class cluster)
#SBATCH --job-name=swarm10s
#SBATCH --account=class
#SBATCH --partition=class
#SBATCH --qos=default
#SBATCH --array=0-3                       # class QOS: at most 4 GPUs per user; task 4 runs on the Mac (see below)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1-12:00:00
#SBATCH --output=slurm/logs/%x_%a.out

set -euo pipefail
COMMON="sim.steps=200 train.device=cuda"
FULL="policy.k_neighbors=15"
case $SLURM_ARRAY_TASK_ID in
  0) NAME=radius1m;      SET="policy.k_neighbors=15 policy.sense_radius=1.0" ;;              # sees drones + goals within 1 m, loss as run 2
  1) NAME=full_coll100;  SET="$FULL loss.w_collision=100.0" ;;                                # squared penalty, weight 10 -> 100
  2) NAME=full_barrier;  SET="$FULL loss.collision=inverse loss.w_collision=0.1" ;;           # (1/d - 1/d_min)^2 barrier
  3) NAME=full_ramp100;  SET="$FULL loss.w_collision=100.0 train.collision_ramp=0.5 train.best_after=20000" ;;  # 0 -> 100 over 20k iters
  4) NAME=full;          SET="$FULL" ;;                                                       # run 2 again, at 10 s
     # trained on the Mac (CPU) instead, 2026-12-05:
     # uv run python -m swarm.train --seed 0 --resume --out runs/10s/full/seed0 --set sim.steps=200 policy.k_neighbors=15
esac

echo "task $SLURM_ARRAY_TASK_ID: $NAME on $(hostname), $(nvidia-smi -L)"
echo "overrides: $COMMON $SET"
export PYTHONPATH=. OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
.venv/bin/python -m swarm.train --seed 0 --resume --out runs/10s/$NAME/seed0 --set $COMMON $SET
