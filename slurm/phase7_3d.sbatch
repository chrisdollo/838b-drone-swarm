#!/bin/bash
# Phase 7, 3D (decided 2026-12-12): N = 16 drones in 3D, 40k iterations each, one GPU each.
#   task 0  A_base     the Phase 2 recipe in 3D (collision weight 100, no contact term); best.pt = highest val coverage
#   task 1  B_scratch  from scratch with the Phase 4 contact term (w_contact 10) on from the start;
#                      best.pt = highest val coverage among checks with contact <= 5%
# Then slurm/phase7_3d_finetune.sbatch fine-tunes A_base (submitted with --dependency=afterok on task 0).
#   sbatch slurm/phase7_3d.sbatch            (from the project root on the UMIACS class cluster)
#SBATCH --job-name=phase7_3d
#SBATCH --account=class
#SBATCH --partition=class
#SBATCH --qos=default
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm/logs/%x_%a.out

set -euo pipefail
mkdir -p slurm/logs
COMMON="sim.dim=3 policy.dim=3 train.device=cuda train.keep_checkpoints=true"
case $SLURM_ARRAY_TASK_ID in
  0) NAME=A_base;    SET="$COMMON" ;;
  1) NAME=B_scratch; SET="$COMMON loss.w_contact=10 train.select=coverage_under_contact" ;;
esac
echo "task $SLURM_ARRAY_TASK_ID: $NAME on $(hostname), $(nvidia-smi -L)"
echo "overrides: $SET"
export PYTHONPATH=. OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
.venv/bin/python -m swarm.train --seed 0 --resume --out runs/phase7/$NAME/seed0 --set $SET
