#!/bin/bash
# Phase 4 rerun (decided 2026-12-12): w_contact 10 from the Phase 2 policy, the full 10k iterations (lr 3e-4 -> 3e-5
# cosine), no early stopping, no ramp. best.pt = highest validation coverage among checks with contact <= 5%.
#   sbatch slurm/phase4_w10full.sbatch      (from the project root on the UMIACS class cluster)
#SBATCH --job-name=phase4_w10full
#SBATCH --account=class
#SBATCH --partition=class
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x.out

set -euo pipefail
mkdir -p slurm/logs
SET="train.device=cuda train.init=runs/phase2/seed0/best.pt train.iters=10000 train.lr=3.0e-4 train.lr_min=3.0e-5
     train.select=coverage_under_contact train.keep_checkpoints=true loss.w_contact=10"
echo "w10 full on $(hostname), $(nvidia-smi -L)"
echo "overrides: $SET"
export PYTHONPATH=. OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
.venv/bin/python -m swarm.train --seed 0 --resume --out runs/phase4/w10_full/seed0 --set $SET
