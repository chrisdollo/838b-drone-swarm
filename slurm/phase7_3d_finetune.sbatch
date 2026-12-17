#!/bin/bash
# Phase 7, 3D, method A stage 2 (decided 2026-12-12): the Phase 4 w10 fine-tune on top of A_base's best.pt:
# 10k iterations, lr 3e-4 -> 3e-5 cosine, w_contact 10; best.pt = highest val coverage among checks with contact <= 5%.
#   sbatch --dependency=afterok:<phase7_3d job id>_0 slurm/phase7_3d_finetune.sbatch
#SBATCH --job-name=phase7_3d_ft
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
SET="sim.dim=3 policy.dim=3 train.device=cuda train.keep_checkpoints=true train.init=runs/phase7/A_base/seed0/best.pt
     train.iters=10000 train.lr=3.0e-4 train.lr_min=3.0e-5 train.select=coverage_under_contact loss.w_contact=10"
echo "A_finetune on $(hostname), $(nvidia-smi -L)"
echo "overrides: $SET"
export PYTHONPATH=. OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
.venv/bin/python -m swarm.train --seed 0 --resume --out runs/phase7/A_finetune/seed0 --set $SET
