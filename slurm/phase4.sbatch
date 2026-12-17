#!/bin/bash
# Phase 4: fine-tune the Phase 2 policy with the closest-approach term, w_contact 10 / 30 / 100 (decided 2026-12-11).
#   sbatch slurm/phase4.sbatch          (from the project root on the UMIACS class cluster)
# Needs runs/phase2/seed0/best.pt on the cluster (rsync excludes runs/: copy it over first).
# 10k iterations, lr 3e-4 -> 3e-5 cosine, d_safe 0.12 m; best.pt = fewest validation scenes with contact
# among checks with coverage >= 98.6%; every check also kept in ckpts/.
#SBATCH --job-name=phase4
#SBATCH --account=class
#SBATCH --partition=class
#SBATCH --qos=default
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x_%a.out

set -euo pipefail
mkdir -p slurm/logs
WEIGHTS=(10 30 100)
W=${WEIGHTS[$SLURM_ARRAY_TASK_ID]}
SET="train.device=cuda train.init=runs/phase2/seed0/best.pt train.iters=10000 train.lr=3.0e-4 train.lr_min=3.0e-5
     train.select=contact train.keep_checkpoints=true loss.w_contact=$W"

echo "task $SLURM_ARRAY_TASK_ID: w_contact $W on $(hostname), $(nvidia-smi -L)"
echo "overrides: $SET"
export PYTHONPATH=. OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
.venv/bin/python -m swarm.train --seed 0 --resume --out runs/phase4/w$W/seed0 --set $SET
