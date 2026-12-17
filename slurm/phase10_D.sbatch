#!/bin/bash
# Phase 10 run D (decided 2026-12-16): from scratch, k = 8 nearest drones + 8 nearest goals with present flags,
# swarm size uniform over 12-20 per batch, 0-4 drones knocked out at 1-6 s (shape redrawn for the survivors),
# contact term 10, 40k iterations, Adam 3e-3 -> 3e-4 cosine. Validation: data/val10_v1_200.pt (N = 16) every 100 its.
#   sbatch slurm/phase10_D.sbatch            (from the project root on the UMIACS class cluster)
# Resumable: resubmit to continue from last.pt (saved every 1000 iterations).
#SBATCH --job-name=phase10_D
#SBATCH --account=class
#SBATCH --partition=class
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm/logs/%x.out

set -euo pipefail
mkdir -p slurm/logs
echo "phase10 D on $(hostname), $(nvidia-smi -L)"
export PYTHONPATH=. OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
.venv/bin/python -m swarm.train10 --seed 0 --resume --out runs/phase10/D_k8_scratch/seed0 --k 8 --n-start 12 20 \
  --set train.device=cuda train.iters=40000 train.lr=0.003 train.lr_min=0.0003
