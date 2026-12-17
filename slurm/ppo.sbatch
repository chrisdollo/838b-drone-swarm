#!/bin/bash
# Phase 3 PPO baseline (swarm/ppo.py), seed 0, until validation coverage plateaus or 6.4M flights (decided 2026-12-06).
#   sbatch slurm/ppo.sbatch            (from the project root on the UMIACS class cluster)
# Resumable: last.pt every 500 iterations (16,000 flights). Re-submit the same file to continue after the wall limit.
#SBATCH --job-name=ppo
#SBATCH --account=class
#SBATCH --partition=class
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=3-00:00:00                 # class QOS wall limit
#SBATCH --output=slurm/logs/%x_%j.out

set -euo pipefail
mkdir -p slurm/logs
echo "ppo on $(hostname), $(nvidia-smi -L)"
export PYTHONPATH=. OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
.venv/bin/python -m swarm.ppo --seed 0 --resume --out runs/phase3_ppo/seed0
