#!/bin/bash
# Phase 9 timing benchmark (2026-12-16): s/iteration and peak memory for runs 1-4 at batch 32 and 64 (10 s flights) on one A5000.
#   sbatch slurm/phase9_bench.sbatch            (from the project root on the UMIACS class cluster)
#SBATCH --job-name=phase9_bench
#SBATCH --account=class
#SBATCH --partition=class
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/logs/%x_%j.out

set -euo pipefail
mkdir -p slurm/logs
echo "$(hostname), $(nvidia-smi -L)"
export PYTHONPATH=. OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
.venv/bin/python scripts/bench_phase9.py --batches 32 64 --iters 5 --warmup 2
