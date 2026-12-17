#!/bin/bash
# Phase 9 runs E1 and E2 (decided 2026-12-16), one RTX A5000 each. Settings: swarm/train9e.py (DEFAULTS, RUNS).
#   task 0  E1  B_scratch + zero-initialised depth branch, fine-tuned, 15k iterations
#   task 1  E2  Back to Newton CNN + GRU from scratch, 25k iterations
#   task 2  E3  E1 + obstacle contact term (0.15 m, weight 10); added 2026-12-16, submitted with --array=2; cancelled
#   task 3  E3b E3 with obstacle contact weight 1; submitted with --array=3
# Obstacles (v2) + 0-4 knock-outs, 10 s flights, a_max 2. Compiled rollout, scenes generated in a background process.
#   sbatch slurm/phase9_E.sbatch             (from the project root on the UMIACS class cluster)
# Resumable: resubmit (or sbatch --array=<task>) to continue from last.pt (saved every 1000 iterations).
#SBATCH --job-name=phase9_E
#SBATCH --account=class
#SBATCH --partition=class
#SBATCH --qos=default
#SBATCH --array=0-1
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm/logs/%x_%a.out
#SBATCH --open-mode=append

set -euo pipefail
mkdir -p slurm/logs
RUNS=(E1 E2 E3 E3b E2b); RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}
echo "phase9 $RUN on $(hostname), $(nvidia-smi -L), $(date)"
export PYTHONPATH=. OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
.venv/bin/python -m swarm.train9e --run $RUN --seed 0 --resume --out runs/phase9/$RUN/seed0
