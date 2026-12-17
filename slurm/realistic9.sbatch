#!/bin/bash
#SBATCH --job-name=realistic9
#SBATCH --account=class
#SBATCH --partition=class
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/%x.out
cd /fs/class-projects/fall2026/cmsc838b/cdollo/drone-swarm
PYTHONPATH=. .venv/bin/python scripts/eval_realistic9.py
