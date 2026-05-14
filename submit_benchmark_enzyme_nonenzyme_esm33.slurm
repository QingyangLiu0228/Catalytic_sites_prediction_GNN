#!/bin/bash
# SLURM: protein-level enzyme vs non-enzyme benchmark using the three
# layer-33 checkpoints (stems 20260429_204352 / 220108 / 232033).
#
#   sbatch submit_benchmark_enzyme_nonenzyme_esm33.slurm

#SBATCH --job-name=catGNN_bench_esm33
#SBATCH --partition=RTX8000
# #SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=250G
#SBATCH --time=12:00:00
#SBATCH --output=/data/data3/conglab/s441865/code/Catalytic_site_prediction_setA_gnn/logs/catGNN_bench_esm33_%j.out
#SBATCH --error=/data/data3/conglab/s441865/code/Catalytic_site_prediction_setA_gnn/logs/catGNN_bench_esm33_%j.err

# Do not use `set -u` before sourcing bashrc: /etc/bashrc touches PS1 and fails under nounset.
source ~/.bashrc
conda activate GNN

set -euo pipefail

REPO=/data/data3/conglab/s441865/code/Catalytic_site_prediction_setA_gnn
cd "${REPO}"
mkdir -p logs

export PYTHONUNBUFFERED=1

CMD=( python -u benchmark_enzyme_nonenzyme.py
  --config Results/run_seed42/config_20260429_204352.yaml
  --run_dirs Results/run_seed42 Results/run_seed123 Results/run_seed2026
  --checkpoints
    Results/run_seed42/best_model_20260429_204352.pt
    Results/run_seed123/best_model_20260429_220108.pt
    Results/run_seed2026/best_model_20260429_232033.pt
)

echo "Running: ${CMD[*]}"
"${CMD[@]}"
