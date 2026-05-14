#!/bin/bash
#SBATCH --job-name=catGNN_test
#SBATCH --partition=RTX8000
# T4 nodes on hgd-aug show Gres=(null); --gres=gpu:1 breaks scheduling.
# #SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=250G
# One job runs test for all seeds sequentially; bump if timeouts (graph build ×3).
#SBATCH --time=12:00:00
# Stdout/stderr paths are absolute so logs land in repo logs/ regardless of sbatch cwd.
#SBATCH --output=/data/data3/conglab/s441865/code/Catalytic_site_prediction_setA_gnn/logs/catGNN_test_%j.out
#SBATCH --error=/data/data3/conglab/s441865/code/Catalytic_site_prediction_setA_gnn/logs/catGNN_test_%j.err

# Non-interactive: do NOT `set -u` before ~/.bashrc — /etc/bashrc uses $PS1 and
# will error with "PS1: unbound variable".

# ---- Environment ----------------------------------------------------------
source ~/.bashrc
conda activate GNN

# Fail fast once env is loaded (omit -u: conda/third-party snippets often OK with unset vars)
set -eo pipefail

# ---- Working directory ----------------------------------------------------
cd /data/data3/conglab/s441865/code/Catalytic_site_prediction_setA_gnn
mkdir -p logs

# ---- Defaults: all three training seeds in one job ------------------------
# CONFIG: merged on top of default.yaml (use test.yaml for held-out setB_test paths)
# SEEDS:  space-separated list, e.g. "42" for a single seed
# RESULTS_ROOT: parent of run_seed<seed>/ (each run_dir = ${RESULTS_ROOT}/run_seed${seed})
#
# Examples:
#   sbatch submit_test_singlegpu.slurm
#   sbatch --export=CONFIG=configs/test.yaml,SEEDS="42 123 2026" submit_test_singlegpu.slurm
#   sbatch --export=CONFIG=configs/test.yaml,SEEDS=42 submit_test_singlegpu.slurm
CONFIG="${CONFIG:-configs/test.yaml}"
SEEDS="${SEEDS:-42 123 2026}"
RESULTS_ROOT="${RESULTS_ROOT:-Results}"

echo "================================================================"
echo "Job started: $(date)"
echo "CONFIG=${CONFIG}"
echo "SEEDS=${SEEDS}"
echo "RESULTS_ROOT=${RESULTS_ROOT}"
echo "================================================================"
export PYTHONUNBUFFERED=1

for seed in ${SEEDS}; do
  run_dir="${RESULTS_ROOT}/run_seed${seed}"
  echo ""
  echo "===== test.py  seed=${seed}  run_dir=${run_dir} ====="
  if [[ ! -d "${run_dir}" ]]; then
    echo "ERROR: missing directory ${run_dir}" >&2
    exit 1
  fi
  python -u test.py --config "${CONFIG}" --run_dir "${run_dir}"
done

echo ""
echo "================================================================"
echo "All seeds finished: $(date)"
echo "================================================================"
