#!/bin/bash
# Train (3-class: catalytic + binding) then run held-out test for each seed.
# Based on submit_train_singlegpu.slurm + submit_test_singlegpu.slurm.
#

#SBATCH --job-name=catGNN_multilabel
#SBATCH --partition=GPUA100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=250G
#SBATCH --time=24:00:00
#SBATCH --output=/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn/logs/catGNN_multilabel_%j.out
#SBATCH --error=/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn/logs/catGNN_multilabel_%j.err

# ---- Environment ----------------------------------------------------------
source ~/.bashrc
conda activate /project/SCCC/Cong_lab/s441865/conda_envs/gnn

set -eo pipefail

# ---- Working directory ----------------------------------------------------
REPO_ROOT="${REPO_ROOT:-/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn}"
cd "${REPO_ROOT}"
mkdir -p logs

# ---- Configs --------------------------------------------------------------
# TRAIN_CONFIG: 3-class training (default.yaml: binding + catalytic)
# TEST_CONFIG:  held-out setB test (test.yaml overrides esm_layer=36 for test ESM)
# SEEDS:        space-separated list, must match cfg.training.seeds in TRAIN_CONFIG
# RESULTS_ROOT: parent of run_seed<seed>/ directories
#
# Examples:
#   sbatch multi_label.slurm
#   sbatch --export=TRAIN_CONFIG=configs/debug.yaml,SEEDS=42 multi_label.slurm
#   sbatch --export=TEST_CONFIG=configs/test.yaml,SEEDS="42 123 2026" multi_label.slurm
TRAIN_CONFIG="${TRAIN_CONFIG:-configs/default.yaml}"
TEST_CONFIG="${TEST_CONFIG:-configs/test.yaml}"
SEEDS="${SEEDS:-42 123 2026}"
RESULTS_ROOT="${RESULTS_ROOT:-Results/multi_label}"

echo "================================================================"
echo "Job started: $(date)"
echo "REPO_ROOT=${REPO_ROOT}"
echo "TRAIN_CONFIG=${TRAIN_CONFIG}"
echo "TEST_CONFIG=${TEST_CONFIG}"
echo "SEEDS=${SEEDS}"
echo "RESULTS_ROOT=${RESULTS_ROOT}"
echo "================================================================"
export PYTHONUNBUFFERED=1

# ---- 1) Train -------------------------------------------------------------
echo ""
echo "===== train.py  config=${TRAIN_CONFIG} ====="
python -u train.py --config "${TRAIN_CONFIG}"

# ---- 2) Test (all seeds + overlay curves) ---------------------------------
RUN_DIRS=()
for seed in ${SEEDS}; do
  run_dir="${RESULTS_ROOT}/run_seed${seed}"
  if [[ ! -d "${run_dir}" ]]; then
    echo "ERROR: missing directory ${run_dir} after training" >&2
    exit 1
  fi
  if ! compgen -G "${run_dir}/best_model_"*.pt > /dev/null; then
    echo "ERROR: no best_model_*.pt in ${run_dir}" >&2
    exit 1
  fi
  RUN_DIRS+=("${run_dir}")
done

echo ""
echo "===== test.py  seeds=${SEEDS}  results_dir=${RESULTS_ROOT} ====="
python -u test.py \
  --config "${TEST_CONFIG}" \
  --results_dir "${RESULTS_ROOT}" \
  --run_dirs "${RUN_DIRS[@]}"

echo ""
echo "================================================================"
echo "Train + test finished: $(date)"
echo "================================================================"
