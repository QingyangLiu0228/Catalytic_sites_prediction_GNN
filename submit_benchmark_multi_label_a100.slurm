#!/bin/bash
# Protein-level enzyme vs non-enzyme benchmark (multi_label, 3 seeds).
# Uses explicit checkpoints from configs/benchmark_checkpoint.yaml.
#
#   sbatch submit_benchmark_multi_label_a100.slurm
#
# Override at submit time, e.g.:
#   sbatch --export=CONFIG=configs/debug_benchmark.yaml submit_benchmark_multi_label_a100.slurm

#SBATCH --job-name=catGNN_bench_ml
#SBATCH --partition=GPUA100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=250G
#SBATCH --time=24:00:00
#SBATCH --output=/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn/logs/catGNN_bench_ml_%j.out
#SBATCH --error=/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn/logs/catGNN_bench_ml_%j.err

# ---- Environment ----------------------------------------------------------
source ~/.bashrc
conda activate /project/SCCC/Cong_lab/s441865/conda_envs/gnn

set -eo pipefail

# ---- Working directory ----------------------------------------------------
REPO_ROOT="${REPO_ROOT:-/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn}"
cd "${REPO_ROOT}"
mkdir -p logs

# ---- Config / paths -------------------------------------------------------
CONFIG="${CONFIG:-configs/benchmark_checkpoint.yaml}"
RESULTS_ROOT="${RESULTS_ROOT:-Results/multi_label}"

# Default checkpoints (match configs/benchmark_checkpoint.yaml).
# Override with CHECKPOINTS="path1 path2 path3" if needed.
CKPT42="${CKPT42:-Results/multi_label/run_seed42/best_model_20260616_140503.pt}"
CKPT123="${CKPT123:-Results/multi_label/run_seed123/best_model_20260616_143529.pt}"
CKPT2026="${CKPT2026:-Results/multi_label/run_seed2026/best_model_20260616_150504.pt}"

RUN_DIRS=(
  "${RESULTS_ROOT}/run_seed42"
  "${RESULTS_ROOT}/run_seed123"
  "${RESULTS_ROOT}/run_seed2026"
)
CHECKPOINTS=(${CHECKPOINTS:-${CKPT42} ${CKPT123} ${CKPT2026}})

echo "================================================================"
echo "Job started: $(date)"
echo "REPO_ROOT=${REPO_ROOT}"
echo "CONFIG=${CONFIG}"
echo "RESULTS_ROOT=${RESULTS_ROOT}"
echo "RUN_DIRS=${RUN_DIRS[*]}"
echo "CHECKPOINTS=${CHECKPOINTS[*]}"
echo "================================================================"
export PYTHONUNBUFFERED=1

for ckpt in "${CHECKPOINTS[@]}"; do
  if [[ ! -f "${ckpt}" ]]; then
    echo "ERROR: checkpoint not found: ${ckpt}" >&2
    exit 1
  fi
done

python -u benchmark_enzyme_nonenzyme.py \
  --config "${CONFIG}" \
  --results_dir "${RESULTS_ROOT}" \
  --run_dirs "${RUN_DIRS[@]}" \
  --checkpoints "${CHECKPOINTS[@]}"

echo ""
echo "================================================================"
echo "Benchmark finished: $(date)"
echo "Summary: ${RESULTS_ROOT}/benchmark_enzyme_nonenzyme_summary_<stamp>.json"
echo "Overlay: ${RESULTS_ROOT}/benchmark_enzyme_nonenzyme_overlay_<stamp>.png"
echo "================================================================"
