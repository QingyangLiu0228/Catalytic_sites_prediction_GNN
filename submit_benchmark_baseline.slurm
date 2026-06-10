#!/bin/bash
# SLURM: enzyme vs non-enzyme protein-level benchmark for baseline.
#
#   sbatch submit_benchmark_baseline.slurm
#
# Auto-discovers Results/baseline/run_seed*/ and writes:
#   per-seed: bench_enzyme_*.csv, bench_nonenzyme_*.csv, bench_*_curves_*.png
#   summary:  Results/baseline/benchmark_enzyme_nonenzyme_summary.json
#             Results/baseline/benchmark_enzyme_nonenzyme_overlay.png

#SBATCH --job-name=catGNN_bench_base
#SBATCH --partition=GPU4v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=250G
#SBATCH --time=12:00:00
#SBATCH --output=/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn/logs/catGNN_bench_baseline_%j.out
#SBATCH --error=/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn/logs/catGNN_bench_baseline_%j.err

source ~/.bashrc
conda activate /project/SCCC/Cong_lab/s441865/conda_envs/gnn

set -eo pipefail

REPO=/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn
cd "${REPO}"
mkdir -p logs

CONFIG="${CONFIG:-configs/baseline.yaml}"
RESULTS_ROOT="${RESULTS_ROOT:-Results/baseline}"

echo "================================================================"
echo "Arm         : baseline benchmark (enzyme vs non-enzyme)"
echo "Partition   : GPU4v100"
echo "Config      : ${CONFIG}"
echo "Results dir : ${RESULTS_ROOT}"
echo "Started     : $(date)"
echo "================================================================"
export PYTHONUNBUFFERED=1

python -u benchmark_enzyme_nonenzyme.py --config "${CONFIG}" --results_dir "${RESULTS_ROOT}"
