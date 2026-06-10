#!/bin/bash
# SLURM: held-out test evaluation for baseline (mionic.enabled=false).
#
#   sbatch submit_test_baseline.slurm
#
# Auto-discovers Results/baseline/run_seed*/ and writes:
#   per-seed: test_curves_*.png, test_predictions_*.jsonl, ...
#   summary:  Results/baseline/test_overlay.png

#SBATCH --job-name=catGNN_test_base
#SBATCH --partition=GPUv100s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=250G
#SBATCH --time=12:00:00
#SBATCH --output=/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn/logs/catGNN_test_baseline_%j.out
#SBATCH --error=/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn/logs/catGNN_test_baseline_%j.err

source ~/.bashrc
conda activate /project/SCCC/Cong_lab/s441865/conda_envs/gnn

set -eo pipefail

REPO=/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn
cd "${REPO}"
mkdir -p logs

CONFIG="${CONFIG:-configs/baseline.yaml}"
RESULTS_ROOT="${RESULTS_ROOT:-Results/baseline}"

echo "================================================================"
echo "Arm         : baseline test"
echo "Partition   : GPUv100s"
echo "Config      : ${CONFIG}"
echo "Results dir : ${RESULTS_ROOT}"
echo "Started     : $(date)"
echo "================================================================"
export PYTHONUNBUFFERED=1

python -u test.py --config "${CONFIG}" --results_dir "${RESULTS_ROOT}"
