#!/bin/bash
#SBATCH --job-name=c0_variants_probe
#SBATCH --partition=GPUv100s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --chdir=/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn
#SBATCH --output=Results/epoch_c0_variants/logs/probe_%j.log
#SBATCH --error=Results/epoch_c0_variants/logs/probe_%j.log
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=/project/SCCC/Cong_lab/s441865/conda_envs/gnn/bin/python
for VARIANT in rank split_bind1 split_bind025; do
    "$PY" -u scripts/probe_post_bilstm_gpu.py --config "configs/epoch_c0_${VARIANT}.yaml"
done
