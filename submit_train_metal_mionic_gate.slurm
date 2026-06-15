#!/bin/bash
# SLURM: GNN + frozen M-Ionic metal features (M-Ionic enabled).
#
#   sbatch submit_train_metal_mionic.slurm
#
# Config: configs/metal_mionic.yaml  ->  Results/metal_mionic/run_seed<seed>/
# On hgd-aug, RTX8000/T4 nodes currently show Gres=(null) in Slurm, so
#   #SBATCH --gres=gpu:1
# causes: "Requested node configuration is not available."
# Re-enable the line only after the cluster registers GPUs (GresTypes / GRES on nodes).

#SBATCH --job-name=catGNN_mionic
#SBATCH --partition=GPU4v100
# #SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=250G
#SBATCH --time=24:00:00
#SBATCH --output=/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn/logs/catGNN_mionic_gate_%j.out
#SBATCH --error=/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn/logs/catGNN_mionic_gate_%j.err

source ~/.bashrc
conda activate /project/SCCC/Cong_lab/s441865/conda_envs/gnn

REPO=/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn
cd "${REPO}"
mkdir -p logs

CONFIG="${CONFIG:-configs/metal_mionic.yaml}"

echo "================================================================"
echo "Arm        : metal_mionic (mionic.enabled=true)"
echo "Config     : ${CONFIG}"
echo "Results    : Results/metal_mionic/"
echo "Started    : $(date)"
echo "================================================================"
export PYTHONUNBUFFERED=1
python -u train.py --config "${CONFIG}"
