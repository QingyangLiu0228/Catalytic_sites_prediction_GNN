#!/bin/bash
# On hgd-aug, RTX8000/T4 nodes currently show Gres=(null) in Slurm, so
#   #SBATCH --gres=gpu:1
# causes: "Requested node configuration is not available."
# Re-enable the line only after the cluster registers GPUs (GresTypes / GRES on nodes).
#SBATCH --job-name=catGNN
#SBATCH --partition=RTX8000
# #SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
# Must stay <= node RealMemory (~257220MiB); 256G = 262144MiB and fails scheduling.
#SBATCH --mem=250G
#SBATCH --time=24:00:00
# Stdout/stderr paths are absolute so logs land in repo logs/ regardless of sbatch cwd.
#SBATCH --output=/data/data3/conglab/s441865/code/Catalytic_site_prediction_setA_gnn/logs/catGNN_%j.out
#SBATCH --error=/data/data3/conglab/s441865/code/Catalytic_site_prediction_setA_gnn/logs/catGNN_%j.err

# ---- Environment ----------------------------------------------------------
source ~/.bashrc
conda activate GNN

# ---- Working directory ----------------------------------------------------
# Adjust this path if you move the repo.
cd /data/data3/conglab/s441865/code/Catalytic_site_prediction_setA_gnn

# Make sure logs/ exists for SLURM output
mkdir -p logs

# ---- Pick a config --------------------------------------------------------
# Override at submission time:
#     sbatch --export=CONFIG=configs/debug.yaml submit_train_singlegpu.slurm
CONFIG="${CONFIG:-configs/default.yaml}"

echo "Running: python -u train.py --config ${CONFIG}"
export PYTHONUNBUFFERED=1
python -u train.py --config "${CONFIG}"
