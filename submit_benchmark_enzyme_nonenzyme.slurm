#!/bin/bash
# SLURM submit for benchmark_enzyme_nonenzyme.py.
# Mirrors submit_test_singlegpu.slurm but for the multi-seed
# protein-level enzyme vs non-enzyme benchmark.
#
#SBATCH --job-name=catGNN_bench
#SBATCH --partition=RTX8000
# T4 / RTX8000 nodes on hgd-aug currently show Gres=(null); --gres=gpu:1 breaks scheduling.
# #SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=250G
#SBATCH --time=12:00:00
#SBATCH --output=/data/data3/conglab/s441865/code/Catalytic_site_prediction_setA_gnn/logs/catGNN_bench_%j.out
#SBATCH --error=/data/data3/conglab/s441865/code/Catalytic_site_prediction_setA_gnn/logs/catGNN_bench_%j.err

# ---- Environment ----------------------------------------------------------
source ~/.bashrc
conda activate GNN

# ---- Working directory ----------------------------------------------------
cd /data/data3/conglab/s441865/code/Catalytic_site_prediction_setA_gnn
mkdir -p logs

# ---- Config ---------------------------------------------------------------
# Override at submission time, e.g.:
#     sbatch --export=CONFIG=configs/default.yaml submit_benchmark_enzyme_nonenzyme.slurm
#     sbatch --export=CONFIG=configs/default.yaml,RUN_DIRS="Results/run_seed42 Results/run_seed123" \
#            submit_benchmark_enzyme_nonenzyme.slurm
CONFIG="${CONFIG:-configs/default.yaml}"

CMD="python -u benchmark_enzyme_nonenzyme.py --config ${CONFIG}"
if [ -n "${RUN_DIRS}" ]; then
    CMD="${CMD} --run_dirs ${RUN_DIRS}"
fi

echo "Running: ${CMD}"
export PYTHONUNBUFFERED=1
${CMD}
