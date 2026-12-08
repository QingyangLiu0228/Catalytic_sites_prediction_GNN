#!/bin/bash
#SBATCH --job-name=c0_variants
#SBATCH --partition=GPUv100s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --array=0-14%5
#SBATCH --chdir=/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn
#SBATCH --output=Results/epoch_c0_variants/logs/train_%A_%a.log
#SBATCH --error=Results/epoch_c0_variants/logs/train_%A_%a.log
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=/project/SCCC/Cong_lab/s441865/conda_envs/gnn/bin/python
SEEDS=(42 123 2026 7 3407)
VARIANTS=(rank split_bind1 split_bind025)
VARIANT=${VARIANTS[$((SLURM_ARRAY_TASK_ID / 5))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 5))]}
CONFIG="configs/epoch_c0_${VARIANT}.yaml"
RESULT="Results/epoch_c0_${VARIANT}"
"$PY" -c 'import hashlib,json,sys,torch; from pathlib import Path; assert torch.cuda.is_available(); p=Path(sys.argv[1]); r=json.loads((Path(sys.argv[2])/"gpu_probe.json").read_text()); assert r["passed"] and r["config_sha256"]==hashlib.sha256(p.read_bytes()).hexdigest(), "Probe missing or config changed"' "$CONFIG" "$RESULT"
"$PY" -u train_epoch_c0.py --config "$CONFIG" --seed "$SEED"
"$PY" -u scripts/finalize_c0_variant.py --root "$RESULT" --if-ready
