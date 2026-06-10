#!/bin/bash
# ============================================================================
# Dump ESM-2 650M (esm2_t33_650M_UR50D) layer-33 per-residue embeddings for the
# M-Ionic metal-feature side input, for all splits the GNN consumes:
#     setA train, setB test, non-enzyme benchmark.
#
# BioHPC paths under /project/SCCC/Cong_lab/s441865/Catalytic/...
#
# WHY a header-reformatting step:
#   The existing ESM-2 3B dumps are named  sp|<id>|esm.pt  while the canonical
#   source FASTAs carry plain headers (>12as_A, >A0A084JZF2, >C4KHD9). extract.py
#   names each output file after the FASTA header, so to (a) reuse the SAME
#   sequences as the 3B dump -> identical res_id-1 indexing, and (b) reproduce
#   the sp|<id>|esm.pt naming that mionic_runtime.load_esm650m_embeddings expects,
#   we rewrite each header  ">X"  ->  ">sp|X|esm"  into a temp FASTA before dumping.
#
# Usage (BioHPC login node):
#   cd /project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn
#   mkdir -p logs
#   sbatch scripts/dump_esm650m.slurm
# ============================================================================
#SBATCH --account=local
#SBATCH --job-name=esm650
#SBATCH --partition=GPUA100
# #SBATCH --gres=gpu:1          # BioHPC may report Gres=(null); use CUDA_VISIBLE_DEVICES
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --output=/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn/logs/dump650_%j.out
#SBATCH --error=/project/SCCC/Cong_lab/s441865/Catalytic/Catalytic_site_prediction_setA_gnn/logs/dump650_%j.err

set -eo pipefail

BASE="/project/SCCC/Cong_lab/s441865/Catalytic"
REPO="${BASE}/Catalytic_site_prediction_setA_gnn"

# ---- Environment ----------------------------------------------------------
CONDA_SH="/cm/shared/apps/python/3.10.x-anaconda/etc/profile.d/conda.sh"
if [[ ! -f "${CONDA_SH}" ]]; then
    echo "ERROR: conda not found at ${CONDA_SH}" >&2
    exit 1
fi
# shellcheck source=/dev/null
source "${CONDA_SH}"
# fair-esm + torch CUDA; create once with:
#   bash ${BASE}/m-ionic/install_env.sh
MIONIC_ENV="${MIONIC_ENV:-/project/SCCC/Cong_lab/s441865/conda_envs/mionic}"
conda activate "${MIONIC_ENV}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# ---- Paths (BioHPC) -------------------------------------------------------
EXTRACT="${BASE}/m-ionic/analysis/extract.py"
MODEL=esm2_t33_650M_UR50D
LAYER=33
TRUNC=1022                       # match M-Ionic / extract.py default

DATASET_DIR="${BASE}/dataset"
SETA_FASTA="${BASE}/prepare_mcat_training/step12_enzyme_seqs"
SETB_TEST_FASTA="${DATASET_DIR}/setB_test.fasta"
NONENZ_FASTA="${DATASET_DIR}/step14_sample_seqs.fa"

cd "${REPO}"
mkdir -p logs "${DATASET_DIR}"
export PYTHONUNBUFFERED=1

# ---- Helper: reformat headers then dump -----------------------------------
dump_set () {
    local src_fasta="$1"
    local out_dir="$2"
    local tag="$3"

    if [[ ! -f "${src_fasta}" ]]; then
        echo "[ERROR] ${tag}: source FASTA not found: ${src_fasta}" >&2
        return 1
    fi

    local tmp_fasta="${out_dir%/}.sp_headers.fasta"
    mkdir -p "${out_dir}"

    # ">X ..."  ->  ">sp|X|esm"  (keep only the first whitespace-delimited token)
    sed -E 's/^>([^[:space:]]+).*/>sp|\1|esm/' "${src_fasta}" > "${tmp_fasta}"

    echo "=== [${tag}] dumping ESM-650M layer ${LAYER} -> ${out_dir} ==="
    python -u "${EXTRACT}" "${MODEL}" "${tmp_fasta}" "${out_dir}" \
        --repr_layers "${LAYER}" \
        --include per_tok \
        --truncation_seq_length "${TRUNC}"

    rm -f "${tmp_fasta}"
    echo "=== [${tag}] done ($(ls "${out_dir}" | wc -l) files) ==="
}

# ---- Run all three splits -------------------------------------------------
dump_set "${SETA_FASTA}"      "${DATASET_DIR}/esm2_embeddings_setA_train_650M33"  "setA_train"
dump_set "${SETB_TEST_FASTA}" "${DATASET_DIR}/esm2_embeddings_setB_test_650M33"   "setB_test"
dump_set "${NONENZ_FASTA}"    "${DATASET_DIR}/esm2_embeddings_non_enzyme_650M33"  "non_enzyme"

echo "All ESM-650M dumps complete."
