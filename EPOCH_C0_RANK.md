# Post-GAT BiLSTM with catalytic ranking loss

`epoch_c0_rank` trains a four-layer GAT on residue-centered 10 Å structure graphs. It passes the focal residue features in sequence order through a whole-chain BiLSTM, fuses them with the original features, and predicts catalytic and binding logits with a shared classifier.

[configs/epoch_c0_rank.yaml](configs/epoch_c0_rank.yaml) defines the 20-epoch scratch run. The objective combines catalytic BCE, binding BCE, and hard-negative ranking with coefficient 0.2. Each chain contributes up to eight hard negatives outside the 6 Å catalytic exclusion radius. The fixed binding BCE positive weight of 3.724202781420596 was inherited from the earlier seed-42 Protein Loss experiment.

```text
data_epoch_schedule.py → ProteinRecord
data_protein_loss.py  → batch with graph, focal indices, chain IDs, and labels
gnn_post_bilstm.py    → catalytic and binding logits, using the GAT in gnn.py
epoch_objective.py    → weighted BCE and ranking loss during training
train_epoch_c0.py     → optimizer updates, checkpoint, and test metrics
```

## Data and environment

Install the Python packages in [requirements.txt](requirements.txt). The original training ran on CUDA.

- `benchmark/epoch_datasets/epoch_01` through `epoch_20` need `training.fasta`, `catalytic_sites.csv`, `binding_sites.csv`, `structure_assignments.tsv`, and the structures and ESM2 layer-33 tensors. Without an `embedding_assignments.tsv`, the loader resolves the tensors from `embeddings_3B_layer33/` using the FASTA IDs.
- `benchmark/epoch_test/test` needs `test.fasta`, `catalytic_annotations.tsv`, the structure and embedding assignments, and their referenced files.
- `benchmark/epoch_test/nonenzyme` needs `nonenzyme.fasta`, the structure and embedding assignments, and their referenced files.

The data, checkpoints, and generated predictions are supplied separately. To use a different location for the data, set `dataset_root` and `test_root` in the YAML.

## Train and evaluate

Run these commands from the repository root with the intended Python environment active. Training and reevaluation each require a fresh output directory.

```bash
python train_epoch_c0.py --config configs/epoch_c0_rank.yaml --check-only
python train_epoch_c0.py --config configs/epoch_c0_rank.yaml --seed 42 \
  --output Results/epoch_c0_rank_rerun/seed42
python train_epoch_c0.py --config configs/epoch_c0_rank.yaml \
  --evaluate-only Results/epoch_c0_rank_rerun/seed42/final_model.pt \
  --output Results/epoch_c0_rank_rerun/reeval_seed42
```

The last epoch is saved to `final_model.pt`. The trainer writes per-seed metrics and prediction caches. Reevaluation checks the training schedule against the checkpoint, so both data roots are required. Protein average precision uses each protein's maximum catalytic residue probability. Residue average precision is computed within the test enzymes.

## GPU jobs and five-seed summary

The [GPU probe](scripts/probe_post_bilstm_gpu.py) can check the rank config individually. The original [Slurm probe](slurm/submit_c0_variants_probe_v100s.slurm) and [training array](slurm/submit_c0_variants_v100s.slurm) were written for the lab cluster and contain its directory, Python, and partition settings. Create `Results/epoch_c0_variants/logs` before submitting. Set `--array=0-4` for the ranking runs only. Those indices map to seeds 42, 123, 2026, 7, and 3407.

After all five seeds complete under the same result root, run `python scripts/finalize_c0_variant.py --root Results/epoch_c0_rank` to reproduce the summary from cached predictions. Its paired comparison reads `dataset_audit.json` and `test_metrics.json` for the same seeds from `Results/epoch_c0_post_bilstm`. The plain BiLSTM baseline can be generated with `train_epoch_c0.py --config configs/epoch_c0_post_bilstm.yaml --seed SEED`. The ensemble averages corresponding residue probabilities before taking each protein's maximum.

Run the included checks with `python -m unittest discover -s tests -v`.
