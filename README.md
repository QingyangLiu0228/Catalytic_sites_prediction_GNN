# Catalytic Site Prediction — Set A (GNN)

Per-residue binary catalytic site prediction from PDB structures and ESM-2 3B
embeddings, using GNN backbones (GAT or GCN) over per-residue
micro-environment subgraphs. Each residue is represented as the focal node
of a subgraph containing all neighbours within a CA–CA distance cutoff
(default 10 Å); node features are 2560-dim ESM-2 embeddings.

This is the GNN sibling of `Catalytic_site_prediction_setA_3dcnn`. It mirrors
that repo's directory structure and config / output conventions, with
**single-GPU** training only (no DDP).

## Directory structure

```
Catalytic_site_prediction_setA_gnn/
├── configs/
│   ├── default.yaml          # production hyperparameters
│   └── debug.yaml            # fast end-to-end test (~minutes)
├── data.py                   # graph construction, Dataset, balanced sampling
├── gnn.py                    # ImprovedGAT / ImprovedGNN + build_model()
├── train.py                  # multi-seed training entry point
├── evaluate.py               # epoch-level metrics + CLI plotter
├── test.py                   # held-out test on best checkpoint
├── benchmark_enzyme_nonenzyme.py   # multi-seed protein-level enzyme vs non-enzyme benchmark
├── utils.py                  # YAML config, namespace, logging, jsonl
├── submit_train_singlegpu.slurm
├── submit_test_singlegpu.slurm
├── submit_benchmark_enzyme_nonenzyme.slurm
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

The project runs inside the `GNN` conda environment on BioHPC. To recreate it
elsewhere:

```
conda create -n GNN python=3.10
conda activate GNN
pip install -r requirements.txt
# torch_geometric may need explicit wheel selection per CUDA version --
# see https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html
```

## Quick start (debug run)

5 proteins, 1 epoch, 1 seed — should finish in a few minutes.

```
cd /data/data3/conglab/s441865/code/Catalytic_site_prediction_setA_gnn
python train.py --config configs/debug.yaml
```

Outputs land in `Results/run_seed42/` (config snapshot, JSONL logs, best
model checkpoint).

## Full training (single-GPU, multi-seed)

```
sbatch submit_train_singlegpu.slurm
```

This launches `python train.py --config configs/default.yaml` under SLURM.
Seeds run sequentially, each producing its own `Results/run_seed<seed>/`
directory. After all seeds finish, `Results/summary.json` aggregates per-seed
best metrics with mean / std.

Monitor with:

```
squeue -u $USER
tail -f logs/catGNN_<jobid>.out
```

To override the config at submit time:

```
sbatch --export=CONFIG=configs/debug.yaml submit_train_singlegpu.slurm
```

## Held-out test set

Test is **separate** from training (the `train.py` loop never touches the
test set). Run it once you have a `best_model_*.pt`:

```
python test.py --config configs/default.yaml --run_dir Results/run_seed42
```

`test.py` runs the loaded model on the test set under **two** distributions
and saves both:

| Distribution | Composition | Why |
| --- | --- | --- |
| `balanced` | 1:k_neg pos:neg (matches training) | Same noise floor as the training signal — useful for sanity-checking. |
| `full` | All test residues (~1.8% positive) | Real deployment distribution — this is the number to put in publications and to compare to CLEAN, Squidly, EasIFA, etc. |

Or via SLURM:

```
sbatch --export=CONFIG=configs/default.yaml,RUN_DIR=Results/run_seed42 \
       submit_test_singlegpu.slurm
```

## Multi-seed enzyme vs non-enzyme benchmark

`benchmark_enzyme_nonenzyme.py` mirrors the analysis in
`/data/data3/conglab/s441865/Catalytic_GNN/GNN_enzyme_nonenzyme_benchmark.ipynb`,
but runs every trained seed under `Results/run_seed*/` so we can quote the
protein-level AUROC / AUPRC mean +/- std and inspect random-seed variance.

For each seed, the script:

1. Loads the latest `best_model_*.pt` from `Results/run_seed<seed>/`.
2. Runs inference on the **enzyme** PDB set (default: `setB_test/`) and the
   **non-enzyme** PDB set (default: `step17_pdbs/`), one PDB at a time
   (the non-enzyme set is too large to graph-cache up front).
3. Saves residue-level predictions to two CSVs in the run dir:
   `bench_enzyme_<stamp>.csv` and `bench_nonenzyme_<stamp>.csv`
   (columns: `accession,res_num,res_type,prob`).
4. Aggregates to a protein-level score (max residue probability), computes
   AUROC, AUPRC, and a TP/FP/TN/FN/Prec/Rec/F1/Acc threshold table, and
   writes:
   - `bench_enzyme_nonenzyme_metrics_<stamp>.json`
   - `bench_enzyme_nonenzyme_threshold_table_<stamp>.txt`
   - `bench_enzyme_nonenzyme_curves_<stamp>.png`

After all seeds finish, the top-level `Results/` dir gets:

| File | Content |
| --- | --- |
| `benchmark_enzyme_nonenzyme_summary.json` | per-seed AUROC / AUPRC + mean / std across seeds |
| `benchmark_enzyme_nonenzyme_overlay.png` | overlay of all seeds' ROC + PRC curves |

Run on every available seed (auto-discovered from `Results/run_seed*/`):

```
python benchmark_enzyme_nonenzyme.py --config configs/default.yaml
```

Or restrict to specific seeds:

```
python benchmark_enzyme_nonenzyme.py --config configs/default.yaml \
    --run_dirs Results/run_seed42 Results/run_seed123
```

Or via SLURM:

```
sbatch submit_benchmark_enzyme_nonenzyme.slurm
sbatch --export=CONFIG=configs/default.yaml,RUN_DIRS="Results/run_seed42 Results/run_seed123" \
       submit_benchmark_enzyme_nonenzyme.slurm
```

For a fast smoke test (a few proteins from each set), set
`benchmark.max_proteins_per_set: 5` in a small YAML override and pass it
as `--config`.

The benchmark dataset paths (PDB / ESM / FASTA) for both sets are configured
under `benchmark.enzyme` and `benchmark.non_enzyme` in
`configs/default.yaml`.

## Config files

Only the YAML file controls hyperparameters; there is no command-line
override. To run a different experiment, create a new file under `configs/`
that overrides only the fields you need. `utils.load_config` auto-merges any
non-default config on top of `default.yaml`.

Example: `configs/gat_hidden256.yaml`

```
model:
  hidden_channels: 256
  heads: 8
training:
  num_epochs: 30
```

Switch backbone:

```yaml
# configs/gcn_run.yaml
model:
  model_type: gcn
```

Switch dataset:

```yaml
# configs/setB_run.yaml
dataset:
  name: setB
```

## Output format

Each seed produces a `Results/run_seed<seed>/` directory with:

| File (pattern) | Content |
| --- | --- |
| `config_<ts>.yaml` | The exact config this run used (after merging). Same time stem on all run artifacts. |
| `training_<ts>.log` | Warnings/errors from the `logging` module + epoch-level summary lines. |
| `train_log_<ts>.jsonl` | One line per **training** batch. Fields: `loss`, `acc`, `precision/recall/f1`, `auprc/auroc`, `tp/tn/fp/fn`, `probs`, `preds`, `labels`, `sample_ids` (`pdb\|chain\|resnum`). |
| `val_log_<ts>.jsonl` | One line per **validation** batch (`phase=val`) **plus** one summary line per epoch (`phase=val_epoch`). The summary line is the epoch-level metric over the entire concatenated val set — that's what `train.py` uses to pick the best checkpoint. |
| `best_model_<ts>.pt` | State dict of the epoch with the highest **epoch-level** balanced-val AUPRC. Also stores `seed`, `epoch`, all val metrics, and the merged `cfg` (so `test.py` can reconstruct the model). Optimizer state is **not** saved. |

After running `test.py`, the same directory gains:

| File (pattern) | Content |
| --- | --- |
| `test_log_<ts>.jsonl` | Per-batch + summary rows for both `distribution=balanced` and `distribution=full`. |
| `test_predictions_balanced_<ts>.jsonl` | Per-residue: `protein_id`, `chain`, `res_id`, `true_label`, `pred_prob`, `pred_label`. |
| `test_predictions_full_<ts>.jsonl` | Same, on the full distribution. |
| `test_threshold_table_<ts>.txt` | TP/FP/TN/FN/Prec/Recall/F1/Acc at thresholds 0.05–0.90 for both distributions. |

After all seeds finish, `Results/summary.json` contains per-seed best metrics
and mean / std across seeds.

To regenerate a metric-vs-epoch plot:

```
python evaluate.py --jsonl Results/run_seed42/val_log_<ts>.jsonl
```

## Differences from the 3D CNN sibling

If you've used the 3D CNN repo, here's what's different:

| Topic | 3D CNN | This repo |
| --- | --- | --- |
| Multi-GPU | DDP supported | Single GPU only |
| Loss | `BCEWithLogitsLoss` (1 logit) | `CrossEntropyLoss` (2 logits) |
| Validation AUPRC | Epoch-level (fixed in code; old README still says batch-level) | Epoch-level (same fix) |
| Test distribution | balanced 1:10 only | balanced **and** full distribution, both saved |
| Models | `CNN3D` | `ImprovedGAT` (default) and `ImprovedGNN` (GCN) |
| Multi-seed | Sequential | Sequential (same) |

## Known limitations

These are choices that were **not** changed during the port — so future you
knows what to audit before writing the paper.

1. **Edge attributes are computed but unused.** Every edge carries
   `[dx, dy, dz, dist, within]` in `edge_attr`, but `GCNConv` and `GATConv`
   ignore that channel by default. Distance and direction never reach the
   model. To exploit them, swap the conv layers to something with
   `edge_dim=5` (e.g. `GATv2Conv`, `TransformerConv`, `GINEConv`) and
   pass `edge_attr` through the forward.
2. **`pos_weight` and `k_neg` double-reweight the loss.** `k_neg=10`
   already balances positives via sampling; `pos_weight=20` further
   upweights positives in the cross-entropy loss. The effective
   positive-to-negative gradient ratio is therefore 2:1 toward positives,
   which biases the model toward high recall / low precision (visible at
   low thresholds in the test threshold table). Pick one mechanism unless
   this trade-off is intentional.
3. **Residue insertion codes are dropped.** `Bio.PDB`'s residue ID is
   `(hetflag, resnum, icode)`. The data pipeline only uses `resnum`, so
   residues `100A` and `100B` collapse to the same key. Rare in setA but
   non-zero — verify before publishing.
4. **HETATM and waters are filtered by `het != ' '`**, but if your label
   file references atypical residue names (selenomethionine `MSE` etc.),
   they will be silently dropped because they are HETATM in many PDBs.
5. **`focal_idx` extraction uses a Python loop** over each subgraph in
   the batch (`(batch == g).nonzero()...`). PyG's `batch.ptr` would be a
   one-line vectorised replacement — kept as a loop here for parity with
   the original notebook.
6. **All subgraphs are built up-front and held in RAM.** RAM usage scales
   with `num_proteins × avg_residues × avg_neighbours²` for
   `graph_type=full`. For very large datasets, refactor `ResidueGraphDataset`
   to lazy `__getitem__`-time construction.

## Contact

Lab: Cong Lab, UT Southwestern  
User: s441865
