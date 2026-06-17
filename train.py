#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train.py

Single-GPU, multi-seed training entry point for GNN catalytic site prediction.

Launch:
    python train.py --config configs/debug.yaml      # tiny smoke test
    python train.py --config configs/default.yaml    # full run
    sbatch submit_train_singlegpu.slurm              # via SLURM

There is NO DistributedDataParallel here -- the 3D CNN sibling repo had it,
the GNN port deliberately does not. One GPU, multi-seed loop is sequential.

Per-seed outputs land in:
    Results/run_seed<seed>/{config,training,train_log,val_log,best_model}_<ts>.{yaml,log,jsonl,pt}

After all seeds finish, Results/summary.json aggregates per-seed best metrics
plus mean / std across seeds.
"""

import argparse
import copy
import json
import logging
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from data import (
    build_train_val_test_datasets,
    format_sample_ids_from_batch,
    make_balanced_dataset,
)
from evaluate import compute_classification_metrics, evaluate_full
from gnn import build_model
from utils import (
    create_run_directory,
    dict_to_namespace,
    load_config,
    namespace_to_dict,
    new_run_artifact_stem,
    save_config_snapshot,
    set_seed,
    setup_logging,
    write_jsonl_line,
)


# ============================================================================
# Per-seed training
# ============================================================================

def train_one_epoch(model, loader, optimizer, criterion, device,
                    *, seed, epoch, total_epochs, k_neg, threshold,
                    train_log_path, logger):
    """Run one full pass over the training loader, writing one JSONL row
    per batch to `train_log_path` and logging summary lines.
    """
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    total_batches = len(loader)
    n_logged_batches = 0

    for batch_idx, batch in enumerate(loader):
        if batch is None:
            continue
        batch = batch.to(device)
        optimizer.zero_grad()

        logits = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(logits, batch.y)

        # softmax probs of the catalytic class (col 1) — matches CrossEntropyLoss head
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = (probs > threshold).long()
        # Metrics are catalytic-vs-rest: binarize 3-class labels (binding -> negative)
        labels = (batch.y == 1).long()

        loss.backward()
        optimizer.step()

        bs = int(labels.size(0))
        batch_loss = float(loss.item())
        batch_acc = float((preds == labels).float().mean().item())
        total_loss += batch_loss
        total_acc += batch_acc
        n_logged_batches += 1

        probs_cpu = probs.detach().cpu()
        preds_cpu = preds.detach().cpu()
        labels_cpu = labels.detach().cpu()

        bm = compute_classification_metrics(
            probs_cpu, preds_cpu, labels_cpu, threshold=threshold,
        )
        sample_ids = format_sample_ids_from_batch(batch)

        write_jsonl_line(train_log_path, {
            "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "phase": "train",
            "seed": int(seed),
            "epoch": int(epoch),
            "batch_idx": int(batch_idx),
            "total_batches": int(total_batches),
            "batch_size": bs,
            "k_neg": int(k_neg),
            "loss": batch_loss,
            "acc": batch_acc,
            "precision": bm["precision"],
            "recall": bm["recall"],
            "f1": bm["f1"],
            "sensitivity": bm["sensitivity"],
            "specificity": bm["specificity"],
            "auprc": bm["auprc"],
            "auroc": bm["auroc"],
            "tp": bm["tp"], "tn": bm["tn"], "fp": bm["fp"], "fn": bm["fn"],
            "probs": probs_cpu.tolist(),
            "preds": preds_cpu.tolist(),
            "labels": labels_cpu.tolist(),
            "sample_ids": sample_ids,
        })

        if (batch_idx + 1) % 10 == 0:
            logger.info(
                f"  [Train] Epoch {epoch+1}/{total_epochs}  "
                f"Batch {batch_idx+1}/{total_batches}  "
                f"loss={batch_loss:.4f}  acc={batch_acc:.4f}"
            )

    n = max(1, n_logged_batches)
    return total_loss / n, total_acc / n


def run_single_seed(cfg, seed, base_save_dir, device):
    """Train + validate one seed end-to-end. Returns the best-metrics dict
    plus filenames for `summary.json`.
    """
    print("\n" + "=" * 60)
    print(f"Starting training with seed {seed}")
    print("=" * 60)

    set_seed(seed)
    rng_for_split = seed  # reused for protein-level split

    run_dir = create_run_directory(base_save_dir, seed)
    run_stamp = new_run_artifact_stem()

    logger = setup_logging(run_dir, run_stamp, name="training")
    save_config_snapshot(namespace_to_dict(cfg), run_dir, run_stamp)
    logger.info(
        f"Run artifacts share stem '{run_stamp}': "
        f"config_{run_stamp}.yaml, training_{run_stamp}.log, "
        f"train_log_{run_stamp}.jsonl, val_log_{run_stamp}.jsonl, "
        f"best_model_{run_stamp}.pt"
    )

    train_log_path = run_dir / f"train_log_{run_stamp}.jsonl"
    val_log_path = run_dir / f"val_log_{run_stamp}.jsonl"
    best_model_path = run_dir / f"best_model_{run_stamp}.pt"

    # ---- Build datasets -------------------------------------------------
    train_ds, val_ds, _test_ds = build_train_val_test_datasets(
        cfg, seed=rng_for_split, skip_test=True,
    )

    # ---- Model / optimizer / loss --------------------------------------
    model = build_model(cfg).to(device)

    out_channels = int(getattr(cfg.model, "out_channels", 2))
    if out_channels == 3:
        class_weights = torch.tensor(
            [1.0, float(cfg.training.pos_weight),
             float(getattr(cfg.training, "bind_weight", 1.0))],
            dtype=torch.float32,
        ).to(device)
    else:
        class_weights = torch.tensor(
            [1.0, float(cfg.training.pos_weight)], dtype=torch.float32,
        ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg.training.lr),
        weight_decay=float(cfg.training.weight_decay),
    )

    # ---- Training state -------------------------------------------------
    best_val_auprc = -1.0
    best_epoch = -1
    best_metrics = {}

    threshold = float(cfg.training.threshold)
    k_neg = int(cfg.training.k_neg)
    k_bind = int(getattr(cfg.training, "k_bind", 0)) if out_channels == 3 else 0
    num_epochs = int(cfg.training.num_epochs)

    print(f"\nTraining on : {device}")
    print(f"Model       : {cfg.model.model_type}  hidden={cfg.model.hidden_channels}")
    print(f"Epochs      : {num_epochs}")
    print(f"K_NEG       : {k_neg}")
    print(f"Batch size  : {cfg.training.train_batch_size}")
    print(f"POS_WEIGHT  : {cfg.training.pos_weight}")
    print(f"Graph type  : {cfg.graph.graph_type}")
    print(f"Train graphs: {len(train_ds)}  Val graphs: {len(val_ds)}")

    for epoch in range(num_epochs):
        # ---- fresh balanced sample every epoch ---------------------------
        # train uses `seed`, val uses `seed + 1000` (mirrors the CNN sibling)
        balanced_train = make_balanced_dataset(
            train_ds, k_neg=k_neg, seed=seed + epoch * 7919,
            shuffle=True, verbose=False, k_bind=k_bind,
        )
        balanced_val = make_balanced_dataset(
            val_ds, k_neg=k_neg, seed=seed + 1000,
            shuffle=True, verbose=False, k_bind=k_bind,
        )

        if not balanced_train or not balanced_val:
            logger.warning(
                f"Epoch {epoch}: empty balanced split (train={len(balanced_train)}, "
                f"val={len(balanced_val)}). Skipping epoch."
            )
            continue

        train_loader = DataLoader(
            balanced_train,
            batch_size=int(cfg.training.train_batch_size),
            shuffle=True,
        )
        val_loader = DataLoader(
            balanced_val,
            batch_size=int(cfg.training.val_batch_size),
            shuffle=False,
        )

        # ---- train ------------------------------------------------------
        avg_train_loss, avg_train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            seed=seed, epoch=epoch, total_epochs=num_epochs,
            k_neg=k_neg, threshold=threshold,
            train_log_path=train_log_path, logger=logger,
        )
        logger.info(
            f"  [Train] Epoch {epoch+1}/{num_epochs}  "
            f"avg_loss={avg_train_loss:.4f}  avg_acc={avg_train_acc:.4f}"
        )

        # ---- validate (balanced; epoch-level metrics) -------------------
        val_summary = evaluate_full(
            model, val_loader, criterion, device,
            epoch=epoch,
            log_path=val_log_path,
            distribution="balanced",
            phase="val",
            seed=seed,
            threshold=threshold,
            k_neg=k_neg,
        )
        epoch_val_auprc = val_summary["auprc"]
        logger.info(
            f"  [Val]   Epoch {epoch+1}/{num_epochs}  "
            f"loss={val_summary['loss']:.4f}  "
            f"auprc={epoch_val_auprc:.4f}  "
            f"auroc={val_summary['auroc']:.4f}  "
            f"f1={val_summary['f1']:.4f}  "
            f"n={val_summary['n_samples']}"
        )

        # ---- checkpoint on epoch-level balanced val AUPRC ---------------
        if (epoch_val_auprc is not None
                and not math.isnan(epoch_val_auprc)
                and epoch_val_auprc > best_val_auprc):
            best_val_auprc = epoch_val_auprc
            best_epoch = epoch
            best_metrics = {
                "epoch": epoch,
                "val_auprc": float(val_summary["auprc"]),
                "val_auroc": float(val_summary["auroc"]),
                "val_f1": float(val_summary["f1"]),
                "val_acc": float(val_summary["acc"]),
                "val_precision": float(val_summary["precision"]),
                "val_recall": float(val_summary["recall"]),
                "val_loss": float(val_summary["loss"]),
                "val_n_samples": int(val_summary["n_samples"]),
                "val_n_pos": int(val_summary["n_pos"]),
                "val_n_neg": int(val_summary["n_neg"]),
            }
            save_dict = {
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "seed": int(seed),
                "run_stamp": run_stamp,
                "cfg": namespace_to_dict(cfg),
                **best_metrics,
            }
            torch.save(save_dict, best_model_path)
            logger.info(
                f"  ★ New best model | epoch={epoch} | "
                f"val_auprc={epoch_val_auprc:.4f} -> {best_model_path.name}"
            )

    print(f"\nSeed {seed} training complete")
    print(f"Best val AUPRC: {best_val_auprc:.4f} at epoch {best_epoch}")

    out = dict(best_metrics) if best_metrics else {}
    out["seed"] = int(seed)
    out["run_stamp"] = run_stamp
    out["config_file"] = f"config_{run_stamp}.yaml"
    out["train_log_file"] = f"train_log_{run_stamp}.jsonl"
    out["val_log_file"] = f"val_log_{run_stamp}.jsonl"
    out["best_model_basename"] = f"best_model_{run_stamp}.pt"
    return out


# ============================================================================
# Multi-seed driver + summary
# ============================================================================

def generate_summary(all_results, seeds, save_dir):
    """Write Results/summary.json with per-seed best metrics + mean/std."""
    print("\n=== Generating summary ===")
    metrics_by_seed = {}
    all_auprcs, all_aurocs, all_f1s = [], [], []

    for seed in seeds:
        if seed not in all_results:
            continue
        r = all_results[seed]
        metrics_by_seed[str(seed)] = {
            "run_stamp": r.get("run_stamp"),
            "config_file": r.get("config_file"),
            "train_log_file": r.get("train_log_file"),
            "val_log_file": r.get("val_log_file"),
            "best_model_basename": r.get("best_model_basename"),
            "best_epoch": r.get("epoch"),
            "best_val_auprc": r.get("val_auprc"),
            "best_val_auroc": r.get("val_auroc"),
            "best_val_f1": r.get("val_f1"),
            "best_val_loss": r.get("val_loss"),
            "best_val_n_samples": r.get("val_n_samples"),
        }
        if r.get("val_auprc") is not None:
            all_auprcs.append(r["val_auprc"])
            all_aurocs.append(r["val_auroc"])
            all_f1s.append(r["val_f1"])

    mean_std = {}
    if all_auprcs:
        mean_std = {
            "val_auprc": {"mean": float(np.mean(all_auprcs)),
                          "std": float(np.std(all_auprcs))},
            "val_auroc": {"mean": float(np.mean(all_aurocs)),
                          "std": float(np.std(all_aurocs))},
            "val_f1": {"mean": float(np.mean(all_f1s)),
                       "std": float(np.std(all_f1s))},
        }

    summary = {
        "seeds": list(seeds),
        "per_seed": metrics_by_seed,
        "mean_std": mean_std,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    summary_path = Path(save_dir) / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to: {summary_path}")
    print("\nResults summary:")
    for metric, stats in mean_std.items():
        print(f"  {metric}: {stats['mean']:.4f} +/- {stats['std']:.4f}")
    return summary


def run_multi_seed_training(cfg, device):
    print("Starting multi-seed training (single-GPU, NO DDP)")
    print(f"Seeds       : {cfg.training.seeds}")
    print(f"Save dir    : {cfg.logging.results_dir}")
    print(f"Device      : {device}")

    base_save_dir = Path(cfg.logging.results_dir)
    base_save_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for seed in cfg.training.seeds:
        print("\n" + "=" * 80)
        print(f"RUNNING SEED {seed}")
        print("=" * 80)
        try:
            best = run_single_seed(cfg, seed, base_save_dir, device)
            all_results[int(seed)] = best
            print(f"Seed {seed} completed successfully")
        except Exception as e:
            print(f"Seed {seed} failed: {e}")
            logging.exception(f"Seed {seed} failed")
            continue

    if all_results:
        generate_summary(all_results, [int(s) for s in cfg.training.seeds], base_save_dir)
    else:
        print("No successful runs to summarize")

    print("\nMulti-seed training complete.")
    return all_results


# ============================================================================
# Entry point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train GNN catalytic site predictor (single GPU)")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config (e.g. configs/default.yaml)")
    args = parser.parse_args()

    cfg_dict = load_config(args.config)
    cfg = dict_to_namespace(cfg_dict)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Catalytic Sites Prediction — GNN")
    print("================================")
    print(f"Configuration: {cfg_dict}")

    run_multi_seed_training(cfg, device)
    print("\nTraining completed.")


if __name__ == "__main__":
    main()
