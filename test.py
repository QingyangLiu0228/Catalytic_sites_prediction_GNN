#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
test.py

Stand-alone test-set evaluation. Loads the latest best_model_*.pt from a
run directory (or a user-specified --ckpt) and runs TWO evaluations:

    1. balanced     — test set down-sampled to 1:k_neg (matches training)
    2. full         — entire test set, native ~1.8% positive prevalence

Outputs in run_dir:
    test_log_<ts>.jsonl                       # per-batch + summary rows for each
    test_predictions_balanced_<ts>.jsonl      # per-sample predictions (balanced)
    test_predictions_full_<ts>.jsonl          # per-sample predictions (full)
    test_threshold_table_<ts>.txt             # TP/FP/TN/FN/Prec/Rec/F1 @ many thresholds
"""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from data import (
    build_train_val_test_datasets,
    make_balanced_dataset,
)
from evaluate import evaluate_full
from gnn import build_model
from utils import (
    dict_to_namespace,
    find_latest_best_model,
    load_config,
    namespace_to_dict,
    new_run_artifact_stem,
    set_seed,
    setup_logging,
    stamp_from_ckpt_path,
)


# ============================================================================
# Per-sample prediction dump
# ============================================================================

@torch.no_grad()
def write_predictions_jsonl(model, loader, device, out_path, threshold: float):
    """Write one JSONL line per sample with protein_id, chain, res_id,
    true_label, pred_prob, pred_label.
    """
    model.eval()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with open(out_path, "w") as f:
        for batch in loader:
            if batch is None:
                continue
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index, batch.batch)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()
            labels = batch.y.cpu().tolist()

            # PyG batch attribute access
            protein_ids = batch.protein_id
            pdb4_list = getattr(batch, "pdb_4letter", None) or protein_ids
            chains = batch.chain
            res_ids = batch.res_id
            if isinstance(res_ids, torch.Tensor):
                res_ids = res_ids.cpu().tolist()

            for pid, pdb4, ch, rid, p, y in zip(
                protein_ids, pdb4_list, chains, res_ids, probs, labels,
            ):
                f.write(json.dumps({
                    "protein_id": pid,
                    "pdb_4letter": pdb4,
                    "chain": ch,
                    "res_id": int(rid),
                    "sample_id": f"{pdb4}|{ch}|{int(rid)}",
                    "true_label": int(y),
                    "pred_prob": round(float(p), 6),
                    "pred_label": int(p >= threshold),
                }) + "\n")
                n += 1
    print(f"  Wrote {n} predictions -> {out_path}")
    return n


# ============================================================================
# Threshold table
# ============================================================================

def threshold_table(probs, labels, thresholds=None) -> list:
    """Compute a TP/FP/TN/FN/Prec/Rec/F1/Acc table across thresholds."""
    if thresholds is None:
        thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40,
                      0.50, 0.60, 0.70, 0.80, 0.90]
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    rows = []
    for thr in thresholds:
        preds = (probs >= thr).astype(int)
        tp = int(((preds == 1) & (labels == 1)).sum())
        fp = int(((preds == 1) & (labels == 0)).sum())
        tn = int(((preds == 0) & (labels == 0)).sum())
        fn = int(((preds == 0) & (labels == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        acc = (tp + tn) / max(1, len(labels))
        rows.append((thr, tp, fp, tn, fn, prec, rec, f1, acc))
    return rows


def format_threshold_table(rows) -> str:
    header = (f"{'Thresh':>6s}  {'TP':>6s}  {'FP':>6s}  {'TN':>6s}  {'FN':>6s}  "
              f"{'Prec':>6s}  {'Recall':>6s}  {'F1':>6s}  {'Acc':>6s}")
    sep = "-" * len(header)
    lines = [header, sep]
    for thr, tp, fp, tn, fn, prec, rec, f1, acc in rows:
        lines.append(
            f"{thr:6.2f}  {tp:6d}  {fp:6d}  {tn:6d}  {fn:6d}  "
            f"{prec:6.3f}  {rec:6.3f}  {f1:6.3f}  {acc:6.3f}"
        )
    return "\n".join(lines)


def collect_probs_labels_from_jsonl(pred_jsonl) -> tuple:
    """Read a test_predictions_*.jsonl and return (probs[], labels[])."""
    probs, labels = [], []
    with open(pred_jsonl, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            probs.append(float(r["pred_prob"]))
            labels.append(int(r["true_label"]))
    return np.array(probs), np.array(labels)


# ============================================================================
# Main test routine
# ============================================================================

def run_test(cfg, ckpt_path, run_dir, device, eval_seed: int = 999):
    """Load best model from ckpt_path, run two evaluations on the test set
    (balanced + full), and dump all artifacts into run_dir.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Use the timestamp from the ckpt so all test artifacts share a stem
    test_stamp = stamp_from_ckpt_path(ckpt_path)

    # If a test_log already exists for this stamp (re-running test), bump stamp
    test_log_path = run_dir / f"test_log_{test_stamp}.jsonl"
    if test_log_path.exists():
        test_stamp = new_run_artifact_stem()
        test_log_path = run_dir / f"test_log_{test_stamp}.jsonl"

    setup_logging(run_dir, test_stamp, name="testing")

    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    seed = int(ckpt.get("seed", 0))

    # Build model from current config (assumed compatible with checkpoint)
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  Loaded model: epoch={ckpt.get('epoch')}  "
          f"val_auprc={ckpt.get('val_auprc')}")

    # Build test dataset only (skip the expensive train/val rebuild)
    set_seed(seed)
    _train_ds, _val_ds, test_ds = build_train_val_test_datasets(
        cfg, seed=seed, test_only=True,
    )
    print(f"\nTest graphs: {len(test_ds)}")
    n_pos = sum(1 for g in test_ds.graphs if g.y.item() == 1)
    n_neg = len(test_ds) - n_pos
    print(f"  pos={n_pos}  neg={n_neg}")

    threshold = float(cfg.training.threshold)
    k_neg = int(cfg.training.k_neg)

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, float(cfg.training.pos_weight)],
                            dtype=torch.float32).to(device)
    )

    test_pred_balanced_path = run_dir / f"test_predictions_balanced_{test_stamp}.jsonl"
    test_pred_full_path = run_dir / f"test_predictions_full_{test_stamp}.jsonl"

    # ---- 1) balanced (1:k_neg) ----------------------------------------
    print("\n=== Test: balanced (1:k_neg) ===")
    balanced_test = make_balanced_dataset(
        test_ds, k_neg=k_neg, seed=eval_seed,
        shuffle=False, verbose=True,
    )
    if balanced_test:
        balanced_loader = DataLoader(
            balanced_test,
            batch_size=int(cfg.training.test_batch_size),
            shuffle=False,
        )
        bal_summary = evaluate_full(
            model, balanced_loader, criterion, device,
            epoch=int(ckpt.get("epoch", -1)),
            log_path=test_log_path,
            distribution="balanced",
            phase="test",
            seed=seed,
            threshold=threshold,
            k_neg=k_neg,
        )
        write_predictions_jsonl(model, balanced_loader, device,
                                test_pred_balanced_path, threshold=threshold)
    else:
        print("  Balanced subset is empty -- skipping.")
        bal_summary = None

    # ---- 2) full distribution -----------------------------------------
    print("\n=== Test: full distribution ===")
    full_loader = DataLoader(
        test_ds.graphs,  # whole list, no down-sampling
        batch_size=int(cfg.training.test_batch_size),
        shuffle=False,
    )
    full_summary = evaluate_full(
        model, full_loader, criterion, device,
        epoch=int(ckpt.get("epoch", -1)),
        log_path=test_log_path,
        distribution="full",
        phase="test",
        seed=seed,
        threshold=threshold,
        k_neg=None,
    )
    write_predictions_jsonl(model, full_loader, device,
                            test_pred_full_path, threshold=threshold)

    # ---- threshold tables ---------------------------------------------
    table_path = run_dir / f"test_threshold_table_{test_stamp}.txt"
    parts = []

    if bal_summary is not None:
        probs_b, labels_b = collect_probs_labels_from_jsonl(test_pred_balanced_path)
        rows_b = threshold_table(probs_b, labels_b)
        parts.append("=== Balanced (1:{}) ===".format(k_neg))
        parts.append(format_threshold_table(rows_b))
        parts.append(f"AUROC={bal_summary['auroc']:.4f}  "
                     f"AUPRC={bal_summary['auprc']:.4f}  "
                     f"n={bal_summary['n_samples']}  "
                     f"pos={bal_summary['n_pos']}  neg={bal_summary['n_neg']}")
        parts.append("")

    probs_f, labels_f = collect_probs_labels_from_jsonl(test_pred_full_path)
    rows_f = threshold_table(probs_f, labels_f)
    parts.append("=== Full distribution ===")
    parts.append(format_threshold_table(rows_f))
    parts.append(f"AUROC={full_summary['auroc']:.4f}  "
                 f"AUPRC={full_summary['auprc']:.4f}  "
                 f"n={full_summary['n_samples']}  "
                 f"pos={full_summary['n_pos']}  neg={full_summary['n_neg']}")

    table_text = "\n".join(parts)
    print("\n" + table_text)
    table_path.write_text(table_text + "\n")
    print(f"\nWrote: {table_path}")

    return {
        "balanced": bal_summary,
        "full": full_summary,
        "test_log": str(test_log_path),
        "test_predictions_balanced": str(test_pred_balanced_path),
        "test_predictions_full": str(test_pred_full_path),
        "test_threshold_table": str(table_path),
    }


# ============================================================================
# Entry point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Test a trained GNN catalytic site predictor on the held-out test set"
    )
    parser.add_argument("--config", type=str, required=True,
                        help="YAML config (typically the same one you trained with)")
    parser.add_argument("--run_dir", type=str, default=None,
                        help="Results/run_seed<seed>/  (we'll pick the latest best_model_*.pt)")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Explicit path to a best_model_*.pt (overrides --run_dir)")
    parser.add_argument("--eval_seed", type=int, default=999,
                        help="Seed used only to draw the balanced test subset")
    args = parser.parse_args()

    if args.run_dir is None and args.ckpt is None:
        parser.error("Provide --run_dir or --ckpt")

    if args.ckpt is not None:
        ckpt_path = Path(args.ckpt)
        run_dir = ckpt_path.parent
    else:
        run_dir = Path(args.run_dir)
        ckpt_path = find_latest_best_model(run_dir)
        print(f"[test] Using latest checkpoint in {run_dir}: {ckpt_path.name}")

    cfg_dict = load_config(args.config)
    cfg = dict_to_namespace(cfg_dict)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    run_test(cfg, ckpt_path, run_dir, device, eval_seed=args.eval_seed)
    print("\nTest completed.")


if __name__ == "__main__":
    main()
