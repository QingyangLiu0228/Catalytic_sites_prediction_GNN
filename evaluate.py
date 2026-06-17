#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
evaluate.py

Two responsibilities:

1. evaluate_full(): used inside training/test loops. Runs a model over a
   DataLoader, writes one JSONL line per batch (phase="val") and one
   summary line per call (phase="val_epoch" or phase="test_epoch"), and
   returns the epoch-level metrics dict. Epoch-level AUPRC/AUROC are
   computed by concatenating ALL batches first, NOT averaged across
   batches -- per-batch AUPRC is biased by class composition.

2. CLI: `python evaluate.py --jsonl <path>` plots loss/AUPRC/AUROC/F1
   curves from a val_log JSONL file.
"""

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)

from data import format_sample_ids_from_batch
from utils import write_jsonl_line


# ============================================================================
# Metric computation
# ============================================================================

def compute_classification_metrics(probs, preds, labels, threshold: float = 0.5) -> dict:
    """Compute the standard binary-classification metrics from three 1-D
    tensors / arrays / lists. NaN-safe for AUROC/AUPRC when one class is
    absent (returns NaN for those, so checkpoint logic can skip them).
    """
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().numpy()
    if isinstance(preds, torch.Tensor):
        preds = preds.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    probs = np.asarray(probs, dtype=np.float64)
    preds = np.asarray(preds, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)

    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    sensitivity = recall  # synonym
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    acc = (tp + tn) / max(1, len(labels))

    # AUROC / AUPRC require both classes present
    try:
        auroc = float(roc_auc_score(labels, probs))
    except Exception:
        auroc = float("nan")
    try:
        auprc = float(average_precision_score(labels, probs))
    except Exception:
        auprc = float("nan")

    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "acc": float(acc),
        "auroc": auroc,
        "auprc": auprc,
    }


# ============================================================================
# Full evaluation loop
# ============================================================================

@torch.no_grad()
def evaluate_full(model,
                  loader,
                  criterion,
                  device,
                  *,
                  epoch: int,
                  log_path,
                  distribution: str,           # "balanced" | "full"
                  phase: str = "val",          # "val" | "test"
                  seed: int = -1,
                  threshold: float = 0.5,
                  k_neg=None):
    """Run model on the entire `loader`, write per-batch + summary JSONL
    rows, and return the summary metrics.

    Per-batch row schema (phase=phase):
        datetime, phase, distribution, seed, epoch, batch_idx, batch_size,
        loss, acc, precision, recall, f1, sensitivity, specificity,
        auprc, auroc, tp, tn, fp, fn,
        probs[], preds[], labels[], sample_ids[]

    Summary row schema (phase=f"{phase}_epoch"):
        datetime, phase, distribution, seed, epoch, n_samples, n_pos, n_neg,
        loss, acc, precision, recall, f1, sensitivity, specificity,
        auprc, auroc, tp, tn, fp, fn

    Returns:
        dict with the summary metrics (same fields as the summary row,
        without datetime/phase/distribution/seed/epoch).
    """
    model.eval()

    all_probs_chunks = []
    all_preds_chunks = []
    all_labels_chunks = []
    loss_sum = 0.0
    n_samples = 0

    for batch_idx, batch in enumerate(loader):
        if batch is None:
            continue
        batch = batch.to(device)

        logits = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(logits, batch.y)

        probs = F.softmax(logits, dim=1)[:, 1]
        preds = (probs > threshold).long()
        # Metrics are catalytic-vs-rest: binarize 3-class labels (binding -> negative)
        labels = (batch.y == 1).long()

        bs = int(labels.size(0))
        loss_sum += float(loss.item()) * bs
        n_samples += bs

        probs_cpu = probs.detach().cpu()
        preds_cpu = preds.detach().cpu()
        labels_cpu = labels.detach().cpu()

        all_probs_chunks.append(probs_cpu)
        all_preds_chunks.append(preds_cpu)
        all_labels_chunks.append(labels_cpu)

        # Per-batch metrics + JSONL row
        batch_metrics = compute_classification_metrics(
            probs_cpu, preds_cpu, labels_cpu, threshold=threshold,
        )
        sample_ids = format_sample_ids_from_batch(batch)

        entry = {
            "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "phase": phase,
            "distribution": distribution,
            "seed": int(seed),
            "epoch": int(epoch),
            "batch_idx": int(batch_idx),
            "batch_size": bs,
            "k_neg": int(k_neg) if k_neg is not None else None,
            "loss": float(loss.item()),
            "acc": batch_metrics["acc"],
            "precision": batch_metrics["precision"],
            "recall": batch_metrics["recall"],
            "f1": batch_metrics["f1"],
            "sensitivity": batch_metrics["sensitivity"],
            "specificity": batch_metrics["specificity"],
            "auprc": batch_metrics["auprc"],
            "auroc": batch_metrics["auroc"],
            "tp": batch_metrics["tp"], "tn": batch_metrics["tn"],
            "fp": batch_metrics["fp"], "fn": batch_metrics["fn"],
            "probs": probs_cpu.tolist(),
            "preds": preds_cpu.tolist(),
            "labels": labels_cpu.tolist(),
            "sample_ids": sample_ids,
        }
        write_jsonl_line(log_path, entry)

    # Epoch-level aggregation
    if n_samples == 0:
        summary = {
            "n_samples": 0, "n_pos": 0, "n_neg": 0,
            "loss": float("nan"), "acc": float("nan"),
            "precision": 0.0, "recall": 0.0, "f1": 0.0,
            "sensitivity": 0.0, "specificity": 0.0,
            "auprc": float("nan"), "auroc": float("nan"),
            "tp": 0, "tn": 0, "fp": 0, "fn": 0,
        }
    else:
        all_probs = torch.cat(all_probs_chunks)
        all_preds = torch.cat(all_preds_chunks)
        all_labels = torch.cat(all_labels_chunks)
        epoch_metrics = compute_classification_metrics(
            all_probs, all_preds, all_labels, threshold=threshold,
        )
        n_pos = int((all_labels == 1).sum().item())
        n_neg = int((all_labels == 0).sum().item())
        summary = {
            "n_samples": n_samples,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "loss": loss_sum / n_samples,
            **epoch_metrics,
        }

    summary_entry = {
        "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "phase": f"{phase}_epoch",
        "distribution": distribution,
        "seed": int(seed),
        "epoch": int(epoch),
        **summary,
    }
    write_jsonl_line(log_path, summary_entry)
    return summary


# ============================================================================
# CLI: plot curves from a val_log JSONL
# ============================================================================

def _read_summary_rows(jsonl_path):
    """Yield only phase=='*_epoch' rows from a val/test JSONL file."""
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            phase = row.get("phase", "")
            if phase.endswith("_epoch"):
                yield row


def plot_jsonl(jsonl_path, out_path=None):
    """Plot epoch-level loss/AUPRC/AUROC/F1 curves. Splits by `distribution`
    so balanced and full appear as separate lines.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(_read_summary_rows(jsonl_path))
    if not rows:
        print(f"No summary rows (phase ending in '_epoch') found in {jsonl_path}")
        return

    # group by distribution
    groups = {}
    for r in rows:
        groups.setdefault(r.get("distribution", "?"), []).append(r)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    metric_axes = {
        "loss": (axes[0, 0], "Loss", False),
        "auprc": (axes[0, 1], "AUPRC", True),
        "auroc": (axes[1, 0], "AUROC", True),
        "f1": (axes[1, 1], "F1", True),
    }

    for dist_name, dist_rows in groups.items():
        dist_rows = sorted(dist_rows, key=lambda r: r.get("epoch", 0))
        epochs = [r.get("epoch", 0) for r in dist_rows]
        for metric, (ax, ylabel, _is_score) in metric_axes.items():
            ys = []
            for r in dist_rows:
                v = r.get(metric, None)
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    ys.append(None)
                else:
                    ys.append(float(v))
            xs = [e for e, y in zip(epochs, ys) if y is not None]
            ys_clean = [y for y in ys if y is not None]
            ax.plot(xs, ys_clean, marker="o", label=dist_name)

    for metric, (ax, ylabel, _is_score) in metric_axes.items():
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle(Path(jsonl_path).name)
    fig.tight_layout()

    if out_path is None:
        out_path = Path(jsonl_path).with_suffix(".png")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Saved plot to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot epoch-level metrics from a val/test JSONL")
    parser.add_argument("--jsonl", type=str, required=True,
                        help="Path to val_log_*.jsonl or test_log_*.jsonl")
    parser.add_argument("--out", type=str, default=None,
                        help="Output PNG path (default: alongside the JSONL)")
    args = parser.parse_args()
    plot_jsonl(args.jsonl, args.out)


if __name__ == "__main__":
    main()
