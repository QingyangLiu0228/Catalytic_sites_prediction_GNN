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
    test_curves_balanced_<ts>.png             # ROC + PRC (balanced)
    test_curves_full_<ts>.png                 # ROC + PRC (full)

When multiple run_seed* dirs are evaluated, also writes:
    <results_dir>/test_overlay_balanced_<ts>.png
    <results_dir>/test_overlay_full_<ts>.png
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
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
            # catalytic-vs-rest: binarize 3-class labels (binding -> negative)
            labels = (batch.y == 1).long().cpu().tolist()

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
# Curves + plotting
# ============================================================================

_SEED_DIR_RE = re.compile(r"^run_seed(-?\d+)$")


def compute_curves_and_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    """ROC+PRC curves + AUROC + AUPRC. NaN for AUROC/AUPRC if a class is absent."""
    out = {}
    try:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        out["fpr"] = fpr.tolist()
        out["tpr"] = tpr.tolist()
        out["auroc"] = float(roc_auc_score(y_true, y_score))
    except Exception as e:
        print(f"  [WARN] ROC failed: {e}")
        out["fpr"], out["tpr"], out["auroc"] = [], [], float("nan")
    try:
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        out["precision"] = prec.tolist()
        out["recall"] = rec.tolist()
        out["auprc"] = float(average_precision_score(y_true, y_score))
    except Exception as e:
        print(f"  [WARN] PRC failed: {e}")
        out["precision"], out["recall"], out["auprc"] = [], [], float("nan")
    out["baseline"] = float(np.mean(y_true)) if len(y_true) else float("nan")
    return out


def plot_per_seed_curves(
    curves: dict,
    seed: int,
    out_path: Path,
    distribution: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    if curves["fpr"] and curves["tpr"]:
        axes[0].plot(curves["fpr"], curves["tpr"], color="#2563EB", lw=2,
                     label=f"AUROC = {curves['auroc']:.4f}")
    axes[0].plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title(f"Seed {seed} — ROC ({distribution})")
    axes[0].set_xlim(-0.01, 1.01)
    axes[0].set_ylim(-0.01, 1.01)
    axes[0].legend(loc="lower right")
    axes[0].grid(True, alpha=0.3)

    if curves["recall"] and curves["precision"]:
        axes[1].plot(curves["recall"], curves["precision"], color="#DC2626", lw=2,
                     label=f"AUPRC = {curves['auprc']:.4f}")
    axes[1].axhline(y=curves["baseline"], color="gray", lw=1, linestyle="--",
                    label=f"Baseline = {curves['baseline']:.3f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title(f"Seed {seed} — PRC ({distribution})")
    axes[1].set_xlim(-0.01, 1.01)
    axes[1].set_ylim(-0.01, 1.01)
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(
        f"Residue-level catalytic site test — seed {seed} ({distribution})",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved curves: {out_path}")


def plot_overlay(
    per_seed_curves: list,
    mean_std: dict,
    out_path: Path,
    distribution: str,
) -> None:
    """Overlay every seed's ROC and PRC curves on one figure."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    cmap = plt.get_cmap("tab10")

    for i, item in enumerate(per_seed_curves):
        seed = item["seed"]
        c = item["curves"]
        color = cmap(i % 10)

        if c["fpr"] and c["tpr"]:
            axes[0].plot(c["fpr"], c["tpr"], lw=1.8, alpha=0.85, color=color,
                         label=f"seed={seed}  AUROC={c['auroc']:.4f}")
        if c["recall"] and c["precision"]:
            axes[1].plot(c["recall"], c["precision"], lw=1.8, alpha=0.85, color=color,
                         label=f"seed={seed}  AUPRC={c['auprc']:.4f}")

    axes[0].plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title(f"ROC overlay ({distribution})")
    axes[0].set_xlim(-0.01, 1.01)
    axes[0].set_ylim(-0.01, 1.01)
    axes[0].legend(loc="lower right", fontsize=9)
    axes[0].grid(True, alpha=0.3)

    if per_seed_curves:
        baseline = per_seed_curves[0]["curves"]["baseline"]
        axes[1].axhline(y=baseline, color="gray", lw=1, linestyle="--",
                        label=f"Baseline = {baseline:.3f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title(f"PRC overlay ({distribution})")
    axes[1].set_xlim(-0.01, 1.01)
    axes[1].set_ylim(-0.01, 1.01)
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(True, alpha=0.3)

    title = f"Residue-level catalytic site test — multi-seed overlay ({distribution})"
    if mean_std:
        parts = []
        if "auroc" in mean_std:
            parts.append(
                f"AUROC = {mean_std['auroc']['mean']:.4f} +/- "
                f"{mean_std['auroc']['std']:.4f}"
            )
        if "auprc" in mean_std:
            parts.append(
                f"AUPRC = {mean_std['auprc']['mean']:.4f} +/- "
                f"{mean_std['auprc']['std']:.4f}"
            )
        if parts:
            title += "\n" + "   |   ".join(parts)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved multi-seed overlay: {out_path}")


def _mean_std_from_curves(per_seed_curves: list) -> dict:
    aurocs = [c["curves"]["auroc"] for c in per_seed_curves
              if not np.isnan(c["curves"]["auroc"])]
    auprcs = [c["curves"]["auprc"] for c in per_seed_curves
              if not np.isnan(c["curves"]["auprc"])]
    mean_std = {}
    if aurocs:
        mean_std["auroc"] = {"mean": float(np.mean(aurocs)), "std": float(np.std(aurocs))}
    if auprcs:
        mean_std["auprc"] = {"mean": float(np.mean(auprcs)), "std": float(np.std(auprcs))}
    return mean_std


# ============================================================================
# Main test routine
# ============================================================================

def run_test(cfg, ckpt_path, run_dir, device, eval_seed: int = 999):
    """Load best model from ckpt_path, run two evaluations on the test set
    (balanced + full), and dump all artifacts into run_dir.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    test_stamp = stamp_from_ckpt_path(ckpt_path)

    test_log_path = run_dir / f"test_log_{test_stamp}.jsonl"
    if test_log_path.exists():
        test_stamp = new_run_artifact_stem()
        test_log_path = run_dir / f"test_log_{test_stamp}.jsonl"

    setup_logging(run_dir, test_stamp, name="testing")

    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    seed = int(ckpt.get("seed", 0))

    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  Loaded model: epoch={ckpt.get('epoch')}  "
          f"val_auprc={ckpt.get('val_auprc')}")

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
    out_channels = int(getattr(cfg.model, "out_channels", 2))
    k_bind = int(getattr(cfg.training, "k_bind", 0)) if out_channels == 3 else 0

    if out_channels == 3:
        loss_weight = torch.tensor(
            [1.0, float(cfg.training.pos_weight),
             float(getattr(cfg.training, "bind_weight", 1.0))],
            dtype=torch.float32,
        ).to(device)
    else:
        loss_weight = torch.tensor(
            [1.0, float(cfg.training.pos_weight)], dtype=torch.float32,
        ).to(device)
    criterion = nn.CrossEntropyLoss(weight=loss_weight)

    test_pred_balanced_path = run_dir / f"test_predictions_balanced_{test_stamp}.jsonl"
    test_pred_full_path = run_dir / f"test_predictions_full_{test_stamp}.jsonl"

    # ---- 1) balanced (1:k_neg) ----------------------------------------
    print("\n=== Test: balanced (1:k_neg) ===")
    balanced_test = make_balanced_dataset(
        test_ds, k_neg=k_neg, seed=eval_seed,
        shuffle=False, verbose=True, k_bind=k_bind,
    )
    bal_summary = None
    curves_balanced = None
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

    # ---- 2) full distribution -----------------------------------------
    print("\n=== Test: full distribution ===")
    full_loader = DataLoader(
        test_ds.graphs,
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

    # ---- ROC / PRC curves ---------------------------------------------
    curves_full = compute_curves_and_metrics(labels_f, probs_f)
    plot_per_seed_curves(
        curves_full, seed=seed,
        out_path=run_dir / f"test_curves_full_{test_stamp}.png",
        distribution="full",
    )

    curves_balanced_path = None
    if bal_summary is not None:
        curves_balanced = compute_curves_and_metrics(labels_b, probs_b)
        curves_balanced_path = run_dir / f"test_curves_balanced_{test_stamp}.png"
        plot_per_seed_curves(
            curves_balanced, seed=seed,
            out_path=curves_balanced_path,
            distribution=f"balanced 1:{k_neg}",
        )

    return {
        "seed": seed,
        "curves_balanced": curves_balanced,
        "curves_full": curves_full,
        "balanced": bal_summary,
        "full": full_summary,
        "test_log": str(test_log_path),
        "test_predictions_balanced": str(test_pred_balanced_path),
        "test_predictions_full": str(test_pred_full_path),
        "test_threshold_table": str(table_path),
        "test_curves_full": str(run_dir / f"test_curves_full_{test_stamp}.png"),
        "test_curves_balanced": str(curves_balanced_path) if curves_balanced_path else None,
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
    parser.add_argument("--run_dirs", type=str, nargs="*", default=None,
                        help="Multiple Results/run_seed*/ for a multi-seed overlay. "
                             "If omitted (and no --run_dir/--ckpt), every "
                             "Results/run_seed*/ with a best_model_*.pt is used.")
    parser.add_argument("--results_dir", type=str, default=None,
                        help="Override cfg.logging.results_dir (where the overlay is written).")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Explicit path to a best_model_*.pt (overrides --run_dir)")
    parser.add_argument("--eval_seed", type=int, default=999,
                        help="Seed used only to draw the balanced test subset")
    args = parser.parse_args()

    cfg_dict = load_config(args.config)
    cfg = dict_to_namespace(cfg_dict)

    results_dir = Path(args.results_dir or cfg.logging.results_dir)

    runs = []
    if args.ckpt is not None:
        ckpt_path = Path(args.ckpt)
        runs.append((ckpt_path.parent, ckpt_path))
    elif args.run_dir is not None:
        run_dir = Path(args.run_dir)
        runs.append((run_dir, find_latest_best_model(run_dir)))
    else:
        if args.run_dirs:
            run_dirs = [Path(r) for r in args.run_dirs]
        else:
            run_dirs = sorted(
                p for p in results_dir.iterdir()
                if p.is_dir() and _SEED_DIR_RE.match(p.name)
            )
        for run_dir in run_dirs:
            try:
                runs.append((run_dir, find_latest_best_model(run_dir)))
            except FileNotFoundError as e:
                print(f"  [WARN] {run_dir.name}: {e}")

    if not runs:
        parser.error("No checkpoints found. Provide --run_dir, --ckpt, --run_dirs, "
                     "or ensure Results/run_seed*/ contain best_model_*.pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    per_seed_balanced = []
    per_seed_full = []
    for run_dir, ckpt_path in runs:
        print(f"\n[test] {run_dir}: {ckpt_path.name}")
        res = run_test(cfg, ckpt_path, run_dir, device, eval_seed=args.eval_seed)
        if res["curves_balanced"] is not None:
            per_seed_balanced.append({"seed": res["seed"], "curves": res["curves_balanced"]})
        per_seed_full.append({"seed": res["seed"], "curves": res["curves_full"]})

    if len(runs) > 1:
        results_dir.mkdir(parents=True, exist_ok=True)
        overlay_stamp = new_run_artifact_stem()
        overlay_full_path = results_dir / f"test_overlay_full_{overlay_stamp}.png"
        plot_overlay(
            per_seed_full,
            _mean_std_from_curves(per_seed_full),
            overlay_full_path,
            distribution="full",
        )
        if per_seed_balanced:
            overlay_balanced_path = results_dir / f"test_overlay_balanced_{overlay_stamp}.png"
            plot_overlay(
                per_seed_balanced,
                _mean_std_from_curves(per_seed_balanced),
                overlay_balanced_path,
                distribution="balanced",
            )

    print("\nTest completed.")


if __name__ == "__main__":
    main()
