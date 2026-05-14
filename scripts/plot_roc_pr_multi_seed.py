#!/usr/bin/env python3
"""Plot ROC and precision–recall curves for multiple test prediction JSONL files on one figure.

Each JSON line is expected to contain at least ``true_label`` and ``pred_prob``.

Layout/colours match ``plot_bench_auroc_auprc.ipynb`` / 3D-CNN ``plot_test_jsonl_roc_prc.py``:
left ROC, right PR, shared palette, chance diagonal, PR prevalence baseline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def load_jsonl_predictions(path: Path) -> tuple[np.ndarray, np.ndarray]:
    y_true = []
    y_score = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            y_true.append(int(r["true_label"]))
            y_score.append(float(r["pred_prob"]))
    return np.asarray(y_true, dtype=np.float64), np.asarray(y_score, dtype=np.float64)


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    default_pairs = [
        ("seed 42", repo / "Results/run_seed42/test_predictions_full_20260429_204352.jsonl"),
        ("seed 123", repo / "Results/run_seed123/test_predictions_full_20260429_220108.jsonl"),
        ("seed 2026", repo / "Results/run_seed2026/test_predictions_full_20260429_232033.jsonl"),
    ]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jsonl",
        nargs="+",
        default=[str(p[1]) for p in default_pairs],
        help="Prediction JSONL files (same order as --labels)",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=[p[0] for p in default_pairs],
        help="Legend label for each file",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="GNN test full — Set B (ESM-2 layer 33)",
        help="Figure title (below stats line shows mean ± std)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=repo / "Results/roc_pr_three_seeds_esm33_full.png",
        help="Output PNG path",
    )
    args = parser.parse_args()

    if len(args.jsonl) != len(args.labels):
        raise SystemExit("--jsonl and --labels must have the same length")

    colors = ["#2563EB", "#059669", "#D97706", "#7C3AED", "#DC2626"]
    fig, (ax_roc, ax_pr) = plt.subplots(
        1,
        2,
        figsize=(12, 5.2),
        dpi=150,
        gridspec_kw={"width_ratios": [1, 1], "wspace": 0.28},
        constrained_layout=False,
    )

    aurocs: list[float] = []
    auprcs: list[float] = []

    first_y_true: np.ndarray | None = None

    for i, (label, jp) in enumerate(zip(args.labels, args.jsonl)):
        path = Path(jp).expanduser()
        if not path.is_file():
            raise SystemExit(f"Missing file: {path}")

        y_true, y_score = load_jsonl_predictions(path)
        if first_y_true is None:
            first_y_true = y_true
        pos = int((y_true == 1).sum())
        neg = int((y_true == 0).sum())
        if pos == 0 or neg == 0:
            raise SystemExit(f"{path}: need both classes (pos={pos}, neg={neg})")

        roc_au = float(roc_auc_score(y_true, y_score))
        ap = float(average_precision_score(y_true, y_score))
        fpr, tpr, _ = roc_curve(y_true, y_score)
        precision, recall, _ = precision_recall_curve(y_true, y_score)

        aurocs.append(roc_au)
        auprcs.append(ap)

        c = colors[i % len(colors)]
        ax_roc.plot(fpr, tpr, color=c, lw=2, label=f"{label} (AUROC = {roc_au:.4f})")
        ax_pr.plot(recall, precision, color=c, lw=2, label=f"{label} (AUPRC = {ap:.4f})")

    prevalence = float(np.mean(first_y_true)) if first_y_true is not None else float("nan")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.45, label="chance")
    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.set_title("ROC")
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.02)
    ax_roc.legend(loc="lower right", fontsize=8, framealpha=0.92)
    ax_roc.grid(True, linestyle=":", alpha=0.45)

    ax_pr.axhline(
        prevalence,
        color="k",
        linestyle="--",
        lw=1,
        alpha=0.45,
        label=f"random (P = {prevalence:.4f})",
    )
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision–recall")
    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(-0.02, 1.02)
    ax_pr.legend(loc="lower left", fontsize=8, framealpha=0.92)
    ax_pr.grid(True, linestyle=":", alpha=0.45)

    au = np.asarray(aurocs, dtype=np.float64)
    ap_arr = np.asarray(auprcs, dtype=np.float64)
    n_seeds = len(au)
    std_au = float(au.std(ddof=1)) if n_seeds > 1 else 0.0
    std_ap = float(ap_arr.std(ddof=1)) if n_seeds > 1 else 0.0
    stats_line = (
        f"mean ± std  AUROC: {float(au.mean()):.4f} ± {std_au:.4f}    "
        f"AUPRC: {float(ap_arr.mean()):.4f} ± {std_ap:.4f}    (n_seeds = {n_seeds})"
    )

    fig.suptitle(f"{args.title} — residue-level", fontsize=11, y=0.995)
    fig.text(0.5, 0.94, stats_line, ha="center", fontsize=10, transform=fig.transFigure)
    plt.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.12, wspace=0.28)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)

    print(f"Saved figure to {args.output}")
    print(stats_line)
    print("Per seed:")
    for lab, roc_v, pr_v in zip(args.labels, aurocs, auprcs):
        print(f"  {lab}: AUROC={roc_v:.6f}, AUPRC={pr_v:.6f}")


if __name__ == "__main__":
    main()
