#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
benchmark_enzyme_nonenzyme.py

Multi-seed protein-level Enzyme vs Non-Enzyme classification benchmark.

Mirrors the analysis in
    /data/data3/conglab/s441865/Catalytic_GNN/GNN_enzyme_nonenzyme_benchmark.ipynb
but evaluates EVERY trained seed under Results/run_seed*/ and aggregates
AUROC / AUPRC across seeds, so we can quote mean +/- std and compare
random-seed variance.

Pipeline per seed:
    1. Load best_model_*.pt from Results/run_seed<seed>/ (latest by stamp).
    2. Iterate over enzyme PDBs (default: setB_test/) and non-enzyme PDBs
       (default: step17_pdbs/), building per-residue subgraphs PDB-by-PDB
       (no big up-front graph cache -- non-enzyme set is large).
    3. Run inference -> per-residue softmax(prob of catalytic).
    4. Save per-residue predictions to two CSVs inside the run dir:
         bench_enzyme_<stamp>.csv
         bench_nonenzyme_<stamp>.csv
       (columns: accession, res_num, res_type, prob)
    5. Aggregate to protein-level via max(prob); compute AUROC, AUPRC, and
       a TP/FP/TN/FN/Prec/Rec/F1/Acc threshold table.
    6. Write per-seed artifacts:
         bench_enzyme_nonenzyme_metrics_<stamp>.json
         bench_enzyme_nonenzyme_threshold_table_<stamp>.txt
         bench_enzyme_nonenzyme_curves_<stamp>.png

After all seeds finish, write to Results/ (same stamp as per-seed artifacts):
    benchmark_enzyme_nonenzyme_summary_<stamp>.json   # per-seed + mean/std
    benchmark_enzyme_nonenzyme_overlay_<stamp>.png    # per-seed ROC + PRC curves overlay

Usage:
    python benchmark_enzyme_nonenzyme.py --config configs/default.yaml
    python benchmark_enzyme_nonenzyme.py --config configs/default.yaml \
        --run_dirs Results/run_seed42 Results/run_seed123 Results/run_seed2026
    python benchmark_enzyme_nonenzyme.py --config path/to/config.yaml \
        --run_dirs Results/run_seed42 Results/run_seed123 Results/run_seed2026 \
        --checkpoints \\
            Results/run_seed42/best_model_20260429_204352.pt \\
            Results/run_seed123/best_model_20260429_220108.pt \\
            Results/run_seed2026/best_model_20260429_232033.pt
    sbatch submit_benchmark_enzyme_nonenzyme.slurm
"""

import argparse
import csv
import json
import os
import re
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch_geometric.loader import DataLoader

from data import build_residue_graph
from gnn import build_model
from utils import (
    dict_to_namespace,
    find_latest_best_model,
    load_config,
    namespace_to_dict,
    new_run_artifact_stem,
)


# ============================================================================
# Run discovery
# ============================================================================

_SEED_DIR_RE = re.compile(r"^run_seed(-?\d+)$")


def discover_seed_runs(results_dir: Path) -> list:
    """Return [(seed:int, run_dir:Path, ckpt:Path), ...] sorted by seed.

    Skips run dirs that have no best_model_*.pt (with a warning).
    """
    results_dir = Path(results_dir)
    if not results_dir.is_dir():
        raise FileNotFoundError(f"Results dir not found: {results_dir}")

    out = []
    for p in sorted(results_dir.iterdir()):
        if not p.is_dir():
            continue
        m = _SEED_DIR_RE.match(p.name)
        if m is None:
            continue
        seed = int(m.group(1))
        try:
            ckpt = find_latest_best_model(p)
        except FileNotFoundError as e:
            print(f"  [WARN] {p.name}: {e}")
            continue
        out.append((seed, p, ckpt))
    out.sort(key=lambda t: t[0])
    return out


def run_dirs_to_seed_runs(run_dirs: list) -> list:
    """Convert explicit --run_dirs list into the same (seed, run_dir, ckpt) tuples."""
    out = []
    for r in run_dirs:
        run_dir = Path(r)
        m = _SEED_DIR_RE.match(run_dir.name)
        seed = int(m.group(1)) if m else -1
        ckpt = find_latest_best_model(run_dir)
        out.append((seed, run_dir, ckpt))
    out.sort(key=lambda t: (t[0], str(t[1])))
    return out


# ============================================================================
# Accession listing
# ============================================================================

def parse_fasta_accessions(fasta_path) -> list:
    """Return the list of accessions from a FASTA file, in order.
    Accepts both `>sp|<acc>|<rest>` and `><acc>...` headers.
    """
    accs = []
    with open(fasta_path, "r") as f:
        for line in f:
            if not line.startswith(">"):
                continue
            h = line[1:].strip()
            if "|" in h:
                parts = h.split("|")
                acc = parts[1] if len(parts) >= 2 else parts[0]
            else:
                acc = h.split()[0]
            accs.append(acc)
    return accs


def list_accessions_for_set(set_cfg, max_proteins=None) -> list:
    """Resolve which accessions to score for one of the benchmark sets.

    If `set_cfg.fasta` is set: read accessions from FASTA, keep only those
    with both a PDB and ESM file.
    Otherwise: list every <acc>.pdb in pdb_dir whose ESM file also exists.
    """
    pdb_dir = str(set_cfg.pdb_dir).rstrip("/") + "/"
    esm_dir = str(set_cfg.esm_dir).rstrip("/") + "/"

    fasta = getattr(set_cfg, "fasta", None)
    if fasta:
        cand = parse_fasta_accessions(fasta)
    else:
        cand = sorted(
            f[:-4] for f in os.listdir(pdb_dir) if f.endswith(".pdb")
        )

    kept = []
    for acc in cand:
        pdb_path = pdb_dir + f"{acc}.pdb"
        esm_path = esm_dir + f"sp|{acc}|esm.pt"
        if os.path.exists(pdb_path) and os.path.exists(esm_path):
            kept.append(acc)

    if max_proteins is not None:
        kept = kept[: int(max_proteins)]
    return kept


# ============================================================================
# Model loading
# ============================================================================

def load_model_from_ckpt(cfg, ckpt_path: Path, device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"]

    # Match the classifier head width to the checkpoint so this benchmark works
    # for both the 2-class baseline and the 3-class catalytic+binding multilabel
    # head (0=other, 1=catalytic, 2=binding). The catalytic class stays index 1,
    # so the per-residue softmax(prob)[:, 1] below is unchanged.
    head_w = state.get("classifier.6.weight")
    if head_w is not None:
        ckpt_out = int(head_w.shape[0])
        if ckpt_out != int(getattr(cfg.model, "out_channels", 2)):
            print(f"  [info] overriding out_channels "
                  f"{getattr(cfg.model, 'out_channels', 2)} -> {ckpt_out} "
                  f"to match checkpoint head")
            cfg.model.out_channels = ckpt_out

    model = build_model(cfg).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


# ============================================================================
# Per-PDB inference, looping all seed-models inside (build graphs once).
# ============================================================================

@torch.no_grad()
def infer_one_pdb_for_all_models(
    pdb_file: str,
    set_cfg,
    cfg,
    models: list,
    device,
    batch_size: int,
):
    """Build per-residue subgraphs for one PDB, then run every model on it.

    Returns:
        (res_info, [probs_per_model])
        res_info: list[(res_num:int, res_name:str)]
        probs_per_model: list[ list[float] ], one inner list per model
    Returns (None, None) if the protein is skipped (parse error, missing file, ...).
    """
    graphs = build_residue_graph(
        pdb_file=pdb_file,
        label_dict={},  # benchmark does not use catalytic-site labels
        chain="A",
        distance_threshold=cfg.graph.distance_threshold,
        pdb_dir=set_cfg.pdb_dir,
        esm_dir=set_cfg.esm_dir,
        dataset_name=set_cfg.name,
        esm_layer=int(getattr(cfg.dataset, "esm_layer", 33)),
        graph_type=cfg.graph.graph_type,
    )
    if not graphs:
        return None, None

    res_info = []
    for g in graphs:
        rid = int(g.res_id)
        rnm = getattr(g, "res_name", None)
        res_info.append((rid, str(rnm) if rnm else "?"))

    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)

    probs_per_model = [[] for _ in models]
    for batch in loader:
        batch = batch.to(device)
        for mi, m in enumerate(models):
            logits = m(batch.x, batch.edge_index, batch.batch)
            # Catalytic class is index 1 for both the 2-class and 3-class
            # (catalytic + binding) multilabel heads; binding (index 2) is
            # ignored here since enzyme detection keys off catalytic residues.
            p = F.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            probs_per_model[mi].extend(p.tolist())

    return res_info, probs_per_model


# ============================================================================
# CSV writer helpers
# ============================================================================

def open_csv_writer(path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "w", newline="")
    w = csv.writer(f)
    w.writerow(["accession", "res_num", "res_type", "prob"])
    return f, w


# ============================================================================
# Protein-level metrics (mirrors the notebook)
# ============================================================================

def aggregate_protein_level(per_residue: dict, label_value: int) -> list:
    """{accession: [prob_per_residue,...]} -> [(acc, max_prob, label)]."""
    out = []
    for acc, probs in per_residue.items():
        if not probs:
            continue
        out.append((acc, float(np.max(probs)), int(label_value)))
    return out


def compute_curves_and_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    """ROC+PRC curves + AUROC + AUPRC. Returns a dict with all four arrays
    plus the two scalars. NaN for AUROC/AUPRC if a class is absent.
    """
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


def threshold_table(y_true: np.ndarray, y_score: np.ndarray, thresholds: list) -> list:
    rows = []
    for thr in thresholds:
        preds = (y_score >= thr).astype(int)
        tp = int(((preds == 1) & (y_true == 1)).sum())
        fp = int(((preds == 1) & (y_true == 0)).sum())
        tn = int(((preds == 0) & (y_true == 0)).sum())
        fn = int(((preds == 0) & (y_true == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        acc = (tp + tn) / max(1, len(y_true))
        rows.append((float(thr), tp, fp, tn, fn, prec, rec, f1, acc))
    return rows


def format_threshold_table(rows) -> str:
    header = (f"{'Thresh':>6s}  {'TP':>5s}  {'FP':>5s}  {'TN':>5s}  {'FN':>5s}  "
              f"{'Prec':>6s}  {'Recall':>6s}  {'F1':>6s}  {'Acc':>6s}")
    sep = "-" * len(header)
    lines = [header, sep]
    for thr, tp, fp, tn, fn, prec, rec, f1, acc in rows:
        lines.append(
            f"{thr:6.2f}  {tp:5d}  {fp:5d}  {tn:5d}  {fn:5d}  "
            f"{prec:6.3f}  {rec:6.3f}  {f1:6.3f}  {acc:6.3f}"
        )
    return "\n".join(lines)


# ============================================================================
# Plotting
# ============================================================================

def plot_per_seed_curves(curves: dict, seed: int, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    if curves["fpr"] and curves["tpr"]:
        axes[0].plot(curves["fpr"], curves["tpr"], color="#2563EB", lw=2,
                     label=f"AUROC = {curves['auroc']:.4f}")
    axes[0].plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title(f"Seed {seed} — ROC")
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
    axes[1].set_title(f"Seed {seed} — PRC")
    axes[1].set_xlim(-0.01, 1.01)
    axes[1].set_ylim(-0.01, 1.01)
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(f"Protein-level Enzyme vs Non-Enzyme — seed {seed}",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved per-seed curves: {out_path}")


def plot_overlay(per_seed_curves: list, mean_std: dict, out_path: Path) -> None:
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
    axes[0].set_title("ROC overlay")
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
    axes[1].set_title("PRC overlay")
    axes[1].set_xlim(-0.01, 1.01)
    axes[1].set_ylim(-0.01, 1.01)
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(True, alpha=0.3)

    title = "Protein-level Enzyme vs Non-Enzyme — multi-seed overlay"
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


# ============================================================================
# Main pipeline
# ============================================================================

def benchmark_one_set(
    set_cfg,
    accessions: list,
    cfg,
    models: list,
    device,
    batch_size: int,
    csv_writers: list,        # one per model
    csv_files: list,          # one per model (so we can flush periodically)
    per_residue_per_model: list,   # list[ {acc: [probs]} ], one per model
    set_label: int,           # 1 enzyme, 0 non-enzyme
    log_prefix: str,
):
    """Iterate all PDBs in `accessions`, write per-residue probabilities into
    each model's CSV, and accumulate per-residue dicts for protein-level
    aggregation downstream.
    """
    pdb_dir = str(set_cfg.pdb_dir).rstrip("/") + "/"
    n_total = len(accessions)
    n_done = 0
    n_skipped = 0

    for idx, acc in enumerate(accessions):
        pdb_file = f"{acc}.pdb"
        if not os.path.exists(pdb_dir + pdb_file):
            n_skipped += 1
            continue

        try:
            res_info, probs_per_model = infer_one_pdb_for_all_models(
                pdb_file=pdb_file,
                set_cfg=set_cfg,
                cfg=cfg,
                models=models,
                device=device,
                batch_size=batch_size,
            )
        except Exception as e:
            print(f"  [SKIP] {acc}: inference failed -- {e}")
            n_skipped += 1
            continue

        if res_info is None:
            n_skipped += 1
            continue

        for mi, probs in enumerate(probs_per_model):
            for (res_num, res_name), prob in zip(res_info, probs):
                csv_writers[mi].writerow([acc, res_num, res_name, f"{prob:.6f}"])
            per_residue_per_model[mi].setdefault(acc, []).extend(probs)

        n_done += 1
        if (idx + 1) % 50 == 0 or (idx + 1) == n_total:
            print(f"  [{log_prefix}] {idx+1}/{n_total}  done={n_done}  skipped={n_skipped}",
                  flush=True)
            for f in csv_files:
                f.flush()

    print(f"  [{log_prefix}] FINAL: done={n_done}  skipped={n_skipped}  total={n_total}")


def aggregate_summary(seed_results: list) -> dict:
    """Build the JSON summary across seeds."""
    aurocs, auprcs = [], []
    per_seed = {}
    for r in seed_results:
        per_seed[str(r["seed"])] = {
            "run_dir": str(r["run_dir"]),
            "ckpt": str(r["ckpt"]),
            "stamp": r["stamp"],
            "auroc": r["curves"]["auroc"],
            "auprc": r["curves"]["auprc"],
            "n_proteins": r["n_proteins"],
            "n_enzyme": r["n_enzyme"],
            "n_non_enzyme": r["n_non_enzyme"],
            "metrics_file": r["metrics_file"],
            "threshold_table_file": r["threshold_table_file"],
            "curves_plot_file": r["curves_plot_file"],
            "csv_enzyme": r["csv_enzyme"],
            "csv_non_enzyme": r["csv_non_enzyme"],
        }
        if not np.isnan(r["curves"]["auroc"]):
            aurocs.append(r["curves"]["auroc"])
        if not np.isnan(r["curves"]["auprc"]):
            auprcs.append(r["curves"]["auprc"])

    mean_std = {}
    if aurocs:
        mean_std["auroc"] = {"mean": float(np.mean(aurocs)),
                             "std": float(np.std(aurocs))}
    if auprcs:
        mean_std["auprc"] = {"mean": float(np.mean(auprcs)),
                             "std": float(np.std(auprcs))}

    return {
        "seeds": [r["seed"] for r in seed_results],
        "per_seed": per_seed,
        "mean_std": mean_std,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def run_benchmark(cfg, seed_runs: list, results_dir: Path, device) -> dict:
    print(f"Running enzyme/non-enzyme benchmark on {len(seed_runs)} seed(s)")
    for seed, run_dir, ckpt in seed_runs:
        print(f"  seed={seed}  run_dir={run_dir}  ckpt={ckpt.name}")

    bench_cfg = cfg.benchmark
    enzyme_cfg = bench_cfg.enzyme
    nonenzyme_cfg = bench_cfg.non_enzyme

    max_p = getattr(bench_cfg, "max_proteins_per_set", None)

    print("\n=== Resolving accessions ===")
    enzyme_accs = list_accessions_for_set(enzyme_cfg, max_proteins=max_p)
    nonenz_accs = list_accessions_for_set(nonenzyme_cfg, max_proteins=max_p)
    print(f"  Enzyme accessions:     {len(enzyme_accs)}")
    print(f"  Non-enzyme accessions: {len(nonenz_accs)}")

    # ---- Models -------------------------------------------------------
    print("\n=== Loading checkpoints ===")
    models = []
    for seed, run_dir, ckpt in seed_runs:
        print(f"  seed={seed}: {ckpt}")
        models.append(load_model_from_ckpt(cfg, ckpt, device))

    # ---- One stamp per benchmark run, applied to every seed dir -------
    stamp = new_run_artifact_stem()

    # ---- Open per-seed CSV writers (one per dataset) ------------------
    enzyme_files, enzyme_writers = [], []
    nonenz_files, nonenz_writers = [], []
    enzyme_csv_paths, nonenz_csv_paths = [], []
    for seed, run_dir, _ in seed_runs:
        ep = run_dir / f"bench_enzyme_{stamp}.csv"
        np_ = run_dir / f"bench_nonenzyme_{stamp}.csv"
        f1, w1 = open_csv_writer(ep)
        f2, w2 = open_csv_writer(np_)
        enzyme_files.append(f1); enzyme_writers.append(w1); enzyme_csv_paths.append(ep)
        nonenz_files.append(f2); nonenz_writers.append(w2); nonenz_csv_paths.append(np_)

    enz_per_residue_per_model = [dict() for _ in seed_runs]
    non_per_residue_per_model = [dict() for _ in seed_runs]

    # ---- Inference: enzyme + non-enzyme ------------------------------
    batch_size = int(getattr(bench_cfg, "batch_size", 64))

    print("\n=== Inference: ENZYME set ===")
    benchmark_one_set(
        set_cfg=enzyme_cfg,
        accessions=enzyme_accs,
        cfg=cfg,
        models=models,
        device=device,
        batch_size=batch_size,
        csv_writers=enzyme_writers,
        csv_files=enzyme_files,
        per_residue_per_model=enz_per_residue_per_model,
        set_label=1,
        log_prefix="ENZ",
    )
    for f in enzyme_files:
        f.close()

    print("\n=== Inference: NON-ENZYME set ===")
    benchmark_one_set(
        set_cfg=nonenzyme_cfg,
        accessions=nonenz_accs,
        cfg=cfg,
        models=models,
        device=device,
        batch_size=batch_size,
        csv_writers=nonenz_writers,
        csv_files=nonenz_files,
        per_residue_per_model=non_per_residue_per_model,
        set_label=0,
        log_prefix="NON",
    )
    for f in nonenz_files:
        f.close()

    # ---- Per-seed protein-level metrics ------------------------------
    thresholds = list(getattr(bench_cfg, "thresholds",
                              [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4,
                               0.5, 0.6, 0.7, 0.8, 0.9, 0.95]))

    print("\n=== Computing per-seed protein-level metrics ===")
    per_seed_results = []
    for i, (seed, run_dir, ckpt) in enumerate(seed_runs):
        enz_pl = aggregate_protein_level(enz_per_residue_per_model[i], label_value=1)
        non_pl = aggregate_protein_level(non_per_residue_per_model[i], label_value=0)

        if not enz_pl and not non_pl:
            print(f"  [WARN] seed={seed}: no proteins evaluated — skipping.")
            continue

        all_pl = enz_pl + non_pl
        accs = [t[0] for t in all_pl]
        y_score = np.array([t[1] for t in all_pl], dtype=np.float64)
        y_true = np.array([t[2] for t in all_pl], dtype=np.int64)

        curves = compute_curves_and_metrics(y_true, y_score)
        thr_rows = threshold_table(y_true, y_score, thresholds)

        # ---- Per-seed artifacts ---------------------------------------
        metrics_path = run_dir / f"bench_enzyme_nonenzyme_metrics_{stamp}.json"
        thr_path = run_dir / f"bench_enzyme_nonenzyme_threshold_table_{stamp}.txt"
        plot_path = run_dir / f"bench_enzyme_nonenzyme_curves_{stamp}.png"

        per_protein = [{"accession": a, "score": float(s), "label": int(l)}
                       for (a, s, l) in zip(accs, y_score, y_true)]
        with open(metrics_path, "w") as f:
            json.dump({
                "seed": seed,
                "run_dir": str(run_dir),
                "ckpt": str(ckpt),
                "stamp": stamp,
                "n_enzyme": int((y_true == 1).sum()),
                "n_non_enzyme": int((y_true == 0).sum()),
                "n_proteins": int(len(y_true)),
                "auroc": curves["auroc"],
                "auprc": curves["auprc"],
                "baseline": curves["baseline"],
                "threshold_table": [
                    {"thr": thr, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                     "precision": prec, "recall": rec, "f1": f1, "acc": acc}
                    for thr, tp, fp, tn, fn, prec, rec, f1, acc in thr_rows
                ],
                "per_protein": per_protein,
            }, f, indent=2)

        thr_text = (f"=== Seed {seed} — Protein-level Enzyme vs Non-Enzyme ===\n"
                    f"AUROC = {curves['auroc']:.4f}\n"
                    f"AUPRC = {curves['auprc']:.4f}\n"
                    f"n_enzyme = {int((y_true == 1).sum())}, "
                    f"n_non_enzyme = {int((y_true == 0).sum())}, "
                    f"baseline = {curves['baseline']:.3f}\n\n")
        thr_text += format_threshold_table(thr_rows) + "\n"
        thr_path.write_text(thr_text)

        plot_per_seed_curves(curves, seed=seed, out_path=plot_path)

        print(f"  seed={seed}: AUROC={curves['auroc']:.4f}  AUPRC={curves['auprc']:.4f}  "
              f"(enz={int((y_true == 1).sum())}, non={int((y_true == 0).sum())})")

        per_seed_results.append({
            "seed": seed,
            "run_dir": str(run_dir),
            "ckpt": str(ckpt),
            "stamp": stamp,
            "curves": curves,
            "n_proteins": int(len(y_true)),
            "n_enzyme": int((y_true == 1).sum()),
            "n_non_enzyme": int((y_true == 0).sum()),
            "metrics_file": str(metrics_path),
            "threshold_table_file": str(thr_path),
            "curves_plot_file": str(plot_path),
            "csv_enzyme": str(enzyme_csv_paths[i]),
            "csv_non_enzyme": str(nonenz_csv_paths[i]),
        })

    if not per_seed_results:
        print("No seed produced any metrics — nothing to summarise.")
        return {}

    # ---- Aggregate ----------------------------------------------------
    summary = aggregate_summary(per_seed_results)
    summary["stamp"] = stamp
    summary_path = results_dir / f"benchmark_enzyme_nonenzyme_summary_{stamp}.json"
    overlay_path = results_dir / f"benchmark_enzyme_nonenzyme_overlay_{stamp}.png"
    summary["summary_file"] = str(summary_path)
    summary["overlay_file"] = str(overlay_path)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to: {summary_path}")

    plot_overlay(per_seed_results, summary["mean_std"], overlay_path)

    print("\n=== Aggregate ===")
    for k, v in summary["mean_std"].items():
        print(f"  {k}: {v['mean']:.4f} +/- {v['std']:.4f}")

    return summary


# ============================================================================
# Entry point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Multi-seed protein-level enzyme vs non-enzyme benchmark "
                    "for the Catalytic_site_prediction_setA_gnn repo."
    )
    parser.add_argument("--config", type=str, required=True,
                        help="YAML config (e.g. configs/default.yaml)")
    parser.add_argument("--run_dirs", type=str, nargs="*", default=None,
                        help="Optional explicit list of Results/run_seed*/. "
                             "If omitted, every Results/run_seed*/ with a "
                             "best_model_*.pt is used.")
    parser.add_argument("--results_dir", type=str, default=None,
                        help="Override cfg.logging.results_dir (rare).")
    parser.add_argument(
        "--checkpoints",
        type=str,
        nargs="*",
        default=None,
        help="Optional explicit best_model_*.pt paths, same length and order as "
             "the resolved seed runs (--run_dirs or auto-discovered run_seed*). "
             "Otherwise each run dir uses find_latest_best_model (lexicographic).",
    )
    args = parser.parse_args()

    cfg_dict = load_config(args.config)
    cfg = dict_to_namespace(cfg_dict)

    results_dir = Path(args.results_dir or cfg.logging.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.run_dirs:
        seed_runs = run_dirs_to_seed_runs(args.run_dirs)
    else:
        seed_runs = discover_seed_runs(results_dir)

    if args.checkpoints is not None:
        if len(args.checkpoints) != len(seed_runs):
            raise SystemExit(
                f"--checkpoints ({len(args.checkpoints)}) must match number of "
                f"seed runs ({len(seed_runs)})."
            )
        seed_runs = [
            (seed, run_dir, Path(ckpt).expanduser().resolve())
            for (seed, run_dir, _), ckpt in zip(seed_runs, args.checkpoints)
        ]
        for seed, run_dir, ckpt in seed_runs:
            if not ckpt.is_file():
                raise SystemExit(f"Checkpoint not found for seed={seed}: {ckpt}")

    if not seed_runs:
        raise SystemExit(
            f"No seed runs found under {results_dir}. "
            "Run training first or pass --run_dirs explicitly."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Results dir: {results_dir.resolve()}")

    run_benchmark(cfg, seed_runs, results_dir, device)
    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()
