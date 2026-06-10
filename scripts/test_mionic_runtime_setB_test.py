#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run mionic_runtime on setB_test FASTA and export per-residue CSV for verification.

Compares against m-ionic/results/MIonic_all_results_setB.csv when --reference is set.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import mionic_runtime as mio  # noqa: E402


def parse_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur = None
    parts: list[str] = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(parts)
                cur = line[1:].split()[0]
                parts = []
            else:
                parts.append(line)
    if cur is not None:
        seqs[cur] = "".join(parts)
    return seqs


def features_to_rows(protein: str, seq: str, feat: torch.Tensor) -> list[dict]:
    """feat: [L, 22] from compute_mionic_features."""
    rows = []
    n_ions = len(mio.MIONIC_IONS)
    for pos in range(feat.shape[0]):
        row = {
            "protein": protein,
            "position": pos + 1,
            "residue": seq[pos] if pos < len(seq) else "?",
        }
        for i, ion in enumerate(mio.MIONIC_IONS):
            row[f"{ion}_prob"] = float(feat[pos, i].item())
            row[f"{ion}_pred"] = int(feat[pos, n_ions + i].item())
        rows.append(row)
    return rows


def csv_fieldnames() -> list[str]:
    cols = ["protein", "position", "residue"]
    for ion in mio.MIONIC_IONS:
        cols.extend([f"{ion}_prob", f"{ion}_pred"])
    return cols


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fieldnames())
        writer.writeheader()
        writer.writerows(rows)


def compare_with_reference(out_csv: Path, ref_csv: Path, atol: float = 1e-5) -> None:
    import pandas as pd

    ours = pd.read_csv(out_csv)
    ref = pd.read_csv(ref_csv)

    # Reference CSV uses the 10 metal ions only (no null channel).
    ref_ions = [c.replace("_prob", "") for c in ref.columns if c.endswith("_prob")]
    shared_prob_cols = [f"{ion}_prob" for ion in ref_ions if f"{ion}_prob" in ours.columns]
    shared_pred_cols = [f"{ion}_pred" for ion in ref_ions if f"{ion}_pred" in ours.columns]

    merged = ours.merge(
        ref,
        on=["protein", "position"],
        suffixes=("_ours", "_ref"),
        how="outer",
        indicator=True,
    )
    only_ours = (merged["_merge"] == "left_only").sum()
    only_ref = (merged["_merge"] == "right_only").sum()
    both = merged[merged["_merge"] == "both"].copy()
    print(f"\n=== Comparison vs {ref_csv.name} ===")
    print(f"  rows ours/ref/both: {len(ours)} / {len(ref)} / {len(both)}")
    print(f"  only in ours: {only_ours}; only in ref: {only_ref}")

    if len(both) == 0:
        print("  ERROR: no overlapping rows")
        return

    residue_mismatch = (
        both["residue_ours"].astype(str) != both["residue_ref"].astype(str)
    ).sum()
    print(f"  residue mismatches (same protein+position): {residue_mismatch}")

    max_prob_diff = 0.0
    max_pred_mismatch = 0
    worst = None
    for col in shared_prob_cols:
        diff = (both[f"{col}_ours"] - both[f"{col}_ref"]).abs()
        m = float(diff.max())
        if m > max_prob_diff:
            max_prob_diff = m
            worst = (
                both.loc[diff.idxmax(), "protein"],
                int(both.loc[diff.idxmax(), "position"]),
                col,
                m,
            )
    for col in shared_pred_cols:
        max_pred_mismatch += int((both[f"{col}_ours"] != both[f"{col}_ref"]).sum())

    print(f"  max |prob diff| over shared ions: {max_prob_diff:.6g}")
    if worst:
        print(f"    worst: protein={worst[0]} pos={worst[1]} col={worst[2]} diff={worst[3]:.6g}")
    print(f"  total pred label mismatches (shared ions): {max_pred_mismatch}")
    if max_prob_diff <= atol and max_pred_mismatch == 0 and only_ours == 0 and only_ref == 0:
        print("  PASS: outputs match reference within tolerance.")
    else:
        print(f"  NOTE: differences may reflect checkpoint / ESM dump version; inspect CSVs.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fasta",
        default="/project/SCCC/Cong_lab/s441865/Catalytic/dataset/setB_test.fasta",
    )
    parser.add_argument(
        "--esm650m-dir",
        default="/project/SCCC/Cong_lab/s441865/Catalytic/dataset/esm2_embeddings_setB_test_650M33",
    )
    parser.add_argument(
        "--ckpt",
        default="/project/SCCC/Cong_lab/s441865/Catalytic/m-ionic/checkpoints/esm2_t33_650M_UR50D_setB_fold1.pt",
    )
    parser.add_argument(
        "--models-py",
        default="/project/SCCC/Cong_lab/s441865/Catalytic/m-ionic/multilabel/models.py",
    )
    parser.add_argument(
        "--out-csv",
        default=str(REPO / "Results" / "mionic_runtime_setB_test_predictions.csv"),
    )
    parser.add_argument(
        "--reference",
        default="/project/SCCC/Cong_lab/s441865/Catalytic/m-ionic/results/MIonic_all_results_setB.csv",
        help="Optional reference CSV for numeric comparison.",
    )
    parser.add_argument("--max-proteins", type=int, default=None, help="Smoke-test limit.")
    parser.add_argument("--device", default=None, help="cuda | cpu (default: auto)")
    args = parser.parse_args()

    fasta = Path(args.fasta)
    esm650m_dir = Path(args.esm650m_dir)
    out_csv = Path(args.out_csv)

    seqs = parse_fasta(fasta)
    protein_ids = sorted(seqs.keys())
    if args.max_proteins is not None:
        protein_ids = protein_ids[: args.max_proteins]

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Proteins to process: {len(protein_ids)}")

    model = mio.get_mionic_model(args.ckpt, device, models_py=args.models_py)

    all_rows: list[dict] = []
    skipped = []
    for i, pid in enumerate(protein_ids, 1):
        seq = seqs[pid]
        try:
            esm650 = mio.load_esm650m_embeddings(str(esm650m_dir), pid)
        except FileNotFoundError as exc:
            skipped.append((pid, str(exc)))
            continue

        if esm650.shape[0] < len(seq):
            skipped.append((pid, f"ESM len {esm650.shape[0]} < seq len {len(seq)}"))
            continue

        feat = mio.compute_mionic_features(esm650, model, device)
        n = min(len(seq), feat.shape[0])
        all_rows.extend(features_to_rows(pid, seq[:n], feat[:n]))

        if i % 50 == 0 or i == len(protein_ids):
            print(f"  [{i}/{len(protein_ids)}] {pid}  rows_so_far={len(all_rows)}")

    write_csv(out_csv, all_rows)
    print(f"\nWrote {len(all_rows)} residue rows -> {out_csv}")
    if skipped:
        print(f"Skipped {len(skipped)} proteins:")
        for pid, reason in skipped[:10]:
            print(f"  {pid}: {reason}")

    ref = Path(args.reference)
    if ref.is_file():
        compare_with_reference(out_csv, ref)
    else:
        print(f"No reference CSV at {ref}; skipped comparison.")


if __name__ == "__main__":
    main()
