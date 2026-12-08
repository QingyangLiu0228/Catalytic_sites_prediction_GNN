#!/usr/bin/env python
"""Train C0 on epoch_01..epoch_N; evaluate the final model on epoch_test.

The held-out test/nonenzyme data never select checkpoints or class weights.
No validation-based checkpoint selection: final_model.pt is the scheduled final epoch.
Only a few proteins are loaded at a time; no in-memory cache across epochs.
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F

from data_epoch_schedule import annotations, entries, fasta_records, load_entry, site_csv
from data_protein_loss import collate_proteins, residue_budget_batches
from gnn_post_bilstm import build_epoch_model, epoch_forward
from epoch_objective import epoch_objective, validate_objective
from gnn import catalytic_prob
from utils import set_seed

ROOT = Path(__file__).resolve().parent


def path(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def write_json(destination, value):
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(destination)


def prepare(cfg):
    schedule = []
    for i in range(1, cfg["epochs"] + 1):
        folder = path(cfg["dataset_root"]) / f"epoch_{i:02d}"
        sequences = {r.id: str(r.seq) for r in fasta_records(folder / "training.fasta")}
        cat = site_csv(folder / "catalytic_sites.csv", sequences)
        bind = None
        if cfg["use_binding"]:
            bind = site_csv(folder / "binding_sites.csv", sequences)
            # This CSV lists known positives only, matching the existing C0 convention.
            bind = {pid: bind.get(pid, set()) for pid in sequences}
        schedule.append(entries(folder, "training.fasta", cat, bind))
    test_root = path(cfg["test_root"])
    test_cat = annotations(test_root / "test/catalytic_annotations.tsv")
    positive = entries(test_root / "test", "test.fasta", test_cat)
    negative = entries(test_root / "nonenzyme", "nonenzyme.fasta", {}, nonenzyme=True)
    train_ids = {e.pid for group in schedule for e in group}
    train_seq = {e.sequence for group in schedule for e in group}
    test_entries = positive + negative
    if len({e.pid for e in test_entries}) != len(test_entries):
        raise ValueError("Test enzyme/nonenzyme IDs overlap")
    if {e.sequence for e in positive} & {e.sequence for e in negative}:
        raise ValueError("Test enzyme/nonenzyme sequences overlap")
    overlap = [e.pid for e in test_entries if e.pid in train_ids or e.sequence in train_seq]
    if overlap:
        raise ValueError(f"Training/test ID or exact sequence overlap: {overlap[:10]}")
    # Do not reuse a parent that saw these test sequences under an older split.
    if cfg.get("init_checkpoint"):
        ck = torch.load(path(cfg["init_checkpoint"]), map_location="cpu", weights_only=False)
        parent_cfg = ck["cfg"]
        if parent_cfg.get("epoch_schedule"):
            raise ValueError("Use --evaluate-only for schedule checkpoints; resume training is not supported")
        parent_train = Path(parent_cfg["dataset"]["setB"]["pdb_dir"]).parent / "sequences.fasta"
        if not parent_train.is_file():
            raise ValueError(f"Cannot audit initialization training sequences: {parent_train}")
        parent_sequences = {str(r.seq) for r in fasta_records(parent_train)}
        old_overlap = [e.pid for e in test_entries if e.sequence in parent_sequences]
        if old_overlap:
            raise ValueError(f"Initialization previously saw test sequences: {old_overlap[:10]}; use scratch")
    return schedule, positive, negative


def batches(group, budget, rng=None):
    for idx in residue_budget_batches([len(e.sequence) for e in group], budget, rng):
        yield [load_entry(group[i]) for i in idx]


def metrics(y, p):
    if len(set(y)) != 2:
        raise ValueError("Both classes required for evaluation")
    return dict(AP=float(average_precision_score(y, p)), AUROC=float(roc_auc_score(y, p)))


@torch.no_grad()
def evaluate(model, positive, negative, device, budget, output, label_mode="multilabel"):
    model.eval()
    protein_y, protein_p, residue_y, residue_p = [], [], [], []
    all_p, all_y, all_ids, all_resids, sequence_hashes, offsets = [], [], [], [], [], [0]
    sequences = {entry.pid: entry.sequence for entry in positive + negative}
    with (output / "protein_scores.tsv").open("w") as handle:
        handle.write("protein_id\tis_enzyme\tscore\n")
        for group, label in ((positive, 1), (negative, 0)):
            for recs in batches(group, budget):
                batch = collate_proteins(recs)
                p = catalytic_prob(epoch_forward(model, batch, device), label_mode).cpu().numpy()
                offset = 0
                for rec in recs:
                    values = p[offset:offset + rec.n]
                    score = float(values.max())
                    handle.write(f"{rec.pid}\t{label}\t{score:.10g}\n")
                    protein_y.append(label)
                    protein_p.append(score)
                    all_ids.append(rec.pid)
                    sequence_hashes.append(hashlib.sha256(sequences[rec.pid].encode()).hexdigest())
                    all_p.append(values)
                    all_y.append((rec.y == 1).numpy())
                    all_resids.append(rec.res_ids)
                    offsets.append(offsets[-1] + rec.n)
                    if label:
                        residue_y.extend((rec.y == 1).tolist())
                        residue_p.extend(values.tolist())
                    offset += rec.n
    np.savez_compressed(output / "test_residue_scores.npz", y=residue_y, p=residue_p)
    # Complete residue probabilities are required for max(mean(probabilities)) ensembling.
    with (output / "all_residue_scores.tmp").open("wb") as handle:
        np.savez_compressed(handle, p=np.concatenate(all_p), y=np.concatenate(all_y),
                            protein_ids=np.asarray(all_ids), offsets=np.asarray(offsets),
                            residue_ids=np.concatenate(all_resids), protein_y=np.asarray(protein_y),
                            sequence_sha256=np.asarray(sequence_hashes))
    (output / "all_residue_scores.tmp").replace(output / "all_residue_scores.npz")
    result = dict(protein=metrics(protein_y, protein_p), residue=metrics(residue_y, residue_p),
                  enzymes=len(positive), nonenzymes=len(negative), enzyme_residues=len(residue_y),
                  catalytic_residues=sum(residue_y), protein_score="max residue probability",
                  residue_scope="within test enzymes only")
    write_json(output / "test_metrics.json", result)
    print(json.dumps(result), flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/epoch_c0.yaml")
    ap.add_argument("--seed", type=int, help="override seed and use config output parent/seedN")
    ap.add_argument("--output", type=Path, help="fresh output directory")
    ap.add_argument("--check-only", action="store_true", help="audit all IDs, labels, asset paths and exact sequence overlap; no GPU")
    ap.add_argument("--evaluate-only", type=Path, help="evaluate an existing schedule checkpoint")
    args = ap.parse_args()
    cfg = yaml.safe_load(path(args.config).read_text())
    if args.seed is not None:
        cfg["seed"] = args.seed
        cfg["output"] = str(Path(cfg["output"]).parent / f"seed{args.seed}")
    if args.output is not None:
        cfg["output"] = str(args.output)
    if not 1 <= cfg["epochs"] <= 20 or cfg["residue_budget"] < 1:
        raise ValueError("epochs must be 1..20 and residue_budget must be positive")
    validate_objective(cfg)
    schedule, positive, negative = prepare(cfg)
    audit = dict(epochs=len(schedule), proteins_per_epoch=[len(g) for g in schedule],
                 unique_training_proteins=len({e.pid for g in schedule for e in g}),
                 enzymes=len(positive), nonenzymes=len(negative), exact_train_test_overlap=0,
                 binding_loss=cfg["use_binding"],
                 sequence_and_embedding_validation="performed on every protein when loaded",
                 training_id_sha256=[hashlib.sha256("\n".join(e.pid for e in g).encode()).hexdigest() for g in schedule])
    print(json.dumps(audit), flush=True)
    if args.check_only:
        return
    output = path(cfg["output"])
    # Fresh output avoids overwriting existing checkpoints and logs.
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", cfg)
    write_json(output / "dataset_audit.json", audit)
    set_seed(cfg["seed"])
    torch.set_num_threads(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_epoch_model(cfg).to(device)
    if args.evaluate_only:
        ck = torch.load(args.evaluate_only, map_location="cpu", weights_only=False)
        if (ck["cfg"]["model"] != cfg["model"] or
                ck["cfg"].get("sequence_context") != cfg.get("sequence_context")):
            raise ValueError("Evaluation architecture differs from checkpoint")
        if ck.get("dataset_audit", {}).get("training_id_sha256") != audit["training_id_sha256"]:
            raise ValueError("Evaluation config training schedule differs from checkpoint")
        model.load_state_dict(ck["model_state_dict"], strict=True)
        evaluate(model, positive, negative, device, cfg["residue_budget"], output)
        return
    if cfg.get("init_checkpoint"):
        if cfg.get("sequence_context"):
            raise ValueError("The post-GAT context experiment must initialize from scratch")
        ck = torch.load(path(cfg["init_checkpoint"]), map_location="cpu", weights_only=False)
        if ck["cfg"]["model"] != cfg["model"]:
            raise ValueError("Initialization architecture must match config model exactly")
        model.load_state_dict(ck["model_state_dict"], strict=True)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    history = []
    for epoch, group in enumerate(schedule, 1):
        started = time.monotonic()
        model.train()
        loss_sum = 0.0
        component_sums = dict(cat=0.0, bind=0.0, rank=0.0)
        rank_proteins = rank_pairs = 0
        steps = 0
        for recs in batches(group, cfg["residue_budget"], random.Random(cfg["seed"] * 1000 + epoch)):
            batch = collate_proteins(recs, delta=cfg.get("ranking", {}).get("exclude_radius"))
            logits = epoch_forward(model, batch, device)
            loss, components = epoch_objective(logits, batch, cfg)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss epoch {epoch}, step {steps}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach())
            for name in component_sums:
                component_sums[name] += components[name]
            rank_proteins += components["rank_proteins"]
            rank_pairs += components["rank_pairs"]
            steps += 1
            if steps % 25 == 0:
                print(f"epoch={epoch} step={steps} mean_loss={loss_sum / steps:.6f} "
                      f"cat={component_sums['cat']/steps:.6f} bind={component_sums['bind']/steps:.6f} "
                      f"rank={component_sums['rank']/steps:.6f}", flush=True)
        history.append(dict(epoch=epoch, proteins=len(group), steps=steps, mean_loss=loss_sum / steps,
                            seconds=time.monotonic() - started,
                            **{f"mean_{name}_loss": value / steps for name, value in component_sums.items()},
                            rank_proteins=rank_proteins, rank_pairs=rank_pairs))
        write_json(output / "history.json", history)
        # Keep one rolling checkpoint, including Adam state for provenance.
        checkpoint = dict(model_state_dict=model.state_dict(), optimizer_state_dict=opt.state_dict(),
                          cfg={**cfg, "epoch_schedule": True}, epoch=epoch, dataset_audit=audit,
                          model_class=type(model).__name__)
        temp = output / "last_model.tmp"
        torch.save(checkpoint, temp)
        temp.replace(output / "last_model.pt")
        print(json.dumps(history[-1]), flush=True)
    (output / "last_model.pt").replace(output / "final_model.pt")
    evaluate(model, positive, negative, device, cfg["residue_budget"], output)


if __name__ == "__main__":
    main()
