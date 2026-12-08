#!/usr/bin/env python
"""Export final models' complete residue predictions and ensemble probabilities."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gnn_post_bilstm import build_epoch_model
from train_epoch_c0 import evaluate, metrics, path, prepare, write_json


def combine(caches, seeds, output):
    """Reject mismatched chains, residue ordering, sequences or labels before averaging."""
    if len(caches) != len(seeds) or len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Need at least two distinct seeds and one cache per seed")
    fields = ("protein_ids", "offsets", "residue_ids", "protein_y", "sequence_sha256", "y")
    first = None
    total = None
    for cache in caches:
        with np.load(cache, allow_pickle=False) as data:
            current = {key: data[key] for key in fields}
            p = data["p"].astype(np.float64)
        offsets = current["offsets"]
        if (offsets[0] != 0 or offsets[-1] != len(p) or np.any(np.diff(offsets) <= 0) or
                len(offsets) != len(current["protein_ids"]) + 1 or
                len(current["protein_y"]) != len(current["protein_ids"]) or
                len(current["sequence_sha256"]) != len(current["protein_ids"]) or
                len(current["residue_ids"]) != len(p) or len(current["y"]) != len(p) or
                not np.isfinite(p).all() or np.any((p < 0) | (p > 1))):
            raise ValueError(f"Malformed residue cache: {cache}")
        if first is None:
            first, total = current, p
        else:
            for key in fields:
                if not np.array_equal(first[key], current[key]):
                    raise ValueError(f"Ensemble alignment mismatch: {key} in {cache}")
            total += p
    mean = total / len(seeds)
    offsets, protein_y = first["offsets"], first["protein_y"]
    scores = np.array([mean[a:b].max() for a, b in zip(offsets[:-1], offsets[1:])])
    enzyme_residues = np.repeat(protein_y == 1, np.diff(offsets))
    result = dict(seeds=list(seeds), members=len(seeds),
                  method="Equal mean of residue sigmoid probabilities; protein score = max of mean residue probabilities",
                  protein=metrics(protein_y, scores),
                  residue=metrics(first["y"][enzyme_residues], mean[enzyme_residues]),
                  residue_all=metrics(first["y"], mean),
                  enzymes=int((protein_y == 1).sum()), nonenzymes=int((protein_y == 0).sum()),
                  enzyme_residues=int(enzyme_residues.sum()), total_residues=len(mean),
                  catalytic_residues=int(first["y"].sum()))
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "all_residue_scores.npz", p=mean, **first)
    with (output / "protein_scores.tsv").open("w") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["protein_id", "is_enzyme", "score"])
        writer.writerows(zip(first["protein_ids"], protein_y, scores))
    write_json(output / "test_metrics.json", result)
    return result


def digest(file):
    checksum = hashlib.sha256()
    with file.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "Results/epoch_c0_post_bilstm")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026, 7, 3407])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate ensemble seeds")
    torch.set_num_threads(8)
    if not torch.cuda.is_available():
        raise RuntimeError("Complete checkpoint inference requires CUDA")
    exports = args.root / "ensemble_predictions"
    exports.mkdir(parents=True, exist_ok=True)
    positive = negative = reference_cfg = reference_audit = None
    caches, provenance = [], []
    for seed in args.seeds:
        checkpoint = args.root / f"seed{seed}/final_model.pt"
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if ck.get("seed", ck["cfg"]["seed"]) != seed:
            raise ValueError(f"Seed mismatch in {checkpoint}")
        if ck["epoch"] != 20:
            raise ValueError(f"Expected final epoch 20: {checkpoint}")
        cfg = ck["cfg"]
        if reference_cfg is None:
            reference_cfg, reference_audit = cfg, ck["dataset_audit"]
            schedule, positive, negative = prepare({**cfg, "init_checkpoint": None})
            actual = [hashlib.sha256("\n".join(e.pid for e in g).encode()).hexdigest() for g in schedule]
            if actual != reference_audit["training_id_sha256"]:
                raise ValueError("Current training schedule differs from checkpoint")
        else:
            for key in ("model", "sequence_context", "dataset_root", "test_root"):
                if cfg.get(key) != reference_cfg.get(key):
                    raise ValueError(f"Different experiment config ({key}): {checkpoint}")
            if ck["dataset_audit"]["training_id_sha256"] != reference_audit["training_id_sha256"]:
                raise ValueError(f"Different training schedule: {checkpoint}")
        identity = dict(seed=seed, checkpoint=str(checkpoint.resolve()), checkpoint_sha256=digest(checkpoint),
                        test_sequences_sha256=hashlib.sha256("\n".join(e.pid + ":" + e.sequence
                            for e in positive + negative).encode()).hexdigest(),
                        test_labels_sha256=hashlib.sha256(json.dumps(
                            [(e.pid, sorted(e.cat)) for e in positive + negative]).encode()).hexdigest())
        destination = exports / f"seed{seed}"
        cache = destination / "all_residue_scores.npz"
        stamp = destination / "provenance.json"
        if not (cache.is_file() and stamp.is_file() and json.loads(stamp.read_text()) == identity):
            destination.mkdir(parents=True, exist_ok=True)
            model = build_epoch_model(cfg).cuda()
            model.load_state_dict(ck["model_state_dict"], strict=True)
            evaluated = evaluate(model, positive, negative, "cuda", cfg["residue_budget"], destination)
            previous = json.loads((checkpoint.parent / "test_metrics.json").read_text())
            for task in ("protein", "residue"):
                for metric in ("AP", "AUROC"):
                    if abs(evaluated[task][metric] - previous[task][metric]) > 1e-4:
                        raise ValueError(f"Reexport differs from saved metrics: seed {seed}, {task} {metric}")
            write_json(stamp, identity)
            del model
            torch.cuda.empty_cache()
        caches.append(cache)
        provenance.append(identity)
        print(f"Complete residue predictions ready for seed {seed}", flush=True)
    output = args.output or args.root / f"ensemble_{len(args.seeds)}seeds"
    report = combine(caches, args.seeds, output)
    write_json(output / "provenance.json", provenance)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
