#!/usr/bin/env python
"""Finalize five-seed variants from complete training caches, without reinference."""
import argparse
import csv
import fcntl
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ensemble_epoch_c0 import combine, digest
from train_epoch_c0 import metrics, write_json

SEEDS = (42, 123, 2026, 7, 3407)


def finalize(root, baseline=ROOT / "Results/epoch_c0_post_bilstm", if_ready=False):
    with (root / ".finalize.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (root / "summary.json").is_file():
            return json.loads((root / "summary.json").read_text())
        required = ("test_metrics.json", "all_residue_scores.npz", "history.json", "final_model.pt",
                    "dataset_audit.json", "config.json")
        missing = [str(root / f"seed{s}" / name) for s in SEEDS for name in required
                   if not (root / f"seed{s}" / name).is_file()]
        if missing:
            if if_ready:
                print(f"Waiting for other seeds ({len(missing)} files missing)", flush=True)
                return
            raise FileNotFoundError(str(missing))
        rows, caches, provenance = [], [], []
        reference = reference_config = None
        for seed in SEEDS:
            folder = root / f"seed{seed}"
            report = json.loads((folder / "test_metrics.json").read_text())
            history = json.loads((folder / "history.json").read_text())
            if [h["epoch"] for h in history] != list(range(1, 21)):
                raise ValueError(f"Incomplete training for seed {seed}")
            config = json.loads((folder / "config.json").read_text())
            canonical_config = {k: v for k, v in config.items() if k not in ("seed", "output")}
            audit = json.loads((folder / "dataset_audit.json").read_text())
            if reference is None:
                reference, reference_config = audit, canonical_config
            if canonical_config != reference_config or audit["training_id_sha256"] != reference["training_id_sha256"]:
                raise ValueError(f"Seed {seed} has a different experiment or schedule")
            old_audit = json.loads((baseline / f"seed{seed}/dataset_audit.json").read_text())
            if old_audit["training_id_sha256"] != audit["training_id_sha256"]:
                raise ValueError(f"Seed {seed}: baseline training schedule differs")
            cache = folder / "all_residue_scores.npz"
            with np.load(cache, allow_pickle=False) as data:
                p, y, offsets = data["p"], data["y"], data["offsets"]
                inside = np.repeat(data["protein_y"] == 1, np.diff(offsets))
                protein_p = [p[a:b].max() for a, b in zip(offsets[:-1], offsets[1:])]
                actual = dict(protein=metrics(data["protein_y"], protein_p),
                              residue=metrics(y[inside], p[inside]), residue_all=metrics(y, p))
            for task in ("protein", "residue"):
                for metric in ("AP", "AUROC"):
                    if abs(actual[task][metric] - report[task][metric]) > 1e-4:
                        raise ValueError(f"Seed {seed}: cached predictions do not match reported metrics")
            row = dict(seed=seed, **{f"{task}_{metric}": value for task, values in actual.items()
                                    for metric, value in values.items()})
            rows.append(row)
            caches.append(cache)
            provenance.append(dict(seed=seed, checkpoint_sha256=digest(folder / "final_model.pt"),
                                   predictions=str(cache.resolve())))
        ensemble_dir = root / "ensemble_5seeds"
        ensemble = (json.loads((ensemble_dir / "test_metrics.json").read_text())
                    if (ensemble_dir / "test_metrics.json").is_file() else combine(caches, SEEDS, ensemble_dir))
        write_json(ensemble_dir / "provenance.json", provenance)
        aggregate = {key: dict(mean=statistics.mean(row[key] for row in rows),
                               sample_std=statistics.stdev(row[key] for row in rows)) for key in rows[0] if key != "seed"}
        paired = {}
        for task in ("protein", "residue"):
            for metric in ("AP", "AUROC"):
                key = f"{task}_{metric}"
                delta = [row[key] - json.loads((baseline / f"seed{row['seed']}/test_metrics.json").read_text())[task][metric]
                         for row in rows]
                paired[key] = dict(mean=statistics.mean(delta), sample_std=statistics.stdev(delta))
        with (root / "per_seed_metrics.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        result = dict(seeds=list(SEEDS), per_seed=rows, aggregate=aggregate, ensemble=ensemble,
                      paired_delta_vs_post_bilstm=paired,
                      note="Sample SD across seeds; same-seed paired deltas; no test-based model selection or significance claim")
        write_json(root / "summary.json", result)
        print(json.dumps(result), flush=True)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--if-ready", action="store_true")
    args = parser.parse_args()
    finalize(args.root, if_ready=args.if_ready)
