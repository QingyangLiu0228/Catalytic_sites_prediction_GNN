#!/usr/bin/env python
"""V100s gate: full-length training/backward and longest test-chain inference."""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import yaml

from data_epoch_schedule import load_entry
from data_protein_loss import collate_proteins, residue_budget_batches
from gnn_post_bilstm import build_epoch_model, epoch_forward
from train_epoch_c0 import path, prepare, write_json
from utils import set_seed
from epoch_objective import epoch_objective, validate_objective


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/epoch_c0_post_bilstm.yaml")
    args = parser.parse_args()
    torch.set_num_threads(8)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU probe requires CUDA")
    config_path = path(args.config)
    cfg = yaml.safe_load(config_path.read_text())
    validate_objective(cfg)
    set_seed(cfg["seed"])
    schedule, positive, negative = prepare(cfg)
    all_train = [entry for group in schedule for entry in group]
    longest = max(all_train, key=lambda e: len(e.sequence))
    indices = residue_budget_batches([len(e.sequence) for e in schedule[0]], cfg["residue_budget"],
                                      random.Random(cfg["seed"] * 1000 + 1))
    # Exercise both a full residue-budget batch and the maximum chain length.
    candidates = [idx for idx in indices if len(idx) > 1 and
                  sum(len(schedule[0][i].sequence) for i in idx) <= cfg["residue_budget"]]
    full_batch = max(candidates, key=lambda idx: sum(len(schedule[0][i].sequence) for i in idx))
    cases = [("longest_training_chain", [longest], True),
             ("full_budget_training_batch", [schedule[0][i] for i in full_batch], True),
             ("longest_test_enzyme", [max(positive, key=lambda e: len(e.sequence))], False),
             ("longest_test_nonenzyme", [max(negative, key=lambda e: len(e.sequence))], False)]
    model = build_epoch_model(cfg).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    report = dict(gpu=torch.cuda.get_device_name(), cases=[], config=str(config_path),
                  config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest())
    for name, group, training in cases:
        started = time.monotonic()
        model.train(training)
        batch = collate_proteins([load_entry(e) for e in group],
                                 delta=cfg.get("ranking", {}).get("exclude_radius"))
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = epoch_forward(model, batch, "cuda")
            if tuple(logits.shape) != (sum(len(e.sequence) for e in group), 2):
                raise RuntimeError("Incomplete chain outputs")
            if not torch.isfinite(logits).all():
                raise RuntimeError("Nonfinite logits")
            if training:
                loss, components = epoch_objective(logits, batch, cfg)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                loss.backward()
                for prefix in ("conv1", "chain_lstm"):
                    if not any(p.grad is not None and p.grad.abs().sum() > 0
                               for n, p in model.named_parameters() if n.startswith(prefix)):
                        raise RuntimeError(f"Missing gradient: {prefix}")
                if cfg.get("ranking") and components["rank_pairs"] == 0:
                    raise RuntimeError("Ranking probe did not exercise valid positive-negative pairs")
                if cfg["model"].get("classifier_type") == "independent":
                    for head in (model.classifier.catalytic, model.classifier.binding):
                        if not any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters()):
                            raise RuntimeError("Independent head has no gradient")
                optimizer.step()
        torch.cuda.synchronize()
        row = dict(case=name, ids=[e.pid for e in group], lengths=[len(e.sequence) for e in group],
                   training=training, peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
                   peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
                   seconds=time.monotonic() - started)
        if training:
            row["loss_components"] = components
        report["cases"].append(row)
        print(json.dumps(row), flush=True)
        del logits, batch
        if training:
            del loss
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    output = path(cfg["output"]).parent / "gpu_probe.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report["passed"] = True
    write_json(output, report)
    print("POST_BILSTM_GPU_PROBE_OK", flush=True)


if __name__ == "__main__":
    main()
