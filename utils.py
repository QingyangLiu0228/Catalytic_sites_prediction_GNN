#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
utils.py

Configuration / I/O / logging helpers for the GNN catalytic site prediction
pipeline. No ML logic lives here.
"""

import json
import logging
import os
import random
from argparse import Namespace
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml


# ============================================================================
# Config loading
# ============================================================================

def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into `base`. `override` wins on conflicts.

    Lists are replaced wholesale (not merged element-wise).
    """
    out = deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def load_config(config_path: str) -> dict:
    """Load a YAML config. If it is not `default.yaml`, merge it on top of
    `default.yaml` from the same directory.

    Mirrors the behaviour of utils.load_config in the 3D CNN sibling repo.
    """
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f) or {}

    # If we are loading a non-default config, merge on top of default.yaml
    default_path = config_path.parent / "default.yaml"
    if config_path.name != "default.yaml" and default_path.is_file():
        with open(default_path, "r") as f:
            default_cfg = yaml.safe_load(f) or {}
        cfg = _deep_merge(default_cfg, cfg)

    return cfg


def dict_to_namespace(d):
    """Recursively convert a dict to argparse.Namespace so we can write
    `cfg.model.hidden_channels` instead of `cfg["model"]["hidden_channels"]`.
    """
    if isinstance(d, dict):
        return Namespace(**{k: dict_to_namespace(v) for k, v in d.items()})
    if isinstance(d, list):
        return [dict_to_namespace(v) for v in d]
    return d


def namespace_to_dict(ns):
    """Inverse of dict_to_namespace, used to dump the merged config to YAML."""
    if isinstance(ns, Namespace):
        return {k: namespace_to_dict(v) for k, v in vars(ns).items()}
    if isinstance(ns, list):
        return [namespace_to_dict(v) for v in ns]
    return ns


def save_config_snapshot(cfg_dict: dict, run_dir: Path, run_stamp: str) -> Path:
    """Write the (post-merge) config to run_dir/config_<stamp>.yaml."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / f"config_{run_stamp}.yaml"
    with open(out, "w") as f:
        yaml.safe_dump(cfg_dict, f, sort_keys=False)
    return out


# ============================================================================
# Logging
# ============================================================================

def setup_logging(run_dir: Path, run_stamp: str, name: str = "training") -> logging.Logger:
    """Configure a file+stream logger rooted at run_dir/<name>_<stamp>.log."""
    run_dir = Path(run_dir)
    log_file = run_dir / f"{name}_{run_stamp}.log"

    # Reset existing handlers to avoid duplicate lines on multi-seed runs
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ],
    )
    return logging.getLogger(__name__)


def write_jsonl_line(path, entry: dict) -> None:
    """Append one JSON object as a line to `path`. Creates file if missing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        json.dump(entry, f, ensure_ascii=False)
        f.write("\n")


# ============================================================================
# Reproducibility
# ============================================================================

def set_seed(seed: int) -> None:
    """Set all random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================================
# Run directory / timestamp
# ============================================================================

def create_run_directory(base_dir, seed: int) -> Path:
    """Create and return Results/run_seed<seed>/."""
    run_dir = Path(base_dir) / f"run_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def new_run_artifact_stem() -> str:
    """Wall-clock timestamp shared across all artifacts of a single run.
    Format: YYYYMMDD_HHMMSS.
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def find_latest_best_model(run_dir) -> Path:
    """Return the most recent best_model_*.pt in run_dir, sorted by timestamp
    embedded in the filename. Raises FileNotFoundError if none exists.
    """
    run_dir = Path(run_dir)
    candidates = sorted(run_dir.glob("best_model_*.pt"))
    if not candidates:
        raise FileNotFoundError(
            f"No best_model_*.pt found in {run_dir}. "
            "Did training finish without producing a checkpoint?"
        )
    return candidates[-1]


def stamp_from_ckpt_path(ckpt_path) -> str:
    """Extract '20260101_120000' from '.../best_model_20260101_120000.pt'."""
    name = Path(ckpt_path).stem  # best_model_20260101_120000
    parts = name.split("_")
    if len(parts) < 3:
        return new_run_artifact_stem()
    return "_".join(parts[-2:])  # "20260101_120000"
