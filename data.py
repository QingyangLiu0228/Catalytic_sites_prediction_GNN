#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
data.py

PDB + ESM-2 -> per-residue micro-environment graphs.

Pipeline:
    1. For each PDB chain, parse residues with a CA atom.
    2. Load ESM-2 embeddings (layer from cfg.dataset.esm_layer, [L, 2560])
       keyed by sequence stem.
    3. PDB/ESM alignment matches the CNN code: UniProt-aligned numbering is
       1-indexed in the PDB as ``resid``; embedding rows are indexed by
       ``resid - 1``. A protein is kept iff ``max(resid)`` over standard
       residues in the chain is <= ``ESM_length`` (not ``num_CA == len(ESM)``).
    4. For each residue i, build a subgraph of all neighbours within
       `distance_threshold` Angstroms. The focal residue is local index 0.
    5. Edges carry [dx, dy, dz, dist, within] as edge_attr (kept for
       future use; the current GAT/GCN models do not consume edge_attr).
    6. ResidueGraphDataset flattens all per-residue subgraphs into one list.
    7. make_balanced_dataset() down-samples negatives to a 1:k_neg ratio.
"""

import os
import random
from pathlib import Path

import numpy as np
import torch
from Bio.PDB import PDBParser
from torch_geometric.data import Data
from torch.utils.data import Dataset as TorchDataset


# ============================================================================
# Constants
# ============================================================================

AA_3to1_dict = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
}


# ============================================================================
# Dataset-specific naming helpers
# ============================================================================

def get_cur_id(pdb_name: str, dataset_name: str) -> str:
    """Identifier used to look up labels in the catalytic-site CSV."""
    if dataset_name == "setB":
        return pdb_name + "_A"
    return pdb_name  # setA: filename already includes chain (e.g. "12as_A")


def get_esm_stem(pdb_name: str, dataset_name: str) -> str:
    """Stem of the ESM .pt file: 'sp|<stem>|esm.pt'."""
    return pdb_name  # same convention for both setA and setB


def get_chain(pdb_name: str, dataset_name: str) -> str:
    """Extract the chain ID from the PDB filename stem.
    setA: '12as_A' -> 'A', '1a05_B' -> 'B'  (chain is after last '_')
    setB: 'A0A009IHW8' -> 'A'                (always chain A)
    """
    if dataset_name == "setA":
        return pdb_name.rsplit("_", 1)[-1]
    return "A"


def get_pdb_4letter(pdb_name: str, dataset_name: str) -> str:
    """Return just the PDB 4-letter code (no chain). Used for sample_ids.
    setA: '12as_A' -> '12as'
    setB: 'A0A009IHW8' -> 'A0A009IHW8' (UniProt id, no chain in name)
    """
    if dataset_name == "setA":
        return pdb_name.rsplit("_", 1)[0]
    return pdb_name


# ============================================================================
# Label loading
# ============================================================================

def load_all_labels(label_csv: str, sep: str, has_header: bool) -> dict:
    """Read the catalytic-site label file once into a nested dict:
        { 'A0A009IHW8_A': {208: 'GLU', ...}, ... }

    Works for tab-separated/no-header (setA) and comma-separated/with-header
    (setB) formats.
    """
    label_index = {}
    with open(label_csv, "r") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            if i == 0 and has_header:
                continue
            parts = line.split(sep)
            if len(parts) < 3:
                continue
            pdb_chain = parts[0].strip()
            try:
                res_num = int(parts[1].strip())
            except ValueError:
                continue
            aa = parts[2].strip()
            label_index.setdefault(pdb_chain, {})[res_num] = aa
    return label_index


# ============================================================================
# ESM file loading
# ============================================================================

def esm_tensor_from_record(esm_record: dict, esm_layer: int) -> torch.Tensor:
    """Return the (L, D) embedding tensor for one layer from an ESM .pt payload.

    Supports both top-level ``representations`` and the nested variant where
    the first value holds ``representations``.
    """
    if "representations" in esm_record:
        reps = esm_record["representations"]
    else:
        reps = next(iter(esm_record.values()))["representations"]
    if esm_layer not in reps:
        raise KeyError(
            f"ESM layer {esm_layer} missing in file "
            f"(available: {sorted(reps.keys())})"
        )
    return reps[esm_layer]


def max_standard_residue_id(chain_obj) -> int:
    """Largest PDB ``resid`` among standard residues (``het == ' '``).

    Same criterion as Catalytic_sites_setA_3dcnn ``compare_pdb_esm_lengths``:
    embeddings are valid for residue numbers ``1 .. max_rid`` iff
    ``max_rid <= ESM_length``.
    """
    max_rid = 0
    for residue in chain_obj:
        het, resid, _icode = residue.get_id()
        if het == ' ' and resid > max_rid:
            max_rid = resid
    return max_rid


# ============================================================================
# Single-protein graph construction
# ============================================================================

def build_residue_graph(pdb_file: str,
                        label_dict: dict,
                        chain: str,
                        distance_threshold: float,
                        pdb_dir: str,
                        esm_dir: str,
                        dataset_name: str,
                        esm_layer: int,
                        graph_type: str = "full",
                        binding_dict: dict = None):
    """Build per-residue micro-environment subgraphs for one protein.

    Args:
        pdb_file:          filename (e.g. "1abc_A.pdb")
        label_dict:        {res_num: 1, ...} for catalytic residues
        binding_dict:      {res_num: 1, ...} for binding residues (class 2).
                           Catalytic takes priority for residues in both.
        chain:             chain ID
        distance_threshold: CA-CA distance cutoff in Angstroms
        pdb_dir, esm_dir:  paths to PDB and ESM directories
        dataset_name:      "setA" | "setB"
        esm_layer:         ESM-2 3B representation index (must exist in each .pt)
        graph_type:        "full" (all-pairs within sphere) or
                           "partial" (focal-only edges within sphere)

    Returns:
        list[Data]  — one PyG Data object per residue (focal at local index 0)
        or None on failure (with a printed reason)
    """
    pdb_dir = str(pdb_dir).rstrip("/") + "/"
    esm_dir = str(esm_dir).rstrip("/") + "/"

    pdb_name = pdb_file.split(".")[0]

    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure(pdb_name, pdb_dir + pdb_file)
    except Exception as e:
        print(f"[SKIP] {pdb_name}: PDB parse error -- {e}")
        return None

    # ---- ESM embeddings -------------------------------------------------
    esm_stem = get_esm_stem(pdb_name, dataset_name)
    esm_file = f"{esm_dir}sp|{esm_stem}|esm.pt"
    try:
        esm_record = torch.load(esm_file, map_location="cpu")
        esm_embeddings = esm_tensor_from_record(esm_record, esm_layer)
    except FileNotFoundError:
        print(f"[SKIP] ESM file not found: {esm_file}")
        return None
    except Exception as e:
        print(f"[SKIP] {pdb_name}: ESM load error -- {e}")
        return None

    # ---- Residues + CA coords ------------------------------------------
    if chain not in structure[0]:
        print(f"[SKIP] {pdb_name}: chain '{chain}' not found")
        return None
    chain_obj = structure[0][chain]

    res_ids, res_names, coords = [], [], []
    for residue in chain_obj:
        het, resid, _icode = residue.get_id()
        if het != ' ' or "CA" not in residue:
            continue
        coords.append(residue["CA"].get_coord())
        res_ids.append(resid)
        res_names.append(residue.get_resname())

    N = len(res_ids)
    if N == 0:
        print(f"[SKIP] {pdb_name}: no standard residues with CA")
        return None
    coords = np.array(coords, dtype=np.float32)  # [N, 3]

    esm_len = esm_embeddings.shape[0]
    max_rid_standard = max_standard_residue_id(chain_obj)
    if max_rid_standard > esm_len:
        print(
            f"[SKIP] {pdb_name}: max_std_resid={max_rid_standard} > ESM_len={esm_len}"
        )
        return None

    for rid in res_ids:
        if rid < 1 or rid > esm_len:
            print(
                f"[SKIP] {pdb_name}: CA residue rid={rid} outside ESM range [1,{esm_len}]"
            )
            return None

    # ---- Node features + labels ----------------------------------------
    # CNN-style: row ``rid - 1`` (handles N != len(ESM), e.g. missing residues /
    # insertion splits). Multiple rows with same ``rid`` share one embedding.
    idx = torch.tensor([r - 1 for r in res_ids], dtype=torch.long)
    node_features = esm_embeddings.float()[idx]  # [N, D]
    binding_dict = binding_dict or {}
    # 3-class labels: 1=catalytic, 2=binding, 0=other. Catalytic wins ties.
    labels = torch.tensor(
        [
            1 if res_id in label_dict
            else (2 if res_id in binding_dict else 0)
            for res_id in res_ids
        ],
        dtype=torch.long,
    )

    # ---- Pairwise CA distance matrix (computed once) -------------------
    coord_tensor = torch.tensor(coords, dtype=torch.float32)
    diff = coord_tensor.unsqueeze(0) - coord_tensor.unsqueeze(1)  # [N, N, 3]
    dist_matrix = diff.norm(dim=-1)                                # [N, N]

    pdb_4letter = get_pdb_4letter(pdb_name, dataset_name)

    graphs = []
    for i in range(N):
        # 1. Find neighbours within threshold (including focal i itself)
        neighbor_mask = dist_matrix[i] < distance_threshold
        neighbor_idx = neighbor_mask.nonzero(as_tuple=True)[0].tolist()

        # Reorder so focal i is first (local index 0)
        neighbor_idx = [i] + [j for j in neighbor_idx if j != i]
        M = len(neighbor_idx)

        # 2. Node features for the subgraph
        sub_x = node_features[neighbor_idx]  # [M, 2560]

        # 3. Build edges
        edge_src, edge_dst, edge_attrs = [], [], []
        if graph_type == "full":
            for li, ai in enumerate(neighbor_idx):
                for lj, aj in enumerate(neighbor_idx):
                    if li == lj:
                        continue
                    delta = coords[aj] - coords[ai]
                    dist = float(dist_matrix[ai, aj])
                    within = 1.0 if dist < distance_threshold else 0.0
                    edge_src.append(li)
                    edge_dst.append(lj)
                    edge_attrs.append([delta[0], delta[1], delta[2], dist, within])
        elif graph_type == "partial":
            for lj, aj in enumerate(neighbor_idx):
                if lj == 0:
                    continue
                delta_out = coords[aj] - coords[i]
                delta_in = coords[i] - coords[aj]
                dist = float(dist_matrix[i, aj])
                within = 1.0 if dist < distance_threshold else 0.0
                edge_src.append(0); edge_dst.append(lj)
                edge_attrs.append([delta_out[0], delta_out[1], delta_out[2], dist, within])
                edge_src.append(lj); edge_dst.append(0)
                edge_attrs.append([delta_in[0], delta_in[1], delta_in[2], dist, within])
        else:
            raise ValueError(f"Unknown graph_type: {graph_type!r}")

        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)

        graphs.append(Data(
            x=sub_x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=labels[i].unsqueeze(0),
            num_nodes=M,
            protein_id=pdb_name,                  # e.g. "12as_A"
            pdb_4letter=pdb_4letter,              # e.g. "12as"
            chain=chain,                           # e.g. "A"
            res_id=int(res_ids[i]),
            res_name=str(res_names[i]),
            focal_idx=0,
        ))

    return graphs


# ============================================================================
# Dataset
# ============================================================================

class ResidueGraphDataset(TorchDataset):
    """Flat list of all per-residue subgraphs across all proteins.

    Heads-up: graphs are pre-built in __init__, so RAM scales with
    (num_proteins) x (avg_residues) x (avg_neighbours^2) for graph_type="full".
    """

    def __init__(self,
                 pdb_files: list,
                 label_index: dict,
                 dataset_name: str,
                 distance_threshold: float,
                 pdb_dir: str,
                 esm_dir: str,
                 esm_layer: int,
                 graph_type: str = "full",
                 verbose: bool = True,
                 binding_label_index: dict = None):
        self.dataset_name = dataset_name
        self.binding_label_index = binding_label_index or {}
        self.pdb_dir = pdb_dir
        self.esm_dir = esm_dir
        self.esm_layer = esm_layer
        self.distance_threshold = distance_threshold
        self.graph_type = graph_type

        # Filter to those PDBs whose ESM file actually exists
        esm_dir_norm = str(esm_dir).rstrip("/") + "/"
        kept = []
        for f in pdb_files:
            stem = get_esm_stem(f.split(".")[0], dataset_name)
            esm_path = f"{esm_dir_norm}sp|{stem}|esm.pt"
            if os.path.exists(esm_path):
                kept.append(f)
        skipped = len(pdb_files) - len(kept)
        if verbose:
            print(
                f"  ResidueGraphDataset: {len(kept)} files registered "
                f"| {skipped} skipped (no ESM file)",
                flush=True,
            )

        self.pdb_files = kept

        # Pre-build all per-residue subgraphs
        self.graphs = []
        n_pdb = len(self.pdb_files)
        for pdb_i, pdb_file in enumerate(self.pdb_files):
            pdb_name = pdb_file.split(".")[0]
            chain = get_chain(pdb_name, dataset_name)
            cur_id = get_cur_id(pdb_name, dataset_name)
            cat_residues = label_index.get(cur_id, {})
            label_dict = {res_num: 1 for res_num in cat_residues}
            bind_residues = self.binding_label_index.get(cur_id, {})
            binding_dict = {res_num: 1 for res_num in bind_residues}

            result = build_residue_graph(
                pdb_file=pdb_file,
                label_dict=label_dict,
                chain=chain,
                distance_threshold=distance_threshold,
                pdb_dir=pdb_dir,
                esm_dir=esm_dir,
                dataset_name=dataset_name,
                esm_layer=esm_layer,
                graph_type=graph_type,
                binding_dict=binding_dict,
            )
            if result is not None:
                self.graphs.extend(result)
            if verbose and n_pdb > 0 and (pdb_i + 1) % 20 == 0:
                print(
                    f"    ... pre-building graphs: PDB {pdb_i + 1}/{n_pdb} "
                    f"(subgraphs so far={len(self.graphs)})",
                    flush=True,
                )

        if verbose:
            n_pos = sum(1 for g in self.graphs if g.y.item() == 1)
            n_bind = sum(1 for g in self.graphs if g.y.item() == 2)
            n_neg = len(self.graphs) - n_pos - n_bind
            print(
                f"  Total subgraphs: {len(self.graphs)}  "
                f"(catalytic={n_pos}, binding={n_bind}, other={n_neg})",
                flush=True,
            )

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]


# ============================================================================
# Balanced sampling
# ============================================================================

def make_balanced_dataset(dataset, k_neg: int, seed: int,
                          shuffle: bool = True, verbose: bool = True,
                          k_bind: int = 0) -> list:
    """Build a balanced list of subgraphs anchored on catalytic positives.

    For every catalytic positive (y==1):
        - keep the positive,
        - sample ``k_bind`` binding residues (y==2),
        - sample ``k_neg`` "other" residues (y==0).
    Sampling is without replacement when possible. When ``k_bind==0`` or no
    binding residues exist (e.g. setB test), this reduces to the original
    1:k_neg catalytic-vs-other balancing.

    Args:
        dataset: ResidueGraphDataset (uses .graphs)
        k_neg:   number of "other" (y==0) residues per catalytic positive
        seed:    rng seed (lets train and val use seed / seed+1000 like CNN)
        shuffle: whether to shuffle the final list
        verbose: print summary
        k_bind:  number of binding (y==2) residues per catalytic positive

    Returns:
        list[Data]. Returns an empty list if positives or "other" are absent.
    """
    rng = random.Random(seed)

    pos_indices = [i for i, g in enumerate(dataset.graphs) if g.y.item() == 1]
    neg_indices = [i for i, g in enumerate(dataset.graphs) if g.y.item() == 0]
    bind_indices = [i for i, g in enumerate(dataset.graphs) if g.y.item() == 2]

    if verbose:
        print(f"  Balanced sampling | seed={seed} | "
              f"catalytic={len(pos_indices)}, other={len(neg_indices)}, "
              f"binding={len(bind_indices)}, ratio 1:{k_bind}:{k_neg}")

    if len(pos_indices) == 0 or len(neg_indices) == 0:
        if verbose:
            print("  WARNING: missing catalytic or other residues — returning [].")
        return []

    n_neg_needed = len(pos_indices) * k_neg
    if n_neg_needed <= len(neg_indices):
        sampled_neg = rng.sample(neg_indices, n_neg_needed)
    else:
        if verbose:
            print(f"  Not enough 'other' ({len(neg_indices)}) for "
                  f"{n_neg_needed} needed -- sampling with replacement")
        sampled_neg = rng.choices(neg_indices, k=n_neg_needed)

    sampled_bind = []
    n_bind_needed = len(pos_indices) * k_bind
    if n_bind_needed > 0 and len(bind_indices) > 0:
        if n_bind_needed <= len(bind_indices):
            sampled_bind = rng.sample(bind_indices, n_bind_needed)
        else:
            sampled_bind = rng.choices(bind_indices, k=n_bind_needed)

    selected_indices = pos_indices + sampled_bind + sampled_neg
    if shuffle:
        rng.shuffle(selected_indices)

    balanced = [dataset.graphs[i] for i in selected_indices]

    if verbose:
        n_pos = sum(1 for g in balanced if g.y.item() == 1)
        n_bind = sum(1 for g in balanced if g.y.item() == 2)
        n_neg = len(balanced) - n_pos - n_bind
        print(f"  -> {len(balanced)} graphs "
              f"(catalytic={n_pos}, binding={n_bind}, other={n_neg})")

    return balanced


# ============================================================================
# Train/val split (protein-level)
# ============================================================================

def split_proteins_train_val(pdb_files: list, val_split: float, seed: int):
    """Split a list of PDB filenames into train/val by protein.

    Same protein never appears on both sides, which is the correct unit of
    splitting for residue-level prediction (residues from one chain share
    structural context).
    """
    if not 0.0 < val_split < 1.0:
        raise ValueError(f"val_split must be in (0, 1), got {val_split}")

    rng = random.Random(seed)
    files = list(pdb_files)
    rng.shuffle(files)

    n_val = max(1, int(round(len(files) * val_split)))
    val_files = files[:n_val]
    train_files = files[n_val:]
    return train_files, val_files


# ============================================================================
# One-shot factory
# ============================================================================

def _build_test_dataset(cfg):
    """Build only the held-out test dataset. Used by test.py to avoid
    re-building train/val (which can take >10 min on full setA)."""
    esm_layer = int(getattr(cfg.dataset, "esm_layer", 33))
    test_paths = cfg.dataset.test
    test_pdbs = sorted(f for f in os.listdir(test_paths.pdb_dir) if f.endswith(".pdb"))

    if getattr(cfg.debug, "enabled", False):
        max_p = getattr(cfg.debug, "max_proteins", None)
        if max_p is not None:
            test_pdbs = test_pdbs[: int(max_p)]
            print(f"[DEBUG] Truncated test pdb_files to first {len(test_pdbs)} proteins")

    test_label_index = load_all_labels(
        test_paths.label_csv,
        sep=getattr(test_paths, "label_sep", ","),
        has_header=getattr(test_paths, "label_has_header", True),
    )
    print(f"  Test labels loaded for {len(test_label_index)} proteins")

    test_ds = ResidueGraphDataset(
        pdb_files=test_pdbs,
        label_index=test_label_index,
        dataset_name=getattr(test_paths, "name", "setB"),
        distance_threshold=cfg.graph.distance_threshold,
        pdb_dir=test_paths.pdb_dir,
        esm_dir=test_paths.esm_dir,
        esm_layer=esm_layer,
        graph_type=cfg.graph.graph_type,
        verbose=True,
    )
    return test_ds


def build_train_val_test_datasets(cfg, seed: int, test_only: bool = False,
                                  skip_test: bool = False):
    """Return (train_ds, val_ds, test_ds) given a parsed config namespace.

    Honours cfg.debug.enabled / cfg.debug.max_proteins by truncating
    pdb_files BEFORE the train/val split (so val won't end up empty).

    If test_only=True, returns (None, None, test_ds) -- skips the expensive
    train/val graph construction. Use this in test.py.

    If skip_test=True, returns (train_ds, val_ds, None) -- skips building the
    test set. Use this in train.py, which never touches the test split.
    """
    if test_only:
        print("\n=== Building test dataset (test_only=True) ===")
        return None, None, _build_test_dataset(cfg)

    esm_layer = int(getattr(cfg.dataset, "esm_layer", 33))

    # ---- which dataset_name + paths for train+val? ---------------------
    name = cfg.dataset.name  # "setA" | "setB"
    if name == "setA":
        ds_paths = cfg.dataset.setA
    elif name == "setB":
        ds_paths = cfg.dataset.setB
    else:
        raise ValueError(f"Unknown dataset.name: {name!r}")

    pdb_dir = ds_paths.pdb_dir
    esm_dir = ds_paths.esm_dir
    label_csv = ds_paths.label_csv
    label_sep = ds_paths.label_sep
    label_has_header = ds_paths.label_has_header

    binding_label_csv = getattr(ds_paths, "binding_label_csv", None)

    # ---- list pdbs, optionally truncate for debug ----------------------
    all_pdbs = sorted(f for f in os.listdir(pdb_dir) if f.endswith(".pdb"))

    if getattr(cfg.debug, "enabled", False):
        max_p = getattr(cfg.debug, "max_proteins", None)
        if max_p is not None:
            all_pdbs = all_pdbs[: int(max_p)]
            print(f"[DEBUG] Truncated pdb_files to first {len(all_pdbs)} proteins")

    print(f"\n=== Train/Val protein-level split (val_split={cfg.training.val_split}) ===")
    train_files, val_files = split_proteins_train_val(
        all_pdbs, val_split=cfg.training.val_split, seed=seed,
    )
    print(f"  Train proteins : {len(train_files)}")
    print(f"  Val   proteins : {len(val_files)}")

    # ---- Load labels ---------------------------------------------------
    print("\n=== Loading labels ===")
    train_val_label_index = load_all_labels(
        label_csv, sep=label_sep, has_header=label_has_header,
    )
    print(f"  Train+Val labels loaded for {len(train_val_label_index)} proteins")

    binding_label_index = {}
    if binding_label_csv:
        binding_label_index = load_all_labels(
            binding_label_csv,
            sep=getattr(ds_paths, "binding_label_sep", "\t"),
            has_header=getattr(ds_paths, "binding_label_has_header", False),
        )
        print(f"  Binding labels loaded for {len(binding_label_index)} proteins")
    else:
        print("  No binding_label_csv configured -- binding class disabled.")

    # ---- Build train + val datasets ------------------------------------
    print("\n=== Building train dataset ===")
    train_ds = ResidueGraphDataset(
        pdb_files=train_files,
        label_index=train_val_label_index,
        dataset_name=name,
        distance_threshold=cfg.graph.distance_threshold,
        pdb_dir=pdb_dir,
        esm_dir=esm_dir,
        esm_layer=esm_layer,
        graph_type=cfg.graph.graph_type,
        verbose=True,
        binding_label_index=binding_label_index,
    )

    print("\n=== Building val dataset ===")
    val_ds = ResidueGraphDataset(
        pdb_files=val_files,
        label_index=train_val_label_index,
        dataset_name=name,
        distance_threshold=cfg.graph.distance_threshold,
        pdb_dir=pdb_dir,
        esm_dir=esm_dir,
        esm_layer=esm_layer,
        graph_type=cfg.graph.graph_type,
        verbose=True,
        binding_label_index=binding_label_index,
    )

    # ---- Test dataset (always setB-format paths) -----------------------
    if skip_test:
        print("\n=== Skipping test dataset (skip_test=True) ===")
        test_ds = None
    else:
        print("\n=== Building test dataset ===")
        test_ds = _build_test_dataset(cfg)

    return train_ds, val_ds, test_ds


# ============================================================================
# sample_id formatting
# ============================================================================

def format_sample_id(graph) -> str:
    """Build 'pdb|chain|resnum' for a single Data object."""
    pdb4 = getattr(graph, "pdb_4letter", None) or graph.protein_id
    chain = getattr(graph, "chain", "?")
    res_id = int(graph.res_id) if hasattr(graph, "res_id") else -1
    return f"{pdb4}|{chain}|{res_id}"


def format_sample_ids_from_batch(batch) -> list:
    """Build a list of 'pdb|chain|resnum' strings for a PyG Batch.

    Note: PyG batching collates per-graph attributes into:
        - lists for str fields  (protein_id, pdb_4letter, chain)
        - tensors for int fields (res_id) — but res_id is stored as Python int
          on Data, so PyG gathers it into a tensor.
    """
    # protein_id / pdb_4letter / chain come back as plain lists
    pdb4_list = getattr(batch, "pdb_4letter", None)
    if pdb4_list is None:
        pdb4_list = batch.protein_id
    chain_list = batch.chain

    res_ids = batch.res_id
    if isinstance(res_ids, torch.Tensor):
        res_ids = res_ids.cpu().tolist()

    out = []
    for pdb4, ch, rid in zip(pdb4_list, chain_list, res_ids):
        out.append(f"{pdb4}|{ch}|{int(rid)}")
    return out
