#!/usr/bin/env python
"""Whole-protein batches of the *unchanged* per-residue 10 A subgraphs.

data.build_residue_graph builds one PyG Data per residue with a Python loop;
collating a protein's N subgraphs gives a disjoint union graph.  This module
builds exactly that union graph with vectorised torch ops from a compact,
in-RAM protein record (ESM rows + CA coords + labels), so a training batch can
hold *all* residues of a few proteins.

Equivalence to data.build_residue_graph (checked in tests/test_protein_loss.py):
  * same residue filter (het == ' ' and has CA), same ESM/length skip rules,
  * subgraph i nodes = [i] + ascending {j != i : d(i, j) < thr},
  * graph_type="full" edges = every ordered pair (li, lj), li != lj, li-major,
  * x = ESM[resid - 1] (float32), y = 1 cat / 2 binding / 0 other, y_bind.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from Bio.PDB import PDBParser

from data import esm_tensor_from_record, get_esm_stem, max_standard_residue_id


@dataclass
class ProteinRecord:
    pid: str               # pdb stem, e.g. "AF-0000000000000456"
    feats: torch.Tensor    # [N, D] float32 (ESM row resid-1 per residue)
    coords: torch.Tensor   # [N, 3] float32 CA coordinates
    res_ids: np.ndarray    # [N] int
    res_names: list
    y: torch.Tensor        # [N] long: 1 catalytic, 2 binding-only, 0 other
    y_bind: torch.Tensor   # [N] long

    @property
    def n(self):
        return len(self.res_ids)


def load_protein(pdb_name, pdb_dir, esm_dir, cat_set, bind_set, esm_layer=33,
                 chain="A", dataset_name="setB"):
    """Same parsing and skip rules as data.build_residue_graph; None on skip."""
    pdb_path = Path(pdb_dir) / f"{pdb_name}.pdb"
    try:
        structure = PDBParser(QUIET=True).get_structure(pdb_name, str(pdb_path))
    except Exception:
        return None
    esm_file = Path(esm_dir) / f"sp|{get_esm_stem(pdb_name, dataset_name)}|esm.pt"
    try:
        emb = esm_tensor_from_record(torch.load(esm_file, map_location="cpu"), esm_layer)
    except Exception:
        return None
    if chain not in structure[0]:
        return None
    chain_obj = structure[0][chain]
    res_ids, res_names, coords = [], [], []
    for residue in chain_obj:
        het, resid, _ = residue.get_id()
        if het != ' ' or "CA" not in residue:
            continue
        coords.append(residue["CA"].get_coord())
        res_ids.append(resid)
        res_names.append(residue.get_resname())
    if not res_ids:
        return None
    esm_len = emb.shape[0]
    if max_standard_residue_id(chain_obj) > esm_len or any(r < 1 or r > esm_len for r in res_ids):
        return None
    idx = torch.tensor([r - 1 for r in res_ids], dtype=torch.long)
    y = torch.tensor([1 if r in cat_set else (2 if r in bind_set else 0) for r in res_ids], dtype=torch.long)
    yb = torch.tensor([1 if r in bind_set else 0 for r in res_ids], dtype=torch.long)
    return ProteinRecord(pid=pdb_name, feats=emb.float()[idx].contiguous(),
                         coords=torch.tensor(np.array(coords, dtype=np.float32)),
                         res_ids=np.asarray(res_ids), res_names=res_names, y=y, y_bind=yb)


def subgraph_union(rec: ProteinRecord, thr: float = 10.0):
    """Disjoint union of the N focal subgraphs of one protein.

    Returns node_global [T] (residue index of every subgraph node), edge_index
    [2, E] (union-local), ptr [N+1] (focal node of subgraph i is ptr[i]).
    """
    c = rec.coords
    dist = (c.unsqueeze(0) - c.unsqueeze(1)).norm(dim=-1)   # identical op to data.py
    rows, cols = (dist < thr).nonzero(as_tuple=True)        # row-major, cols ascending
    n = rec.n
    key = rows * (n + 1) + torch.where(cols == rows, torch.zeros_like(cols), cols + 1)
    order = torch.argsort(key)
    rows, node_global = rows[order], cols[order]
    m = torch.bincount(rows, minlength=n)                    # subgraph sizes M_i
    ptr = torch.zeros(n + 1, dtype=torch.long)
    ptr[1:] = torch.cumsum(m, 0)
    # all ordered pairs inside each subgraph, li-major, then drop li == lj
    sq = m * m
    g = torch.repeat_interleave(torch.arange(n), sq)
    start = torch.zeros(n, dtype=torch.long)
    start[1:] = torch.cumsum(sq, 0)[:-1]
    t = torch.arange(int(sq.sum())) - start[g]
    mg = m[g]
    li, lj = t // mg, t % mg
    keep = li != lj
    base = ptr[:-1][g[keep]]
    edge_index = torch.stack([base + li[keep], base + lj[keep]])
    return node_global, edge_index, ptr


def near_catalytic_mask(rec: ProteinRecord, delta: float = 6.0):
    """True for non-catalytic residues whose CA is < delta A from a catalytic CA."""
    cat = rec.y == 1
    if not bool(cat.any()):
        return torch.zeros(rec.n, dtype=torch.bool)
    d = torch.cdist(rec.coords, rec.coords[cat])
    return (d.min(dim=1).values < delta) & ~cat


def collate_proteins(recs, thr=10.0, delta=None):
    """Batch several proteins: big union graph + per-residue protein index.

    Node features are not materialised here: x = feats[node] (do the gather on
    the GPU; feats is only [sum N, D]).  Residue order = protein order, then
    residue order within the protein; focal[k] is the union node of residue k.
    """
    feats, nodes, eis, focal, prot, y, yb, excl = [], [], [], [], [], [], [], []
    node_off = res_off = 0
    for p, r in enumerate(recs):
        ng, ei, ptr = subgraph_union(r, thr)
        feats.append(r.feats)
        nodes.append(ng + res_off)
        eis.append(ei + node_off)
        focal.append(ptr[:-1] + node_off)
        node_off += len(ng)
        res_off += r.n
        prot.append(torch.full((r.n,), p, dtype=torch.long))
        y.append(r.y)
        yb.append(r.y_bind)
        excl.append(near_catalytic_mask(r, delta) if delta else torch.zeros(r.n, dtype=torch.bool))
    return dict(feats=torch.cat(feats), node=torch.cat(nodes), edge_index=torch.cat(eis, 1),
                focal=torch.cat(focal), protein=torch.cat(prot), y=torch.cat(y),
                y_bind=torch.cat(yb), exclude=torch.cat(excl), n_proteins=len(recs),
                pids=[r.pid for r in recs])


def residue_budget_batches(sizes, budget, rng=None):
    """Group protein indices so that each batch has <= budget residues
    (a single protein larger than the budget forms its own batch)."""
    order = list(range(len(sizes)))
    if rng is not None:
        rng.shuffle(order)
    batches, cur, tot = [], [], 0
    for i in order:
        if cur and tot + sizes[i] > budget:
            batches.append(cur)
            cur, tot = [], 0
        cur.append(i)
        tot += sizes[i]
    if cur:
        batches.append(cur)
    return batches
