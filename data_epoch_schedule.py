"""Strict readers for the transferred epoch datasets (CIF/PDB + ESM manifests)."""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from Bio import SeqIO
from Bio.PDB import MMCIFParser, PDBParser

from data import AA_3to1_dict, esm_tensor_from_record
from data_protein_loss import ProteinRecord


def rows(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def fasta_records(path):
    with Path(path).open() as handle:
        return list(SeqIO.parse(handle, "fasta"))


def annotations(path, column="catalytic_positions"):
    """One row per protein, 1-based sequence positions separated by semicolons.

    IDs must match FASTA IDs exactly. Empty positions explicitly mean no sites;
    an absent protein is an error rather than an implicit negative.
    """
    result = {}
    for row in rows(path):
        pid = row.get("protein_id") or row.get("afdb_id")
        if not pid or column not in row:
            raise ValueError(f"{path}: need protein_id (or afdb_id) and {column}")
        if pid in result:
            raise ValueError(f"{path}: duplicate annotation {pid}")
        result[pid] = {int(x) for x in row[column].split(";") if x.strip()}
    return result


def site_csv(path, sequences):
    """Read pdb_chainname,res_num,aa CSV using the package's AFDB IDs."""
    from Bio.SeqUtils import seq1
    result = {}
    with Path(path).open() as handle:
        for row in csv.DictReader(handle):
            name, chain = row["pdb_chainname"].rsplit("_", 1)
            pid = "AFDB:" + name
            if chain != "A" or pid not in sequences:
                raise ValueError(f"{path}: unexpected protein/chain {row['pdb_chainname']}")
            pos = int(row["res_num"])
            aa = seq1(row["aa"]) if len(row["aa"]) == 3 else row["aa"]
            if not 1 <= pos <= len(sequences[pid]) or sequences[pid][pos - 1] != aa:
                raise ValueError(f"{path}: site outside sequence or amino acid mismatch: {pid} {pos}")
            if pos in result.setdefault(pid, set()):
                raise ValueError(f"{path}: duplicate site {pid} {pos}")
            result[pid].add(pos)
    return result


@dataclass
class Entry:
    pid: str
    sequence: str
    structure: Path
    embedding: Path
    cat: set
    bind: set


def entries(folder, fasta_name, cat, bind=None, nonenzyme=False):
    folder = Path(folder)
    structures = {r["protein_id"]: folder / r["structure_path"]
                  for r in rows(folder / "structure_assignments.tsv")}
    ep = folder / "embedding_assignments.tsv"
    embeddings = ({r["protein_id"]: folder / r["embedding_path"] for r in rows(ep)}
                  if ep.exists() else {})
    result, seen = [], set()
    for record in fasta_records(folder / fasta_name):
        pid, seq = record.id, str(record.seq)
        if pid in seen:
            raise ValueError(f"{folder}: duplicate FASTA ID {pid}")
        seen.add(pid)
        if not nonenzyme and pid not in cat:
            raise ValueError(f"{folder}: missing catalytic annotation for {pid}")
        if bind is not None and not nonenzyme and pid not in bind:
            raise ValueError(f"{folder}: missing binding annotation for {pid}")
        cp, bp = (set(), set()) if nonenzyme else (cat[pid], bind[pid] if bind is not None else set())
        if any(p < 1 or p > len(seq) for p in cp | bp):
            raise ValueError(f"{pid}: annotation outside FASTA sequence")
        if not nonenzyme and not cp:
            raise ValueError(f"{pid}: enzyme has no catalytic annotations")
        # Epoch packages preserve AFDB FASTA IDs in embedding filenames.
        emb = embeddings.get(pid, folder / "embeddings_3B_layer33" / f"sp|{pid}|esm.pt")
        structure = structures.get(pid)
        if structure is None or not structure.is_file() or not emb.is_file():
            raise FileNotFoundError(f"{pid}: missing structure or embedding: {structure}, {emb}")
        result.append(Entry(pid, seq, structure, emb, cp, bp))
    if not result:
        raise ValueError(f"Empty FASTA: {folder / fasta_name}")
    return result


def load_entry(entry, layer=33):
    """Verify full sequence/numbering before assigning labels or embedding rows."""
    parser = MMCIFParser(QUIET=True) if entry.structure.suffix.lower() in {".cif", ".mmcif"} else PDBParser(QUIET=True)
    structure = parser.get_structure(entry.pid, str(entry.structure))
    chain = structure[0]["A"]
    residues = [r for r in chain if r.id[0] == " "]
    ids = [r.id[1] for r in residues]
    seq = "".join(AA_3to1_dict.get(r.resname, "X") for r in residues)
    if (ids != list(range(1, len(entry.sequence) + 1)) or
            any(r.id[2] != " " or "CA" not in r for r in residues) or seq != entry.sequence):
        raise ValueError(f"{entry.pid}: structure sequence/CA numbering differs from FASTA")
    payload = torch.load(entry.embedding, map_location="cpu", weights_only=False)
    emb = esm_tensor_from_record(payload, layer)
    if tuple(emb.shape) != (len(ids), 2560) or not torch.isfinite(emb).all():
        raise ValueError(f"{entry.pid}: invalid embedding shape/values {tuple(emb.shape)}")
    return ProteinRecord(entry.pid, emb.float().contiguous(),
                         torch.tensor(np.array([r["CA"].coord for r in residues]), dtype=torch.float32),
                         np.array(ids), [r.resname for r in residues],
                         torch.tensor([1 if i in entry.cat else 2 if i in entry.bind else 0 for i in ids]),
                         torch.tensor([int(i in entry.bind) for i in ids]))
