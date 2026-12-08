"""Small end-to-end fixture: changing cohorts, CIF/PDB, legacy ESM names, dual loss."""
import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import numpy as np
import yaml
from Bio.PDB import MMCIFIO, PDBParser
from Bio.SeqUtils import seq3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_epoch_schedule import load_entry, site_csv
from train_epoch_c0 import prepare


def table(destination, fields, values, delimiter="\t"):
    with destination.open("w") as handle:
        writer = csv.writer(handle, delimiter=delimiter)
        writer.writerow(fields)
        writer.writerows(values)


class EpochScheduleTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cfg = yaml.safe_load((ROOT / "configs/epoch_c0.yaml").read_text())
        self.cfg.update(dataset_root=str(self.root / "data"), test_root=str(self.root / "test"),
                        output=str(self.root / "output"), epochs=2)
        self.cfg["model"].update(hidden_channels=8, heads=2, dropout=0.0)
        self.make(self.root / "data/epoch_01", "AFDB:AF-A1-F1", "ACDE", "training.fasta", cif=True, labels=True)
        self.make(self.root / "data/epoch_02", "AFDB:AF-A2-F1", "AGDE", "training.fasta", cif=True, labels=True)
        self.make(self.root / "test/test", "AFDB:AF-T1-F1", "ANDE", "test.fasta", cif=True)
        self.make(self.root / "test/nonenzyme", "N1", "AQDE", "nonenzyme.fasta")
        table(self.root / "test/test/catalytic_annotations.tsv", ["afdb_id", "catalytic_positions"],
              [["AFDB:AF-T1-F1", "1"]])

    def tearDown(self):
        self.temp.cleanup()

    def make(self, folder, pid, seq, fasta, cif=False, labels=False):
        (folder / "structure").mkdir(parents=True)
        (folder / "embeddings_3B_layer33").mkdir()
        (folder / fasta).write_text(f">{pid}\n{seq}\n")
        pdb = folder / "structure/protein.pdb"
        pdb.write_text("".join(f"ATOM  {i:5d}  CA  {seq3(aa).upper():3s} A{i:4d}    "
                               f"{i * 3.8:8.3f}{0.:8.3f}{0.:8.3f}  1.00 90.00           C  \n"
                               for i, aa in enumerate(seq, 1)) + "END\n")
        structure = pdb
        if cif:
            structure = pdb.with_suffix(".cif")
            writer = MMCIFIO()
            writer.set_structure(PDBParser(QUIET=True).get_structure(pid, str(pdb)))
            writer.save(str(structure))
        # Deliberately unrelated to the FASTA ID: manifest resolution is mandatory.
        emb = folder / "embeddings_3B_layer33/sp|legacy_name|esm.pt"
        torch.save({"representations": {33: torch.randn(len(seq), 2560)}}, emb)
        table(folder / "structure_assignments.tsv", ["protein_id", "structure_path"],
              [[pid, str(structure.relative_to(folder))]])
        table(folder / "embedding_assignments.tsv", ["protein_id", "embedding_path"],
              [[pid, str(emb.relative_to(folder))]])
        if labels:
            for kind, pos in (("catalytic", 1), ("binding", len(seq))):
                table(folder / f"{kind}_sites.csv", ["pdb_chainname", "res_num", "aa"],
                      [[pid.removeprefix("AFDB:") + "_A", pos, seq3(seq[pos - 1]).upper()]], ",")

    def test_sequence_boundaries_and_amino_acids(self):
        file = self.root / "sites.csv"
        fields = ["pdb_chainname", "res_num", "aa"]
        seqs = {"AFDB:AF-A1-F1": "ACDE"}
        table(file, fields, [["AF-A1-F1_A", 1, "ALA"], ["AF-A1-F1_A", 4, "GLU"]], ",")
        self.assertEqual(site_csv(file, seqs)["AFDB:AF-A1-F1"], {1, 4})
        for pos, aa in ((0, "ALA"), (5, "ALA"), (1, "GLU")):
            table(file, fields, [["AF-A1-F1_A", pos, aa]], ",")
            with self.assertRaises(ValueError):
                site_csv(file, seqs)

    def test_load_cif_pdb_and_legacy_embedding_paths(self):
        schedule, positive, negative = prepare(self.cfg)
        self.assertNotEqual(schedule[0][0].pid, schedule[1][0].pid)
        for entry in [schedule[0][0], positive[0], negative[0]]:
            self.assertEqual(load_entry(entry).n, 4)

    def test_reject_train_test_sequence_overlap(self):
        (self.root / "test/nonenzyme/nonenzyme.fasta").write_text(">N1\nACDE\n")
        with self.assertRaisesRegex(ValueError, "overlap"):
            prepare(self.cfg)

    def test_two_epoch_training_and_final_test(self):
        config = self.root / "config.yaml"
        config.write_text(yaml.safe_dump(self.cfg))
        result = subprocess.run([sys.executable, str(ROOT / "train_epoch_c0.py"), "--config", str(config)],
                                cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"},
                                capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        import json
        output = self.root / "output"
        self.assertEqual([r["epoch"] for r in json.loads((output / "history.json").read_text())], [1, 2])
        self.assertTrue((output / "final_model.pt").is_file())
        report = json.loads((output / "test_metrics.json").read_text())
        self.assertEqual((report["enzymes"], report["nonenzymes"]), (1, 1))
        self.assertEqual(report["catalytic_residues"], 1)
        with np.load(output / "all_residue_scores.npz", allow_pickle=False) as cache:
            np.testing.assert_array_equal(cache["offsets"], [0, 4, 8])
            np.testing.assert_array_equal(cache["protein_y"], [1, 0])
            np.testing.assert_array_equal(cache["residue_ids"], [1, 2, 3, 4, 1, 2, 3, 4])
            self.assertEqual(len(cache["p"]), 8)
            self.assertEqual(int(cache["y"][4:].sum()), 0)


if __name__ == "__main__":
    unittest.main()
