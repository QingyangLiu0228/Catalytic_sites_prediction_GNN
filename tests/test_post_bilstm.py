"""Chain isolation, packed context, unchanged trunk, and end-to-end restoration."""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_protein_loss import ProteinRecord, collate_proteins
from gnn_post_bilstm import PostGATBiLSTM, build_epoch_model, epoch_forward
from train_protein_loss import focal_gat_features, gat_forward, to_device
from test_epoch_schedule import EpochScheduleTest


def records():
    result = []
    for i, n in enumerate((3, 7)):
        result.append(ProteinRecord(str(i), torch.randn(n, 2560),
                                    torch.tensor([[3.8 * j, 0., 0.] for j in range(n)]),
                                    np.arange(1, n + 1), ["ALA"] * n,
                                    torch.tensor([1] + [0] * (n - 1)), torch.zeros(n, dtype=torch.long)))
    return result


class ContextModelTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.cfg = yaml.safe_load((ROOT / "configs/epoch_c0_post_bilstm.yaml").read_text())
        self.cfg["model"].update(hidden_channels=8, heads=2, dropout=0.0)
        self.cfg["sequence_context"].update(hidden_size=4, dropout=0.0)
        self.model = build_epoch_model(self.cfg)
        self.recs = records()

    def test_unchanged_trunk_and_focal_order(self):
        baseline_cfg = {**self.cfg, "sequence_context": None}
        baseline = build_epoch_model(baseline_cfg).eval()
        batch = collate_proteins(self.recs)
        x, edges, focal = to_device(batch, "cpu")
        counts = torch.diff(torch.cat([focal, focal.new_tensor([len(x)])]))
        graph_index = torch.repeat_interleave(torch.arange(len(focal)), counts)
        with torch.no_grad():
            expected_logits, expected_features = baseline(x, edges, graph_index, return_features=True)
            actual_features = focal_gat_features(baseline, x, edges, focal)
            torch.testing.assert_close(actual_features, expected_features, rtol=0, atol=0)
            torch.testing.assert_close(gat_forward(baseline, x, edges, focal), expected_logits, rtol=0, atol=0)
        self.assertEqual(tuple(actual_features.shape), (10, 8))

    def test_chain_isolation_variable_lengths_and_padding(self):
        self.model.eval()
        with torch.no_grad():
            joint = epoch_forward(self.model, collate_proteins(self.recs), "cpu")
            separate = torch.cat([epoch_forward(self.model, collate_proteins([r]), "cpu") for r in self.recs])
            torch.testing.assert_close(joint, separate, rtol=1e-5, atol=1e-6)
            # Different chain ordering must only reorder the corresponding outputs.
            reverse = epoch_forward(self.model, collate_proteins(self.recs[::-1]), "cpu")
            torch.testing.assert_close(reverse, torch.cat([joint[3:], joint[:3]]), rtol=1e-5, atol=1e-6)
        self.assertEqual(tuple(joint.shape), (10, 2))  # no padded outputs reach BCE

    def test_joint_gradient_and_boundary_validation(self):
        self.model.train()
        batch = collate_proteins(self.recs)
        logits = epoch_forward(self.model, batch, "cpu")
        target = torch.stack([(batch["y"] == 1).float(), batch["y_bind"].float()], 1)
        torch.nn.functional.binary_cross_entropy_with_logits(logits, target).backward()
        for prefix in ("input_proj", "conv1", "chain_lstm", "chain_projection", "classifier"):
            grads = [p.grad for name, p in self.model.named_parameters() if name.startswith(prefix)]
            self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in grads), prefix)
        with self.assertRaises(ValueError):
            self.model.contextualize(torch.randn(10, 8), [3, 6])
        batch["protein"][0] = 1
        with self.assertRaisesRegex(ValueError, "sequence order"):
            epoch_forward(self.model, batch, "cpu")


class ContextScheduleTest(EpochScheduleTest):
    def setUp(self):
        super().setUp()
        self.cfg["sequence_context"] = dict(type="post_gat_bilstm", hidden_size=4, num_layers=1, dropout=0.0)

    def test_two_epoch_training_and_final_test(self):
        super().test_two_epoch_training_and_final_test()
        checkpoint = self.root / "output/final_model.pt"
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.assertEqual(ck["model_class"], "PostGATBiLSTM")
        self.assertEqual(ck["cfg"]["sequence_context"], self.cfg["sequence_context"])
        result = subprocess.run([sys.executable, str(ROOT / "train_epoch_c0.py"),
                                 "--config", str(self.root / "config.yaml"),
                                 "--evaluate-only", str(checkpoint), "--output", str(self.root / "restored")],
                                cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"},
                                capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads((self.root / "output/test_metrics.json").read_text()),
                         json.loads((self.root / "restored/test_metrics.json").read_text()))


if __name__ == "__main__":
    unittest.main()
