import copy
import sys
import unittest
from pathlib import Path

import torch
import yaml
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from epoch_objective import epoch_objective, validate_objective
from gnn_post_bilstm import IndependentTaskHeads
import test_post_bilstm as support


class ObjectiveTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.cfg = yaml.safe_load((ROOT / "configs/epoch_c0_post_bilstm.yaml").read_text())
        self.batch = dict(y=torch.tensor([1, 0, 0, 0, 1, 0]), y_bind=torch.tensor([0, 1, 0, 1, 0, 0]),
                          protein=torch.tensor([0, 0, 0, 1, 1, 1]), n_proteins=2,
                          exclude=torch.tensor([False, True, False, False, False, False]))
        self.z = torch.tensor([[1., 0.], [10., 0.], [0., 0.], [-2., 0.], [1., 0.], [0., 0.]], requires_grad=True)

    def test_default_exactly_matches_c0_and_binding_coefficient(self):
        old = F.binary_cross_entropy_with_logits(self.z[:, 0], (self.batch['y'] == 1).float(),
                                                 pos_weight=torch.tensor(self.cfg['w_cat']))
        bind = F.binary_cross_entropy_with_logits(self.z[:, 1], self.batch['y_bind'].float(),
                                                  pos_weight=torch.tensor(self.cfg['w_bind']))
        result, _ = epoch_objective(self.z, self.batch, self.cfg)
        torch.testing.assert_close(result, old + bind, rtol=0, atol=0)
        result, _ = epoch_objective(self.z, self.batch, {**self.cfg, 'binding_loss_weight': 0.25})
        torch.testing.assert_close(result, old + 0.25 * bind, rtol=0, atol=0)

    def test_hardest_negatives_exclusion_margin_and_gradient(self):
        cfg = {**self.cfg, 'ranking':dict(weight=1., margin=1., top_k=1, exclude_radius=6.)}
        ranked, info = epoch_objective(self.z, self.batch, cfg)
        base, _ = epoch_objective(self.z, self.batch, self.cfg)
        # Eligible hardest negative is 0, positive is 1, margin is 1: softplus(0).
        self.assertAlmostEqual(info['rank'], float(F.softplus(torch.tensor(0.))), places=6)
        self.assertEqual((info['rank_proteins'], info['rank_pairs']), (2, 2))
        (ranked - base).backward()
        self.assertEqual(float(self.z.grad[1, 0]), 0.)  # excluded high score 10
        self.assertEqual(float(self.z.grad[3, 0]), 0.)  # not among hardest
        self.assertGreater(float(self.z.grad[2, 0]), 0.)
        self.assertLess(float(self.z.grad[0, 0]), 0.)
        self.assertEqual(float(self.z.grad[:, 1].abs().sum()), 0.)

    def test_no_eligible_pairs_is_finite_and_small_chains_use_available_negatives(self):
        cfg = {**self.cfg, 'ranking':dict(weight=.2, margin=1., top_k=8, exclude_radius=6.)}
        _, info = epoch_objective(self.z, self.batch, cfg)
        self.assertEqual(info['rank_pairs'], 3)
        batch = {**self.batch, 'exclude':torch.ones(6, dtype=torch.bool)}
        loss, info = epoch_objective(self.z, batch, cfg)
        self.assertEqual((info['rank'], info['rank_pairs']), (0., 0))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        with self.assertRaises(ValueError):
            validate_objective({**cfg, 'binding_loss_weight':-1})

    def test_independent_heads_do_not_share_classifier_parameters(self):
        heads = IndependentTaskHeads(8, 0.)
        x = torch.randn(5, 8, requires_grad=True)
        logits = heads(x)
        self.assertEqual(tuple(logits.shape), (5, 2))
        logits[:, 0].sum().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in heads.catalytic.parameters()))
        self.assertTrue(all(p.grad is None or p.grad.abs().sum() == 0 for p in heads.binding.parameters()))
        self.assertTrue({id(p) for p in heads.catalytic.parameters()}.isdisjoint({id(p) for p in heads.binding.parameters()}))


class RankScheduleTest(support.ContextScheduleTest):
    def setUp(self):
        super().setUp()
        self.cfg['ranking'] = dict(weight=.2, margin=1., top_k=8, exclude_radius=6.)


class SplitFullScheduleTest(support.ContextScheduleTest):
    def setUp(self):
        super().setUp()
        self.cfg['model']['classifier_type'] = 'independent'
        self.cfg['binding_loss_weight'] = 1.


class SplitQuarterScheduleTest(support.ContextScheduleTest):
    def setUp(self):
        super().setUp()
        self.cfg['model']['classifier_type'] = 'independent'
        self.cfg['binding_loss_weight'] = .25


if __name__ == '__main__':
    unittest.main()
