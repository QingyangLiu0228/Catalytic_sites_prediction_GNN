import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from finalize_c0_variant import finalize, SEEDS


class FinalizeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / 'variant'
        self.base = Path(self.temp.name) / 'baseline'
        for i, seed in enumerate(SEEDS):
            folder = self.root / f'seed{seed}'
            baseline = self.base / f'seed{seed}'
            folder.mkdir(parents=True)
            baseline.mkdir(parents=True)
            audit = dict(training_id_sha256=['same'], enzymes=1, nonenzymes=1)
            report = dict(protein=dict(AP=1., AUROC=1.), residue=dict(AP=1., AUROC=1.))
            (folder / 'dataset_audit.json').write_text(json.dumps(audit))
            (baseline / 'dataset_audit.json').write_text(json.dumps(audit))
            (baseline / 'test_metrics.json').write_text(json.dumps(report))
            (folder / 'test_metrics.json').write_text(json.dumps(report))
            (folder / 'config.json').write_text(json.dumps(dict(seed=seed, output=str(folder), epochs=20)))
            (folder / 'history.json').write_text(json.dumps([dict(epoch=n) for n in range(1, 21)]))
            (folder / 'final_model.pt').write_bytes(f'fixture checkpoint {seed}'.encode())
            np.savez(folder / 'all_residue_scores.npz', p=np.array([.9 - i*.01, .1, .2, .3]),
                     y=np.array([1, 0, 0, 0]), offsets=np.array([0, 2, 4]),
                     protein_ids=np.array(['enzyme', 'nonenzyme']), protein_y=np.array([1, 0]),
                     residue_ids=np.array([1, 2, 1, 2]), sequence_sha256=np.array(['a', 'b']))

    def tearDown(self):
        self.temp.cleanup()

    def test_finalizes_once_with_ensemble_and_paired_statistics(self):
        report = finalize(self.root, self.base)
        self.assertEqual(report['ensemble']['members'], 5)
        self.assertEqual(report['aggregate']['protein_AP']['mean'], 1.)
        self.assertEqual(report['paired_delta_vs_post_bilstm']['protein_AP']['mean'], 0.)
        with np.load(self.root / 'ensemble_5seeds/all_residue_scores.npz') as cache:
            self.assertAlmostEqual(float(cache['p'][0]), .88)
        self.assertEqual(finalize(self.root, self.base), report)

    def test_rejects_incomplete_and_different_experiment(self):
        p = self.root / 'seed3407/config.json'
        config = json.loads(p.read_text())
        config['epochs'] = 19
        p.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, 'different experiment'):
            finalize(self.root, self.base)
        p.unlink()
        self.assertIsNone(finalize(self.root, self.base, if_ready=True))
        self.assertFalse((self.root / 'summary.json').exists())


if __name__ == '__main__':
    unittest.main()
