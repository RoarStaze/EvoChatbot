import math
import tempfile
import unittest
from pathlib import Path

from language_baseline import fit, score, read_rows, compare_checkpoint


class BaselineTests(unittest.TestCase):
    def test_unigram_probability_and_eos(self):
        model = fit(['a'], order=0)
        result = score(model, ['a'])
        self.assertEqual(result['targets'], 2)
        self.assertAlmostEqual(result['nll'], -math.log(1.5 / (2 + 258 * 0.5)))

    def test_bigram_context_and_unknown(self):
        model = fit(['ab'] * 100, order=1)
        self.assertLess(score(model, ['ab'])['nll'], score(model, ['ac'])['nll'])
        self.assertTrue(math.isfinite(score(model, ['zz'])['nll']))

    def test_file_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'data.jsonl'
            path.write_text('{"text":"a"}\n{"text":"a"}\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                read_rows(path, 64)
            path.write_text('{"text":"é"}\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                read_rows(path, 3)
            self.assertEqual(read_rows(path, 4), ['é'])

    def test_checkpoint_matches_data_and_completed_validation(self):
        state = {'mode': 'text', 'context': 64, 'validation_before': 4.0,
                 'validation_after': 2.0, 'progress': {'config': {
                     'train_sha256': 'train', 'val_sha256': 'val'}}}
        self.assertEqual(compare_checkpoint(state, 'train', 'val', 64)['nll'], 2.0)
        with self.assertRaises(ValueError):
            compare_checkpoint(state, 'train', 'wrong', 64)
        state['validation_after'] = None
        with self.assertRaises(ValueError):
            compare_checkpoint(state, 'train', 'val', 64)
