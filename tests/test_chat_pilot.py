import json
import hashlib
import tempfile
import unittest
from pathlib import Path
from evochat import record
from chat_pilot import make_splits, write_splits, score_predictions

class ChatPilotTests(unittest.TestCase):
    def test_deterministic_disjoint_context_safe(self):
        splits = make_splits()
        self.assertEqual(splits, make_splits())
        all_prompts = []
        for rows in splits.values():
            self.assertTrue(rows)
            for row in rows:
                record(row, 'chat', 64)
                all_prompts.append(row['prompt'].casefold().strip())
        self.assertEqual(len(all_prompts), len(set(all_prompts)))
        for task in ('copy', 'addition'):
            groups = [{r['group'] for r in rows if r['task'] == task} for rows in splits.values()]
            self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    def test_manifest_matches_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            meta = write_splits(p)
            for split, rows in make_splits().items():
                raw = (p / (split + '.jsonl')).read_bytes()
                self.assertEqual(meta[split]['sha256'], hashlib.sha256(raw).hexdigest())
                self.assertEqual(len(raw.splitlines()), len(rows))
            self.assertEqual(meta, json.loads((p/'manifest.json').read_text()))
    def test_metrics_do_not_credit_wrong_answers(self):
        rows = [{'task':'copy','response':'red'}, {'task':'copy','response':'blue'}, {'task':'greeting','response':'Hello!'}]
        result = score_predictions(rows, ['red', 'red', ' hello! '])
        self.assertEqual(result['exact_correct'], 1)
        self.assertEqual(result['normalized_correct'], 2)
        self.assertEqual(result['by_task']['copy']['exact_correct'], 1)
        with self.assertRaises(ValueError): score_predictions(rows, ['red'])
