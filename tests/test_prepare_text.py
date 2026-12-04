import unittest
from prepare_text import select_chunks, write_dataset
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import hashlib

class CorpusTest(unittest.TestCase):
    def test_chunks_fit_utf8_context(self):
        rows = select_chunks(['<|endoftext|> café bleu café vert café rouge café jaune'], 24, 2, set())
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(len(s.encode('utf-8')) + 2 <= 24 for s in rows))
        self.assertTrue(all('<|endoftext|>' not in s for s in rows))

    def test_duplicate_exclusions_and_exhaustion(self):
        seen = {'A different first sentence.'}
        rows = select_chunks(['A different first sentence.', 'A unique second sentence.', 'A unique second sentence.', 'A unique third sentence.'], 64, 2, seen)
        self.assertEqual(rows, ['A unique second sentence.', 'A unique third sentence.'])
        self.assertEqual(seen, {'A different first sentence.'})
        with self.assertRaises(ValueError):
            select_chunks(['A unique second sentence.'], 64, 2, set())

    def test_manifest_hashes_match_written_data(self):
        with TemporaryDirectory() as directory:
            p = Path(directory)
            write_dataset(p, ['A training sentence.'], ['A validation sentence.'], 64)
            meta = json.loads((p/'manifest.json').read_text())
            for key in ('train', 'val'):
                raw = (p/f'{key}.jsonl').read_bytes()
                self.assertEqual(meta[key]['sha256'], hashlib.sha256(raw).hexdigest())
                self.assertEqual(meta[key]['records'], 1)
            self.assertEqual(meta['context'], 64)
            with self.assertRaises(ValueError):
                write_dataset(p, ['A duplicated sentence.'], ['A duplicated sentence.'], 64)

if __name__ == '__main__': unittest.main()
