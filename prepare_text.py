"""Prepare a bounded, revision-pinned TinyStories language pilot."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

SOURCE = 'roneneldan/TinyStories'
REVISION = 'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64'
LICENSE = 'cdla-sharing-1.0'
FILES = {'train': 'TinyStories-train.txt', 'val': 'TinyStories-valid.txt'}


def chunks(lines, context):
    if context < 18:
        raise ValueError('Context must be at least 18 bytes')
    budget = context - 2  # BOS and EOS
    for line in lines:
        for part in line.split('<|endoftext|>'):
            words = []
            size = 0
            for word in part.split():
                n = len(word.encode('utf-8'))
                if n > budget or size + n + bool(words) > budget:
                    if words:
                        yield ' '.join(words)
                    words, size = [], 0
                if n <= budget:
                    size += n + bool(words)
                    words.append(word)
            if words:
                yield ' '.join(words)


def select_chunks(lines, context, limit, exclude):
    if limit < 1:
        raise ValueError('Record limit must be positive')
    seen = set(exclude)
    rows = []
    for chunk in chunks(lines, context):
        if len(chunk.encode('utf-8')) < 8 or chunk in seen:
            continue
        seen.add(chunk)
        rows.append(chunk)
        if len(rows) == limit:
            return rows
    raise ValueError(f'Source exhausted: {len(rows)} of {limit} records collected')


def write_dataset(directory, train, val, context):
    if not train or not val or set(train) & set(val):
        raise ValueError('Empty or overlapping data splits')
    directory.mkdir(parents=True, exist_ok=True)
    meta = {'source': SOURCE, 'revision': REVISION, 'license': LICENSE,
            'context': context, 'selection': 'first unique line-local word chunks; exact cross-split deduplication'}
    for key, rows in [('train', train), ('val', val)]:
        if len(set(rows)) != len(rows) or any(not s.strip() or len(s.encode('utf-8')) + 2 > context for s in rows):
            raise ValueError(f'Invalid {key} records')
        payload = ''.join(json.dumps({'text': s}, ensure_ascii=False) + '\n' for s in rows).encode('utf-8')
        (directory / f'{key}.jsonl').write_bytes(payload)
        meta[key] = {'records': len(rows), 'sha256': hashlib.sha256(payload).hexdigest(),
                     'utf8_bytes': sum(len(s.encode('utf-8')) for s in rows)}
    (directory / 'manifest.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    return meta


def fetch(split, context, limit, exclude):
    url = f'https://huggingface.co/datasets/{SOURCE}/resolve/{REVISION}/{FILES[split]}'
    print(f'Reading {split} from {url}', flush=True)
    with urlopen(url, timeout=90) as response:
        return select_chunks((line.decode('utf-8') for line in response), context, limit, exclude)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('artifacts/corpus'))
    parser.add_argument('--context', type=int, default=64)
    parser.add_argument('--train-records', type=int, default=1024)
    parser.add_argument('--val-records', type=int, default=8)
    args = parser.parse_args()
    if not 18 <= args.context <= 8192 or min(args.train_records, args.val_records) < 1:
        parser.error('Invalid context or record count')
    train = fetch('train', args.context, args.train_records, set())
    val = fetch('val', args.context, args.val_records, set(train))
    print(json.dumps(write_dataset(args.out, train, val, args.context), indent=2), flush=True)


if __name__ == '__main__':
    main()
