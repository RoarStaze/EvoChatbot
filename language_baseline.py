"""Train-only smoothed byte n-gram baselines on the same targets as EvoChat."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

BOS, EOS, VOCAB = 256, 257, 258


def read_rows(path, context):
    rows, seen = [], set()
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        text = json.loads(line)['text']
        if not isinstance(text, str) or not text.strip() or len(text.encode('utf-8')) + 2 > context:
            raise ValueError('Invalid text or context limit exceeded')
        if text.strip() in seen:
            raise ValueError('Duplicate text')
        seen.add(text.strip())
        rows.append(text)
    if not rows:
        raise ValueError('Empty dataset')
    return rows


def events(rows, order):
    for text in rows:
        ids = [BOS, *text.encode('utf-8'), EOS]
        for i in range(1, len(ids)):
            yield tuple(ids[max(0, i-order):i]), ids[i]


def fit(rows, order, alpha=0.5):
    if order not in (0, 1, 2) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('Invalid order or smoothing')
    counts = defaultdict(Counter)
    for prefix, target in events(rows, order):
        counts[prefix][target] += 1
    if not counts:
        raise ValueError('Empty training data')
    totals = {prefix: sum(c.values()) for prefix, c in counts.items()}
    return order, alpha, counts, totals


def score(model, rows):
    order, alpha, counts, totals = model
    total, n = 0.0, 0
    for prefix, target in events(rows, order):
        count = counts.get(prefix, {}).get(target, 0)
        total -= math.log((count + alpha) / (totals.get(prefix, 0) + VOCAB * alpha))
        n += 1
    if not n:
        raise ValueError('Empty validation data')
    return {'targets': n, 'nll': total/n, 'perplexity': math.exp(total/n)}


def compare_checkpoint(state, train_hash, val_hash, context):
    config = state.get('progress', {}).get('config', {})
    if (state.get('mode') != 'text' or state.get('context') != context or
            config.get('train_sha256') != train_hash or config.get('val_sha256') != val_hash):
        raise ValueError('Checkpoint and dataset/config do not match')
    loss = state.get('validation_after')
    if not isinstance(loss, (int, float)) or not math.isfinite(loss) or loss < 0:
        raise ValueError('Checkpoint lacks completed validation')
    return {'nll': loss, 'perplexity': math.exp(loss), 'initial_nll': state.get('validation_before')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--val', type=Path, required=True)
    p.add_argument('--context', type=int, required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    train, val = read_rows(args.train, args.context), read_rows(args.val, args.context)
    if {s.strip() for s in train} & {s.strip() for s in val}:
        raise ValueError('Train/validation text overlap')
    th = hashlib.sha256(args.train.read_bytes()).hexdigest()
    vh = hashlib.sha256(args.val.read_bytes()).hexdigest()
    report = {'train_sha256': th, 'val_sha256': vh, 'context': args.context,
              'smoothing': 0.5, 'baselines': {str(order+1): score(fit(train, order), val) for order in (0, 1, 2)}}
    if args.checkpoint:
        from run import restore
        report['evo2'] = compare_checkpoint(restore(args.checkpoint), th, vh, args.context)
        report['evo2']['checkpoint'] = str(args.checkpoint)
    result = json.dumps(report, indent=2) + '\n'
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result, encoding='utf-8')
    print(result, end='')


if __name__ == '__main__':
    main()
