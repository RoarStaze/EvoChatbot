"""A small, deterministic, synthetic instruction-following pilot; not a general chat dataset."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from evochat import record, prompt_ids, generate

CONTEXT = 64


def make_splits():
    splits = {name: [] for name in ('train', 'val', 'test')}

    def add(split, task, group, prompt, response):
        row = dict(task=task, group=group, prompt=prompt, response=response)
        record(row, 'chat', CONTEXT)
        splits[split].append(row)

    # Hold out entire words and unordered operand pairs, not just paraphrases.
    words = ('apple pear peach plum grape lemon lime mango melon berry cherry orange '
             'red blue green white black pink brown yellow purple silver gold gray '
             'cat dog bird fish horse cow sheep goat duck frog bear fox wolf lion '
             'tree grass leaf flower rain snow wind cloud sun moon star sky '
             'book pen desk chair door wall floor clock cup plate spoon fork '
             'house school road river lake hill boat train car bus bike plane '
             'hat coat shoe sock shirt bag ring ball drum bell song tune').split()
    pairs = [(a, b) for a in range(10) for b in range(a, 10)]
    rng = random.Random(42)
    rng.shuffle(words)
    rng.shuffle(pairs)
    for i, word in enumerate(words):
        split = 'val' if i < 8 else 'test' if i < 16 else 'train'
        for fmt in ('Repeat {}.', 'Say {}.', 'Copy {}.'):
            add(split, 'copy', word, fmt.format(word), word)
    for i, (a, b) in enumerate(pairs):
        split = 'val' if i < 5 else 'test' if i < 10 else 'train'
        for x, y in sorted({(a, b), (b, a)}):
            for fmt in ('What is {} + {}?', 'Add {} and {}.'):
                add(split, 'addition', f'{a}+{b}', fmt.format(x, y), str(a+b))
    # Greeting holdout is a paraphrase test, not a new semantic task.
    dialogs = [
        ('Hello!', ['hello', 'hi', 'hey', 'Hello there', 'Good morning', 'Say hello', 'Hi there', 'Hey there'], ['Greetings', 'A quick hello'], ['Howdy', 'Hello to you']),
        ('I am fine.', ['how are you?', 'How are things?', 'How do you feel?', 'Are you doing well?', 'How are you doing?', 'How is it going?'], ['Are things good?', 'How is your day?'], ['How are you today?', 'Are you well?']),
        ('You are welcome.', ['thank you', 'thanks', 'Thanks a lot', 'Thank you very much', 'Many thanks', 'I appreciate it'], ['Thanks for that', 'Thank you kindly'], ['Much appreciated', 'Thanks again']),
        ('Goodbye!', ['bye', 'goodbye', 'See you', 'See you later', 'I have to go', 'Bye for now'], ['Farewell', 'Time to go'], ['Until next time', 'See you soon']),
    ]
    for response, train, val, test in dialogs:
        for split, prompts in zip(splits, (train, val, test)):
            for prompt in prompts:
                add(split, 'greeting', response, prompt, response)
    seen = set()
    for rows in splits.values():
        for row in rows:
            key = row['prompt'].casefold().strip()
            if key in seen:
                raise ValueError('Duplicate prompt')
            seen.add(key)
    return splits


def write_splits(directory):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {'source': 'EvoChatbot authored synthetic curriculum v1', 'context': CONTEXT, 'seed': 42}
    for split, rows in make_splits().items():
        raw = ''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows).encode('utf-8')
        (directory / (split+'.jsonl')).write_bytes(raw)
        manifest[split] = {'records': len(rows), 'sha256': hashlib.sha256(raw).hexdigest()}
    (directory/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    return manifest


def score_predictions(rows, predictions):
    if not rows or len(rows) != len(predictions):
        raise ValueError('Expected one prediction per nonempty row')
    def norm(s):
        return ' '.join(s.casefold().split())
    result = {'count': 0, 'exact_correct': 0, 'normalized_correct': 0, 'by_task': {}}
    for row, prediction in zip(rows, predictions):
        task = result['by_task'].setdefault(row['task'], {'count': 0, 'exact_correct': 0, 'normalized_correct': 0})
        for target in (result, task):
            target['count'] += 1
            target['exact_correct'] += int(prediction == row['response'])
            target['normalized_correct'] += int(norm(prediction) == norm(row['response']))
    return result


def evaluate(args):
    # Import lazily: preparing the dataset needs no model download.
    from run import restore, load_model, apply, device_for
    rows = [json.loads(line) for line in args.data.read_text(encoding='utf-8').splitlines() if line.strip()]
    state = restore(args.checkpoint)
    context = state['context']
    for row in rows:
        record(row, 'chat', context)
    device = device_for(args.device)
    model, sha = load_model(state['revision'], device, args.allow_remote_code)
    if sha != state['revision']:
        raise RuntimeError('Checkpoint revision mismatch')
    apply(model, state)
    model.eval()
    predictions = []
    for row in rows:
        ids = prompt_ids(row['prompt'])
        budget = min(args.max_new, context - len(ids))
        if budget <= len(row['response'].encode('utf-8')):
            raise ValueError('Generation budget must exceed reference response byte length')
        predictions.append(generate(model, ids, budget, device))
        print(json.dumps({'prompt': row['prompt'], 'expected': row['response'], 'generated': predictions[-1]}, ensure_ascii=True), flush=True)
    report = score_predictions(rows, predictions)
    report['data_sha256'] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    report['checkpoint'] = str(args.checkpoint)
    report['examples'] = [dict(row, prediction=p) for row, p in zip(rows, predictions)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'examples'}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--out', type=Path, default=Path('artifacts/chat-corpus'))
    ev = sub.add_parser('evaluate')
    ev.add_argument('--data', type=Path, required=True)
    ev.add_argument('--checkpoint', type=Path, required=True)
    ev.add_argument('--out', type=Path, required=True)
    ev.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    ev.add_argument('--allow-remote-code', action='store_true')
    ev.add_argument('--max-new', type=int, default=32)
    args = parser.parse_args()
    if args.command == 'prepare':
        print(json.dumps(write_splits(args.out), indent=2))
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
