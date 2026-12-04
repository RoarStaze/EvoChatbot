"""Text-only adaptation and inference using a frozen Evo 2 backbone."""
import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path

import torch
from evochat import ByteChat, record, objective, assert_causal, prompt_ids, generate

from batching import PrefixBuckets, batch_loss, evaluate_batches, assert_batch_independent

from lora import install_lora, export_lora, restore_lora
from epoch_sampler import EpochSampler

BASE = 'Aquiles-ai/Evo2-1B-Base'
FORMAT = 1

def device_for(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; install a CUDA-enabled PyTorch build.')
    return torch.device(name)

def load_model(revision, device, allow_remote_code, backbone_fp32=False):
    if not allow_remote_code:
        raise ValueError('Review the upstream model code and pass --allow-remote-code to authorize execution.')
    from huggingface_hub import model_info
    from transformers import AutoModelForCausalLM
    sha = model_info(BASE, revision=revision).sha
    if not sha or not re.fullmatch(r'[0-9a-f]{40}', sha):
        raise RuntimeError('Unable to resolve an immutable model revision.')
    print(f'Loading {BASE}@{sha} on {device}', flush=True)
    source, info = AutoModelForCausalLM.from_pretrained(
        BASE, revision=sha, trust_remote_code=True, use_safetensors=True,
        dtype='auto', output_loading_info=True)
    missing = [k for k in info.get('missing_keys', []) if k != 'lm_head.weight']
    if missing or info.get('mismatched_keys') or info.get('error_msgs'):
        raise RuntimeError(f'Backbone checkpoint loading incomplete: {info}')
    backbone = source.model
    if backbone.embed_tokens.weight.shape[1] != 1920 or len(backbone.layers) != 25:
        raise RuntimeError('Unexpected architecture; expected the Evo 2 1B port.')
    del source
    # Preserve checkpoint dtypes on GPU; CPU float32 is a slow fallback.
    if device.type == 'cpu' or backbone_fp32:
        backbone = backbone.float()
    backbone = backbone.to(device)
    model = ByteChat(backbone)
    try:
        assert_causal(model)
    except AssertionError as exc:
        print(f'Full-sequence prefix-invariance probe FAILED: {exc}', flush=True)
        print('Using prefix-only objective; no target or future bytes are passed to the model.', flush=True)
    else:
        print('Full-sequence prefix-invariance probe passed; prefix-only objective remains enabled.', flush=True)
    return model, sha

def dataset(path, mode, limit):
    rows = []
    keys = set()
    for number, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            encoded = record(row, mode, limit)
            key = row['prompt' if mode == 'chat' else 'text'].strip()
            if key in keys:
                raise ValueError('Duplicate prompt/text within split')
            keys.add(key)
            rows.append(encoded)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f'{path}:{number}: {exc}') from exc
    if not rows:
        raise ValueError(f'Empty dataset: {path}')
    return rows, keys

@torch.no_grad()
def evaluate(model, rows):
    total, tokens = 0.0, 0
    for ids, labels in rows:
        loss, n = objective(model, ids, labels)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite validation loss')
        total += float(loss) * n
        tokens += n
    return total / tokens

def restore(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('format') != FORMAT or state.get('base') != BASE:
        raise ValueError('Unsupported adapter checkpoint')
    return state

def apply(model, state):
    model.embedding.load_state_dict(state['embedding'], strict=True)
    model.head.load_state_dict(state['head'], strict=True)
    restore_lora(model, state.get('lora'))

def save(path, model, sha, args, initial, final, progress):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save({'format': FORMAT, 'base': BASE, 'revision': sha,
                'embedding': model.embedding.state_dict(),
                'head': model.head.state_dict(),
                'lora': export_lora(model),
                'mode': args.mode, 'context': args.context,
                'steps': progress['step'], 'seed': args.seed, 'objective': 'prefix_batched_v2',
                'progress': progress,
                'validation_before': initial, 'validation_after': final}, temp)
    temp.replace(path)

def train(args):
    if not 8 <= args.context <= 8192 or args.steps < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError('Invalid context, steps or learning rate')
    if args.batch_size < 1 or args.save_every < 1:
        raise ValueError('Batch size and checkpoint interval must be positive')
    train_rows, train_keys = dataset(args.train, args.mode, args.context)
    val_rows, val_keys = dataset(args.val, args.mode, args.context)
    if train_keys & val_keys:
        raise ValueError('Exact prompt/text overlap between train and validation')
    train_buckets, val_buckets = PrefixBuckets(train_rows), PrefixBuckets(val_rows)
    epoch_sampler = EpochSampler(train_buckets, args.batch_size, args.seed) if args.sampling == 'epoch' else None
    state = restore(args.resume or args.init) if (args.resume or args.init) else None
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = device_for(args.device)
    revision = state['revision'] if state else args.revision
    config = {'mode': args.mode, 'context': args.context, 'lr': args.lr,
              'batch_size': args.batch_size, 'seed': args.seed, 'device': str(device),
              'train_sha256': hashlib.sha256(Path(args.train).read_bytes()).hexdigest(),
              'val_sha256': hashlib.sha256(Path(args.val).read_bytes()).hexdigest()}
    if epoch_sampler is not None:
        config['sampling'] = 'epoch_v1'
    saved_lora = state.get('lora') if state else None
    if args.lora_rank is None:
        lora_config = saved_lora['config'] if saved_lora else None
    else:
        lora_config = dict(rank=args.lora_rank, layers=args.lora_layers, alpha=args.lora_alpha)
    if saved_lora and saved_lora['config'] != lora_config:
        raise ValueError('Cannot change LoRA configuration on an adapted checkpoint')
    if lora_config is not None:
        config['lora'] = lora_config
    progress = state.get('progress') if args.resume else None
    if args.resume and (not progress or progress.get('config') != config):
        raise ValueError('Resume requires a batched checkpoint with the same dataset and training configuration. Use --init for a new run.')
    model, sha = load_model(revision, device, args.allow_remote_code)
    if state:
        if sha != state['revision']:
            raise RuntimeError('Checkpoint revision mismatch')
        apply(model, state)
    if lora_config is not None:
        install_lora(model, **lora_config)
        print(f'Internal low-rank adaptation: {lora_config}', flush=True)
    if args.batch_size > 1:
        try:
            assert_batch_independent(model)
        except AssertionError as exc:
            raise RuntimeError('Batch isolation probe failed; rerun with --batch-size 1') from exc
        print('Batch isolation probe passed.', flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    print('Trainable parameters:', sum(p.numel() for p in params), flush=True)
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    start = 0
    if progress:
        start = progress['step']
        optimizer.load_state_dict(progress['optimizer'])
        rng.setstate(progress['rng'])
        torch.set_rng_state(progress['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(progress['cuda_rng'], device=device)
        initial = state['validation_before']
        print(f'Resuming from optimizer step {start}', flush=True)
    else:
        initial = evaluate_batches(model, val_buckets, args.batch_size)
    if start >= args.steps:
        raise ValueError('--steps must exceed the saved step when resuming')
    print(f'Objective: independent prefixes; up to {args.batch_size} targets/update; {val_buckets.count} validation targets.', flush=True)
    print(f'Sampling: {args.sampling}; training targets available: {train_buckets.count}', flush=True)
    if epoch_sampler is not None:
        print(f'Batches per epoch: {epoch_sampler.batches_per_epoch}; targets planned: {epoch_sampler.targets_after(args.steps)}', flush=True)
    print(f'Validation before: {initial:.6f}', flush=True)

    def checkpoint(step, final=None):
        targets = epoch_sampler.targets_after(step) if epoch_sampler is not None else step * args.batch_size
        progress = {'step': step, 'targets': targets, 'config': config, 'optimizer': optimizer.state_dict(),
                    'rng': rng.getstate(), 'torch_rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}
        save(args.out, model, sha, args, initial, final, progress)
        print(f'Saved checkpoint at step {step}: {args.out}', flush=True)

    for step in range(start + 1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        batch = epoch_sampler.batch_at(step-1) if epoch_sampler is not None else train_buckets.sample(rng, args.batch_size)
        loss = batch_loss(model, train_rows, batch)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == start + 1 or step % 10 == 0 or step == args.steps:
            targets = epoch_sampler.targets_after(step) if epoch_sampler is not None else step * args.batch_size
            print(f'Step {step}/{args.steps}: loss={float(loss.detach()):.6f}; targets={targets}', flush=True)
        if step % args.save_every == 0 or step == args.steps:
            checkpoint(step)
    final = evaluate_batches(model, val_buckets, args.batch_size)
    print(f'Validation after: {final:.6f}; byte perplexity={math.exp(min(final, 80)):.4f}', flush=True)
    checkpoint(args.steps, final)

def chat(args):
    state = restore(args.checkpoint)
    device = device_for(args.device)
    model, sha = load_model(state['revision'], device, args.allow_remote_code)
    if sha != state['revision']:
        raise RuntimeError('Checkpoint revision mismatch')
    apply(model, state)
    model.eval()
    if state['mode'] != 'chat':
        raise ValueError('Chat requires a conversation-trained adapter.')
    print('Experimental single-turn EvoChat. Type /exit to quit.')
    while True:
        try:
            prompt = input('You: ')
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.strip() == '/exit':
            break
        if not prompt.strip():
            continue
        ids = prompt_ids(prompt)
        budget = min(args.max_new, state['context'] - len(ids))
        if budget < 1:
            print('Prompt exceeds trained context budget.')
            continue
        print('EvoChat:', generate(model, ids, budget, device))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train')
    t.add_argument('--mode', choices=['text', 'chat'], default='chat')
    t.add_argument('--train', required=True)
    t.add_argument('--val', required=True)
    t.add_argument('--out', required=True)
    source = t.add_mutually_exclusive_group()
    source.add_argument('--init', help='Warm-start a saved text/chat adapter')
    source.add_argument('--resume', help='Resume optimizer and sampler from a batched checkpoint')
    t.add_argument('--lora-rank', type=int, default=None, help='Enable internal low-rank adaptation; inherit checkpoint configuration when omitted')
    t.add_argument('--lora-layers', type=int, default=4)
    t.add_argument('--lora-alpha', type=float, default=16.0)
    t.add_argument('--batch-size', type=int, default=1)
    t.add_argument('--sampling', choices=['random', 'epoch'], default='random', help='Epoch mode visits each eligible target once per shuffled epoch; repeat this flag on resume')
    t.add_argument('--save-every', type=int, default=100)
    t.add_argument('--revision', default='main', help='Resolved to immutable commit before loading')
    t.add_argument('--steps', type=int, default=10)
    t.add_argument('--context', type=int, default=128)
    t.add_argument('--lr', type=float, default=0.001)
    t.add_argument('--seed', type=int, default=42)
    c = sub.add_parser('chat')
    c.add_argument('--checkpoint', required=True)
    c.add_argument('--max-new', type=int, default=64)
    for command in (t, c):
        command.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
        command.add_argument('--allow-remote-code', action='store_true')
    args = parser.parse_args()
    if args.command == 'train':
        train(args)
    else:
        if args.max_new < 1:
            parser.error('--max-new must be positive')
        chat(args)

if __name__ == '__main__':
    main()
