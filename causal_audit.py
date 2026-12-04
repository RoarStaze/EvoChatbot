"""Read-only causality and prefix-throughput diagnostics; never enables parallel training."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from batching import PrefixBuckets, batch_loss, assert_batch_independent


def difference(a, b):
    a, b = a.detach().float(), b.detach().float()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        return {'max_abs': None, 'close': False}
    return {'max_abs': float((a-b).abs().max()),
            'close': bool(torch.allclose(a, b, atol=1e-3, rtol=1e-3))}


def audit_case(model, ids, cut):
    if not 1 <= cut < len(ids):
        raise ValueError('Expected a nonempty prefix and suffix')
    device = next(model.parameters()).device
    target = torch.tensor([ids[cut]], device=device)
    changed = ids[:cut] + [(x+73) % 256 for x in ids[cut:]]
    params = [p for p in model.parameters() if p.requires_grad]

    def pass_once(sequence):
        captured = []
        hook = model.embedding.register_forward_hook(lambda m, i, o: captured.append(o))
        try:
            logits = model(torch.tensor([sequence], device=device))[:, cut-1, :]
            loss = F.cross_entropy(logits, target)
            gradients = torch.autograd.grad(loss, [captured[0], *params], allow_unused=False)
            return logits.detach(), float(loss.detach()), gradients
        finally:
            hook.remove()

    full, full_loss, full_grads = pass_once(ids)
    altered, altered_loss, altered_grads = pass_once(changed)
    prefix, prefix_loss, prefix_grads = pass_once(ids[:cut])
    same_length = difference(full, altered)
    prefix_match = difference(full, prefix)
    grad_prefix = difference(full_grads[0][:, :cut], prefix_grads[0])
    grad_suffix_changed = difference(full_grads[0][:, :cut], altered_grads[0][:, :cut])
    comparisons = [difference(a,b) for a,b in zip(full_grads[1:], prefix_grads[1:])]
    parameter_max = max((c['max_abs'] for c in comparisons if c['max_abs'] is not None), default=0.0)
    future = torch.cat([g[0][:, cut:].reshape(-1).float() for g in (full_grads, altered_grads)])
    future_max = float(future.abs().max()) if torch.isfinite(future).all() else None
    passed = (all(c['close'] for c in [same_length, prefix_match, grad_prefix, grad_suffix_changed, *comparisons])
              and future_max is not None and future_max <= 1e-6)
    return {'length': len(ids), 'prefix_length': cut, 'same_length_suffix': same_length,
            'truncated_prefix': prefix_match, 'prefix_embedding_gradient': grad_prefix,
            'changed_suffix_embedding_gradient': grad_suffix_changed,
            'parameter_gradient_max_abs': parameter_max,
            'parameter_gradients_close': all(c['close'] for c in comparisons),
            'future_gradient_max': future_max,
            'losses': {'full': full_loss, 'altered': altered_loss, 'prefix': prefix_loss},
            'passed': bool(passed)}


def benchmark_prefix(model, rows, batch_size, steps):
    if min(batch_size, steps) < 1:
        raise ValueError('Batch size and steps must be positive')
    device = next(model.parameters()).device
    if batch_size > 1:
        assert_batch_independent(model)
    buckets = PrefixBuckets(rows)
    rng = random.Random(42)
    params = [p for p in model.parameters() if p.requires_grad]
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    def step(batch):
        loss = batch_loss(model, rows, batch)
        grads = torch.autograd.grad(loss, params)
        if not torch.isfinite(loss) or not all(torch.isfinite(g).all() for g in grads):
            raise RuntimeError('Non-finite benchmark loss or gradient')
    step(buckets.sample(rng, batch_size))
    sync()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(steps):
        step(buckets.sample(rng, batch_size))
    sync()
    seconds = time.perf_counter() - start
    return {'batch_size': batch_size, 'targets': steps*batch_size, 'seconds': seconds,
            'targets_per_second': steps*batch_size/seconds,
            'peak_allocated_mib': torch.cuda.max_memory_allocated(device)/2**20 if device.type == 'cuda' else None,
            'peak_reserved_mib': torch.cuda.max_memory_reserved(device)/2**20 if device.type == 'cuda' else None}


def main():
    from run import restore, load_model, apply, dataset, device_for
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--device', choices=['auto','cuda','cpu'], default='auto')
    parser.add_argument('--allow-remote-code', action='store_true')
    parser.add_argument('--batch-sizes', type=int, nargs='+', default=[4,8,16])
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--backbone-fp32', action='store_true', help='Run diagnostics using float32 backbone arithmetic, disabling TF32')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1 or any(n < 1 for n in args.batch_sizes):
        parser.error('Steps and batch sizes must be positive')
    state = restore(args.checkpoint)
    rows, _ = dataset(args.data, state['mode'], state['context'])
    device = device_for(args.device)
    torch.manual_seed(42)
    if args.backbone_fp32:
        torch.set_float32_matmul_precision('highest')
        torch.backends.cudnn.allow_tf32 = False
    model, sha = load_model(state['revision'], device, args.allow_remote_code, backbone_fp32=args.backbone_fp32)
    if sha != state['revision']:
        raise RuntimeError('Checkpoint revision mismatch')
    apply(model, state)
    model.eval()
    longest = sorted(rows, key=lambda r: len(r[0]), reverse=True)[:3]
    cases = []
    for ids, _ in longest:
        for cut in (4,16,32):
            if cut < len(ids):
                case = audit_case(model, ids, cut)
                cases.append(case)
                print(json.dumps(case), flush=True)
    if not cases:
        raise ValueError('No suitable audit examples')
    benchmarks = []
    for size in args.batch_sizes:
        try:
            result = benchmark_prefix(model, rows, size, args.steps)
        except (torch.cuda.OutOfMemoryError, AssertionError) as exc:
            result = {'batch_size': size, 'error': str(exc)}
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        benchmarks.append(result)
        print(json.dumps(result), flush=True)
    report = {'revision': sha, 'checkpoint': args.checkpoint, 'device': str(device),
              'backbone_dtype': str(model.backbone.embed_tokens.weight.dtype), 'torch': str(torch.__version__),
              'backbone_fp32_requested': args.backbone_fp32,
              'all_probes_passed': all(c['passed'] for c in cases), 'parallel_training_enabled': False,
              'cases': cases, 'prefix_benchmarks': benchmarks}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(f'Saved diagnostic report: {args.out}', flush=True)


if __name__ == '__main__':
    main()
