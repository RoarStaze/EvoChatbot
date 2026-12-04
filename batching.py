"""Independent, equal-length prefixes: no padding and no future-token exposure."""
from bisect import bisect_right
from collections import defaultdict
from itertools import accumulate
import torch
from torch.nn import functional as F

class PrefixBuckets:
    def __init__(self, rows):
        self.rows = rows
        groups = defaultdict(list)
        for r, (ids, labels) in enumerate(rows):
            if len(ids) != len(labels):
                raise ValueError('Input and label lengths differ')
            for i in range(1, len(labels)):
                if labels[i] != -100:
                    groups[i].append((r, i))
        self.groups = [groups[i] for i in sorted(groups)]
        self.cumulative = list(accumulate(map(len, self.groups)))
        if not self.cumulative:
            raise ValueError('No supervised targets')
        self.count = self.cumulative[-1]

    def sample(self, rng, batch_size):
        if batch_size < 1:
            raise ValueError('Batch size must be positive')
        # Weight buckets by target count so every target is marginally uniform.
        group = self.groups[bisect_right(self.cumulative, rng.randrange(self.count))]
        return rng.choices(group, k=batch_size)

    def all_batches(self, batch_size):
        if batch_size < 1:
            raise ValueError('Batch size must be positive')
        for group in self.groups:
            for start in range(0, len(group), batch_size):
                yield group[start:start + batch_size]


def batch_loss(model, rows, batch):
    if not batch or len({i for _, i in batch}) != 1:
        raise ValueError('Batch must contain equal-length, nonempty prefixes')
    prefixes, targets = [], []
    for r, i in batch:
        ids, labels = rows[r]
        if not 1 <= i < len(ids) or labels[i] == -100:
            raise ValueError('Invalid or masked target')
        prefixes.append(ids[:i])
        targets.append(labels[i])
    device = next(model.parameters()).device
    logits = model(torch.tensor(prefixes, device=device))[:, -1, :]
    return F.cross_entropy(logits, torch.tensor(targets, device=device))


@torch.no_grad()
def evaluate_batches(model, buckets, batch_size):
    total = 0.0
    for batch in buckets.all_batches(batch_size):
        loss = batch_loss(model, buckets.rows, batch)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite validation loss')
        total += float(loss) * len(batch)
    return total / buckets.count


@torch.no_grad()
def assert_batch_independent(model):
    device = next(model.parameters()).device
    left = torch.tensor([[256, 65, 66, 67], [256, 88, 89, 90]], device=device)
    right = torch.tensor([[256, 65, 66, 67], [256, 12, 34, 56]], device=device)
    torch.testing.assert_close(model(left)[0, -1], model(right)[0, -1], rtol=1e-3, atol=1e-3)
