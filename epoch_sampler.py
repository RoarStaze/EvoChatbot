"""Deterministic, equal-length batches without target repetition within an epoch."""
from itertools import accumulate
import random


class EpochSampler:
    def __init__(self, buckets, batch_size, seed):
        if batch_size < 1:
            raise ValueError('Batch size must be positive')
        self.buckets = buckets
        self.batch_size = batch_size
        self.seed = seed
        self.batches_per_epoch = sum((len(g) + batch_size - 1) // batch_size for g in buckets.groups)
        self._epoch = None

    def _prepare(self, epoch):
        if self._epoch == epoch:
            return
        rng = random.Random(self.seed + epoch)
        groups = [list(group) for group in self.buckets.groups]
        schedule = []
        for index, group in enumerate(groups):
            rng.shuffle(group)
            for start in range(0, len(group), self.batch_size):
                schedule.append((index, start, min(self.batch_size, len(group)-start)))
        rng.shuffle(schedule)
        self.groups = groups
        self.schedule = schedule
        self.cumulative = [0, *accumulate(size for _, _, size in schedule)]
        self._epoch = epoch

    def batch_at(self, index):
        if index < 0:
            raise ValueError('Batch index must be nonnegative')
        epoch, position = divmod(index, self.batches_per_epoch)
        self._prepare(epoch)
        group, start, size = self.schedule[position]
        return self.groups[group][start:start+size]

    def targets_after(self, completed_steps):
        if completed_steps < 0:
            raise ValueError('Completed steps must be nonnegative')
        epoch, position = divmod(completed_steps, self.batches_per_epoch)
        if position == 0:
            return epoch * self.buckets.count
        self._prepare(epoch)
        return epoch * self.buckets.count + self.cumulative[position]
