import unittest
from batching import PrefixBuckets
from epoch_sampler import EpochSampler

class EpochSamplerTests(unittest.TestCase):
    def setUp(self):
        self.buckets = PrefixBuckets([([256,65,66,257],[-100,65,66,257]),
                                      ([256,67,257],[-100,67,257]),
                                      ([256,68,69,257],[-100,-100,69,257])])

    def test_each_epoch_visits_each_target_once(self):
        sampler = EpochSampler(self.buckets, 2, 42)
        expected = [pair for batch in self.buckets.all_batches(2) for pair in batch]
        for epoch in range(2):
            batches = [sampler.batch_at(i) for i in range(epoch*sampler.batches_per_epoch, (epoch+1)*sampler.batches_per_epoch)]
            self.assertCountEqual([pair for batch in batches for pair in batch], expected)
            for batch in batches:
                self.assertLessEqual(len(batch),2)
                self.assertEqual(len({i for _,i in batch}),1)
        self.assertEqual(sampler.targets_after(2*sampler.batches_per_epoch), 2*self.buckets.count)

    def test_resume_reconstructs_batches_and_counts(self):
        a = EpochSampler(self.buckets, 2, 42)
        b = EpochSampler(self.buckets, 2, 42)
        observed = 0
        for i in range(3*a.batches_per_epoch):
            batch = a.batch_at(i)
            observed += len(batch)
            self.assertEqual(a.targets_after(i+1), observed)
        i = a.batches_per_epoch + 1
        self.assertEqual(b.batch_at(i), a.batch_at(i))
        self.assertEqual(b.targets_after(i+1), a.targets_after(i+1))

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError): EpochSampler(self.buckets, 0, 42)
        a = EpochSampler(self.buckets, 2, 42)
        with self.assertRaises(ValueError): a.batch_at(-1)
        with self.assertRaises(ValueError): a.targets_after(-1)
