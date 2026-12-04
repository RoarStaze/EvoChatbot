import random
import unittest
import torch
from torch import nn
from torch.nn import functional as F
from batching import PrefixBuckets, batch_loss, evaluate_batches

class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(258, 8)
        self.head = nn.Linear(8, 258)
    def forward(self, ids):
        # Deliberately noncausal: each position sees the entire input.
        hidden = self.embedding(ids).sum(1, keepdim=True)
        return self.head(hidden).expand(-1, ids.shape[1], -1)

class BatchTests(unittest.TestCase):
    def setUp(self):
        self.rows = [([256,65,66,257],[-100,-100,66,257]),([256,67,68,257],[256,67,68,257])]
        self.buckets = PrefixBuckets(self.rows)
    def test_validation_visits_each_target_once(self):
        self.assertEqual(self.buckets.count, 5)
        examples = [e for batch in self.buckets.all_batches(2) for e in batch]
        self.assertCountEqual(examples, [(0,2),(0,3),(1,1),(1,2),(1,3)])
    def test_batches_same_length_and_deterministic(self):
        first = self.buckets.sample(random.Random(7), 8)
        self.assertEqual(first, self.buckets.sample(random.Random(7), 8))
        self.assertEqual(len(first),8)
        self.assertEqual(len({i for _,i in first}),1)
    def test_batch_matches_separate_prefixes_and_gradients(self):
        torch.manual_seed(7)
        model = Toy()
        batch = [(0,2),(1,2)]
        loss = batch_loss(model, self.rows, batch)
        single = torch.stack([F.cross_entropy(model(torch.tensor([self.rows[r][0][:i]]))[:,-1,:],torch.tensor([self.rows[r][1][i]])) for r,i in batch]).mean()
        torch.testing.assert_close(loss, single)
        g1 = torch.autograd.grad(loss, tuple(model.parameters()))
        g2 = torch.autograd.grad(single, tuple(model.parameters()))
        for a,b in zip(g1,g2): torch.testing.assert_close(a,b)
    def test_evaluation_independent_of_batch_size(self):
        model=Toy()
        self.assertAlmostEqual(evaluate_batches(model,self.buckets,1),evaluate_batches(model,self.buckets,3),places=5)
    def test_mask_and_invalid_batch_rejected(self):
        with self.assertRaises(ValueError): batch_loss(Toy(),self.rows,[(0,1)])
        with self.assertRaises(ValueError): batch_loss(Toy(),self.rows,[(0,2),(0,3)])
        with self.assertRaises(ValueError): self.buckets.sample(random.Random(0),0)

class IsolationTests(unittest.TestCase):
    def test_other_examples_cannot_change_first_prediction(self):
        from batching import assert_batch_independent
        assert_batch_independent(Toy())
        class Shared(Toy):
            def forward(self, ids):
                out = super().forward(ids)
                return out + out.mean(0, keepdim=True)
        with self.assertRaises(AssertionError):
            assert_batch_independent(Shared())
