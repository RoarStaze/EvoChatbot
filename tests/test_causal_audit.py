import unittest
import torch
from torch import nn
from causal_audit import audit_case, benchmark_prefix

class Toy(nn.Module):
    def __init__(self, leak=False):
        super().__init__()
        self.embedding = nn.Embedding(258, 8)
        self.head = nn.Linear(8, 258)
        self.leak = leak

    def forward(self, ids):
        x = self.embedding(ids)
        if self.leak:
            x = x.sum(1, keepdim=True).expand_as(x)
        else:
            x = x.cumsum(1)
        return self.head(x)

class AuditTests(unittest.TestCase):
    def test_causal_forward_and_backward(self):
        result = audit_case(Toy(), [256,65,66,67,68], 2)
        self.assertTrue(result['passed'])
        self.assertEqual(result['future_gradient_max'], 0.0)

    def test_leaky_forward_and_backward(self):
        result = audit_case(Toy(True), [256,65,66,67,68], 2)
        self.assertFalse(result['passed'])
        self.assertGreater(result['future_gradient_max'], 0.0)

    def test_invalid_cut(self):
        with self.assertRaises(ValueError):
            audit_case(Toy(), [256,65], 2)

    def test_benchmark_does_not_update_weights(self):
        model = Toy()
        before = {n:p.detach().clone() for n,p in model.named_parameters()}
        rows = [([256,65,66,257],[256,65,66,257]),([256,67,68,257],[256,67,68,257])]
        result = benchmark_prefix(model, rows, 2, 2)
        self.assertEqual(result['targets'], 4)
        self.assertGreater(result['targets_per_second'], 0)
        for name,p in model.named_parameters():
            torch.testing.assert_close(p,before[name])
            self.assertIsNone(p.grad)
