import unittest
import torch
from torch import nn
from torch.nn import functional as F
from evochat import objective, assert_causal, BOS, EOS, VOCAB

class Leaky(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.01))
        self.seen = []
    def forward(self, ids):
        self.seen.append(ids.tolist()[0])
        total = ids.float().sum(dim=1) * self.scale
        logits = total[:, None, None] * F.one_hot(torch.tensor(66), VOCAB).float()
        return logits.expand(-1, ids.shape[1], -1)

class PrefixTest(unittest.TestCase):
    def test_full_loss_never_sees_target_or_suffix(self):
        model = Leaky()
        ids = [BOS, 65, 66, EOS]
        labels = [-100, -100, 66, EOS]
        loss, count = objective(model, ids, labels)
        self.assertEqual(model.seen, [[BOS, 65], [BOS, 65, 66]])
        self.assertEqual(count, 2)
        loss.backward()
        self.assertTrue(torch.isfinite(model.scale.grad))

    def test_sampled_target_does_not_see_future(self):
        model = Leaky()
        loss, count = objective(model, [BOS, 65, 66, EOS], [-100, -100, 66, EOS], target_index=2)
        self.assertEqual(model.seen, [[BOS, 65]])
        self.assertEqual(count, 1)
        loss2, _ = objective(model, [BOS, 65, 66, 88], [-100, -100, 66, 88], target_index=2)
        torch.testing.assert_close(loss, loss2)
        with self.assertRaises(ValueError):
            objective(model, [BOS, 65, 66, EOS], [-100, -100, 66, EOS], target_index=1)

    def test_probe_still_rejects_leaky_model(self):
        with self.assertRaises(AssertionError):
            assert_causal(Leaky())

if __name__ == '__main__': unittest.main()
