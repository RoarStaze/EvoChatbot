import unittest
from types import SimpleNamespace
import torch
from torch import nn

from evochat import ByteChat, record, objective, assert_causal, generate, BOS, EOS, VOCAB

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(512, 8)
        self.mix = nn.Linear(8, 8)
    def forward(self, inputs_embeds, attention_mask, use_cache, return_dict):
        assert attention_mask is None and not use_cache
        return SimpleNamespace(last_hidden_state=self.mix(inputs_embeds.cumsum(dim=1)))

class CoreTest(unittest.TestCase):
    def test_record_masks_prompt_and_retains_eos(self):
        ids, labels = record({'prompt':'Hi','response':'é'}, 'chat', 80)
        self.assertEqual(ids[0], BOS)
        self.assertEqual(ids[-1], EOS)
        self.assertEqual(labels[-3:], list('é'.encode()) + [EOS])
        self.assertTrue(all(v == -100 for v in labels[:-3]))
        with self.assertRaises(ValueError):
            record({'prompt':'Hi','response':'é'}, 'chat', 4)
    def test_frozen_backbone_and_gradient(self):
        model = ByteChat(Tiny())
        ids, labels = record({'text':'hello'}, 'text', 80)
        loss, count = objective(model, ids, labels)
        loss.backward()
        self.assertEqual(count, 6)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(model.embedding.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.head.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.backbone.parameters()))
        assert_causal(model)
    def test_generation_stops_on_eos(self):
        class Stop(nn.Module):
            def forward(self, ids):
                out = torch.zeros((*ids.shape, VOCAB))
                out[..., EOS] = 10
                return out
        self.assertEqual(generate(Stop(), [BOS, 65], 5, torch.device('cpu')), '')

if __name__ == '__main__': unittest.main()
